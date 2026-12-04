import os
import subprocess
import sys

import cv2
import numpy as np
import pytest
import trimesh

from photo_to_mesh.config import QualityPreset, ReconstructionSettings
from photo_to_mesh.export import export_model
from photo_to_mesh.import_tools import import_images
from photo_to_mesh.reconstruction.engine_base import Camera
from photo_to_mesh.reconstruction.opencv_engine import (
    _extract_features, _reproj_inlier_count, _solve_t_given_R, _verify_pair)
from photo_to_mesh.reconstruction.pipeline import run_reconstruction
from photo_to_mesh.texturing.texture import bake_vertex_colors


def test_blank_feature_extraction():
    kp, points, desc = _extract_features(np.zeros((100, 100), dtype=np.uint8), 200)
    assert not kp and points.shape == (0, 2) and desc is None


def test_verify_pair_fails_closed(monkeypatch):
    def fail(*args, **kwargs):
        raise cv2.error('failed')
    monkeypatch.setattr(cv2, 'findEssentialMat', fail)
    monkeypatch.setattr(cv2, 'findFundamentalMat', fail)
    points = np.random.default_rng(0).random((10, 2))
    matches = np.column_stack([np.arange(10), np.arange(10)])
    assert len(_verify_pair(matches, points, points, np.eye(3), np.eye(3))) == 0


def test_fixed_rotation_translation_and_reprojection():
    rng = np.random.default_rng(42)
    points = rng.uniform(-1, 1, size=(30, 3))
    points[:, 2] += 4
    K = np.array([[400., 0, 160], [0, 400., 120], [0, 0, 1]])
    R, _ = cv2.Rodrigues(np.array([0.1, -0.2, 0.05]))
    t = np.array([.3, -.1, .4])
    xyz = (R @ points.T).T + t
    xy = (K @ (xyz / xyz[:, 2:3]).T).T[:, :2]
    estimated = _solve_t_given_R(R, xy, points, K)
    np.testing.assert_allclose(estimated, t, atol=1e-8)
    assert _reproj_inlier_count(R, estimated, xy, points, K) == len(points)


@pytest.mark.parametrize('fmt', ['obj', 'ply', 'stl', 'glb', 'gltf'])
def test_mesh_export_roundtrip(tmp_path, fmt):
    path = tmp_path / ('mesh.' + fmt)
    export_model(trimesh.creation.box(), fmt, str(path))
    loaded = trimesh.load(path, force='mesh')
    assert len(loaded.faces) == 12


def test_fbx_indices_and_numeric_arrays(tmp_path):
    path = tmp_path / 'mesh.fbx'
    export_model(trimesh.creation.box(), 'fbx', str(path))
    text = path.read_text()
    assert 'PolygonVertexIndex: *36' in text
    assert 'a: *' not in text
    assert any(int(i) < 0 for i in text.split('PolygonVertexIndex: *36 { a: ')[1].split(' }')[0].split(','))


def test_vertex_baking_keeps_best_view():
    mesh = trimesh.Trimesh(vertices=[[-.2,-.2,1],[.2,-.2,1],[0,.2,1]], faces=[[0,2,1]], process=False)
    K = np.array([[100.,0,50],[0,100.,50],[0,0,1]])
    cam = Camera(0, '', 100, 100, np.eye(3), np.zeros(3), K)
    red = np.full((200, 200, 3), [0, 0, 255], dtype=np.uint8)
    blue = np.full((200, 200, 3), [255, 0, 0], dtype=np.uint8)
    baked = bake_vertex_colors(mesh, [cam, cam], [red, blue], max_image_size=100)
    assert (baked.visual.vertex_colors[:, :3] == [255, 0, 0]).all()


def test_single_image_pipeline_and_cli(tmp_path):
    image = tmp_path / 'photo.png'
    cv2.imwrite(str(image), np.full((32, 48, 3), [10, 100, 240], np.uint8))
    images = import_images([str(image)])
    settings = ReconstructionSettings.from_preset(QualityPreset.LOW, auto_cleanup=False)
    result = run_reconstruction(images, settings, str(tmp_path / 'work'))
    assert result.mesh is not None and len(result.mesh.faces) > 0
    assert np.ptp(result.mesh.vertices[:, 2]) == 0
    colors = np.asarray(result.mesh.visual.vertex_colors)
    assert (colors[0, :3] == [240, 100, 10]).all()
    dest = tmp_path / 'out.ply'
    run = subprocess.run([sys.executable, '-m', 'photo_to_mesh', 'reconstruct', '--images', str(image), '--output', str(dest)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert dest.exists()
    assert 'billboard' in run.stderr


def test_cli_missing_inputs_error(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'photo_to_mesh', 'reconstruct', '--images', str(tmp_path / 'missing'), '--output', str(tmp_path / 'out.obj')], capture_output=True, text=True)
    assert run.returncode != 0
    assert 'No images found' in run.stderr


def test_reconstruction_cache_matches_inputs(tmp_path, monkeypatch):
    image = tmp_path / 'photo.png'
    cv2.imwrite(str(image), np.full((12, 16, 3), 40, np.uint8))
    settings = ReconstructionSettings.from_preset(QualityPreset.LOW, auto_cleanup=False)
    work = str(tmp_path / 'work')
    first = run_reconstruction([str(image)], settings, work)
    resumed = run_reconstruction([str(image)], settings, work, resume=True)
    assert resumed.stats.get('resumed')
    cv2.imwrite(str(image), np.full((12, 16, 3), 180, np.uint8))
    changed = run_reconstruction([str(image)], settings, work, resume=True)
    assert not changed.stats.get('resumed', False)
    assert changed.mesh.visual.vertex_colors[0, 0] != first.mesh.visual.vertex_colors[0, 0]


def test_match_requires_two_neighbours():
    from photo_to_mesh.reconstruction.opencv_engine import _match
    a = np.zeros((1, 128), np.float32)
    assert _match(a, a).shape == (0, 2)


def test_essential_inliers_with_different_intrinsics():
    from photo_to_mesh.reconstruction.opencv_engine import _essential_inliers
    rng = np.random.default_rng(321)
    points = rng.uniform(-1, 1, (80, 3))
    points[:, 2] += 5
    K1 = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]])
    K2 = np.array([[300., 0, 200], [0, 300, 150], [0, 0, 1]])
    R, _ = cv2.Rodrigues(np.array([.01, .04, -.02]))
    t = np.array([.6, 0, 0])
    def project(K, xyz):
        return (K @ (xyz / xyz[:, 2:3]).T).T[:, :2]
    a, b = project(K1, points), project(K2, (R @ points.T).T + t)
    count, pose, mask = _essential_inliers(a, b, K1, K2)
    assert pose is not None and count > 60
    np.testing.assert_allclose(pose[0], R, atol=1e-3)


def test_pnp_refinement_scores_final_pose_not_stale_mask(monkeypatch):
    from photo_to_mesh.reconstruction.opencv_engine import _refine_pnp
    rng = np.random.default_rng(55)
    points = rng.uniform(-1, 1, (20, 3)).astype(np.float32)
    points[:, 2] += 5
    K = np.array([[400., 0, 160], [0, 400., 120], [0, 0, 1]])
    pixels = (K @ (points / points[:, 2:3]).T).T[:, :2].astype(np.float32)
    # Pretend RANSAC produced a large consensus but its refit returned a bad
    # translation. The iterative refit recovers a pose that actually fits.
    monkeypatch.setattr(cv2, 'solvePnP', lambda *a, **k: (True, np.zeros((3, 1)), np.zeros((3, 1))))
    rotation, translation, count = _refine_pnp(points, pixels, K, np.zeros((3, 1)),
                                                np.array([[1.], [0.], [0.]]),
                                                np.arange(20).reshape(-1, 1))
    assert count == 20
    np.testing.assert_allclose(translation, np.zeros(3))
    np.testing.assert_allclose(rotation, np.eye(3))
