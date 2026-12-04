"""Offline classical photogrammetry built on OpenCV.

This engine requires *no* external binaries and produces a real sparse point
cloud, camera poses and (optionally) a dense cloud.  It is the default backend
when COLMAP/OpenMVS are not installed, and a guaranteed-available fallback
otherwise.  Quality is lower than COLMAP/OpenMVS — see the README.

Pipeline
--------
1. Feature extraction (SIFT with ORB fallback) per image.
2. Neighbour-window + exhaustive pairwise matching (Lowe ratio test).
3. Incremental structure-from-motion (essential matrix seed, PnP registration,
   triangulation, cheirality filtering, optional bundle adjustment).
4. Optional dense MVS via semi-global block matching on the seed pair.
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..logging_utils import CancelledError, ProgressContext
from .engine_base import (
    Camera,
    ReconstructionContext,
    ReconstructionEngine,
    ReconstructionResult,
)

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


def _load_gray(path: str, max_size: int):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None, None, (0, 0), 1.0
    h, w = img.shape[:2]
    scale = min(1.0, max_size / max(w, h)) if max(w, h) > max_size else 1.0
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray, (img.shape[1], img.shape[0]), scale


def _build_K(width: int, height: int, focal_px: Optional[float]) -> np.ndarray:
    if not focal_px or focal_px <= 0:
        focal_px = 1.2 * width
    K = np.array([[focal_px, 0, width / 2.0],
                  [0, focal_px, height / 2.0],
                  [0, 0, 1.0]], dtype=np.float64)
    return K


def _extract_features(gray: np.ndarray, nfeatures: int):
    try:
        detector = cv2.SIFT_create(nfeatures=int(nfeatures))
        kp, desc = detector.detectAndCompute(gray, None)
    except Exception:
        detector = cv2.ORB_create(nfeatures=int(nfeatures))
        kp, desc = detector.detectAndCompute(gray, None)
    if desc is None or len(kp) == 0:
        return [], np.empty((0, 2), dtype=np.float32), None
    pts = np.array([k.pt for k in kp], dtype=np.float32)
    return kp, pts, desc


def _match(desc1, desc2, ratio: float = 0.75, kind: str = "sift"):
    if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
        return np.zeros((0, 2), dtype=np.int32)
    if desc1.dtype != desc2.dtype:
        return np.zeros((0, 2), dtype=np.int32)
    norm = cv2.NORM_L2 if desc1.dtype == np.float32 else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm)
    raw = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for m in raw:
        if len(m) == 2:
            if m[0].distance < ratio * m[1].distance:
                good.append((m[0].queryIdx, m[0].trainIdx))
    return np.array(good, dtype=np.int32).reshape(-1, 2)


def _verify_pair(m, kpts1, kpts2, K1, K2, threshold: float = 2.0):
    """Geometric verification of a candidate pair (COLMAP-style).

    Keep only matches consistent with a single rigid motion.  Self-similar
    textures (checkerboard aliasing) produce many ratio-test survivors that
    fit no epipolar geometry; feeding them to incremental SfM makes every
    downstream PnP fail.  Returns the filtered (M, 2) index array.
    """
    if len(m) < 8:
        return m
    p1 = kpts1[m[:, 0]].astype(np.float64)
    p2 = kpts2[m[:, 1]].astype(np.float64)
    E, mask = None, None
    # OpenCV's two-camera overload varies between versions. Normalise both
    # sets explicitly so different resolutions/focal lengths are supported.
    same_intrinsics = np.allclose(K1, K2)
    if same_intrinsics:
        ep1, ep2, camera, e_threshold = p1, p2, K1, threshold
    else:
        ep1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), K1, None).reshape(-1, 2)
        ep2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), K2, None).reshape(-1, 2)
        camera = np.eye(3)
        e_threshold = threshold / max(1.0, (K1[0, 0] + K2[0, 0]) / 2)
    try:
        E, mask = cv2.findEssentialMat(ep1, ep2, camera, method=cv2.RANSAC,
                                       threshold=e_threshold, prob=0.999)
    except cv2.error:
        E, mask = None, None
    if E is None or mask is None:
        # The 5-point solver crashes (solvePoly) on some near-degenerate
        # correspondence sets; fall back to the 8-point fundamental matrix,
        # which is enough to reject mismatched pairs.
        try:
            _, mask = cv2.findFundamentalMat(p1, p2, method=cv2.FM_RANSAC,
                                             ransacReprojThreshold=threshold,
                                             confidence=0.999)
        except cv2.error:
            return m[:0]
        if mask is None:
            return m[:0]
        keep = mask.ravel().astype(bool)
        return m[keep] if keep.sum() >= 8 else m[:0]
    if E.shape != (3, 3):
        # Stacked multi-hypothesis output: RANSAC mask alone is enough.
        keep = mask.ravel().astype(bool)
        return m[keep] if keep.sum() >= 8 else m[:0]
    try:
        _, _, _, mask_pose = cv2.recoverPose(E, ep1, ep2, camera, mask=mask)
        keep = (mask_pose if mask_pose is not None else mask).ravel().astype(bool)
    except cv2.error:
        keep = mask.ravel().astype(bool)
    if keep.sum() < 8:
        return m[:0]
    return m[keep]


def _solve_t_given_R(R, pts2d, pts3d, K):
    """Linear least-squares translation for a fixed rotation.

    For a proposed rotation, translation follows from
    b x (R X + t) = 0, which is linear in t. The proposal must still
    be independently checked; two-view rotations can also be ambiguous.
    """
    Kinv = np.linalg.inv(np.asarray(K, dtype=np.float64))
    A = np.empty((3 * len(pts2d), 3), dtype=np.float64)
    b = np.empty(3 * len(pts2d), dtype=np.float64)
    for i, (X, u) in enumerate(zip(np.asarray(pts3d, dtype=np.float64),
                                   np.asarray(pts2d, dtype=np.float64))):
        brg = Kinv @ np.array([u[0], u[1], 1.0])
        bx = np.array([[0.0, -brg[2], brg[1]],
                       [brg[2], 0.0, -brg[0]],
                       [-brg[1], brg[0], 0.0]])
        Y = R @ X
        A[3 * i:3 * i + 3] = bx
        b[3 * i:3 * i + 3] = -(bx @ Y)
    t, *_ = np.linalg.lstsq(A, b, rcond=None)
    return t if np.all(np.isfinite(t)) else None


def _reproj_inlier_count(R, t, pts2d, pts3d, K, thresh: float = 4.0) -> int:
    Xc = np.asarray(R, dtype=np.float64) @ np.asarray(pts3d, dtype=np.float64).T \
        + np.asarray(t, dtype=np.float64).reshape(3, 1)
    z = Xc[2]
    ok = z > 1e-6
    if not np.any(ok):
        return 0
    uv = (np.asarray(K, dtype=np.float64) @ (Xc[:, ok] / z[ok])).T[:, :2]
    err = np.linalg.norm(uv - np.asarray(pts2d, dtype=np.float64)[ok], axis=1)
    return int((err < thresh).sum())



def _refine_pnp(c3d, c2d, K, rvec, tvec, inliers):
    """Refit a RANSAC consensus and score the actual returned pose."""
    best_R, best_t, best_count = None, None, 0
    try:
        ids = np.asarray(inliers).ravel().astype(int)
        candidates = [(rvec, tvec)]
        try:
            refined, rv, tv = cv2.solvePnP(
                c3d[ids], c2d[ids], K, None, flags=cv2.SOLVEPNP_ITERATIVE)
            if refined:
                candidates.append((rv, tv))
        except cv2.error:
            pass
        for rv, tv in candidates:
            rotation, _ = cv2.Rodrigues(rv)
            translation = np.asarray(tv, dtype=np.float64).ravel()
            count = _reproj_inlier_count(rotation, translation, c2d, c3d, K)
            if count > best_count:
                best_R, best_t, best_count = rotation, translation, count
    except (cv2.error, ValueError, IndexError):
        pass
    return best_R, best_t, best_count

def _essential_inliers(pts1, pts2, K, K2=None):
    # Guard against degenerate / collinear correspondence sets that make the
    # 5-point solver (and its polynomial root finder) blow up.
    if pts1 is None or pts2 is None or len(pts1) < 8:
        return 0, None, None
    try:
        if (np.std(pts1, axis=0) < 1e-3).all() or (np.std(pts2, axis=0) < 1e-3).all():
            return 0, None, None
        threshold = 1.0
        if K2 is not None and not np.allclose(K, K2):
            pts1 = cv2.undistortPoints(np.asarray(pts1, dtype=np.float64).reshape(-1, 1, 2), K, None).reshape(-1, 2)
            pts2 = cv2.undistortPoints(np.asarray(pts2, dtype=np.float64).reshape(-1, 1, 2), K2, None).reshape(-1, 2)
            threshold = 1.0 / max(1.0, (K[0, 0] + K2[0, 0]) / 2)
            K = np.eye(3)
        E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC,
                                       threshold=threshold, prob=0.999)
        if E is None or mask is None:
            return 0, None, None
        _, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, K, mask=mask)
        if R is None or t is None:
            return 0, None, None
        n = int(np.count_nonzero(mask_pose)) if mask_pose is not None else 0
        return n, (R, t), mask_pose
    except cv2.error:
        return 0, None, None


def _batch_rodrigues(rvecs: np.ndarray) -> np.ndarray:
    """Vectorised Rodrigues: (N,3) angle-axis -> (N,3,3) rotation matrices."""
    theta = np.linalg.norm(rvecs, axis=1, keepdims=True)           # (N,1)
    k = rvecs / np.clip(theta, 1e-12, None)                        # unit axis
    Kx = np.zeros((len(rvecs), 3, 3), dtype=np.float64)
    Kx[:, 0, 1] = -k[:, 2]; Kx[:, 0, 2] = k[:, 1]
    Kx[:, 1, 0] = k[:, 2];  Kx[:, 1, 2] = -k[:, 0]
    Kx[:, 2, 0] = -k[:, 1]; Kx[:, 2, 1] = k[:, 0]
    eye = np.eye(3, dtype=np.float64)[None]
    th = theta[..., None]
    return eye + np.sin(th) * Kx + (1.0 - np.cos(th)) * (Kx @ Kx)


def _triangulate(P1, P2, pts1, pts2):
    if len(pts1) == 0:
        return np.zeros((0, 3))
    X = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
    X = X[:3] / X[3:]
    return X.T


def _triangulation_ok(X, R1, t1, R2, t2, min_angle_deg=1.5):
    """Cheirality + minimum-parallax mask for triangulated points.

    Points triangulated from near-parallel rays land arbitrarily far away and
    wreck subsequent PnP/bundle adjustment, so require positive depth in both
    cameras *and* a minimum angle between the viewing rays.
    """
    if len(X) == 0:
        return np.zeros(0, dtype=bool)
    z1 = (X @ R1.T + np.asarray(t1).ravel())[:, 2]
    z2 = (X @ R2.T + np.asarray(t2).ravel())[:, 2]
    C1 = -np.asarray(R1).T @ np.asarray(t1).ravel()
    C2 = -np.asarray(R2).T @ np.asarray(t2).ravel()
    v1 = C1[None, :] - X
    v2 = C2[None, :] - X
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    ok = np.isfinite(X).all(axis=1) & (z1 > 0) & (z2 > 0) & (n1 > 1e-9) & (n2 > 1e-9)
    cosang = np.ones(len(X))
    np.divide(np.einsum("ij,ij->i", v1, v2), n1 * n2, out=cosang, where=ok)
    ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    return ok & (ang >= min_angle_deg)


class OpenCVFallbackEngine(ReconstructionEngine):
    name = "opencv"

    @staticmethod
    def available() -> bool:
        return cv2 is not None

    # ------------------------------------------------------------------
    def reconstruct(self, ctx: ReconstructionContext) -> ReconstructionResult:
        if cv2 is None:  # pragma: no cover
            raise RuntimeError("OpenCV is not available")
        ctx.check_cancel()
        settings = ctx.settings
        images = ctx.image_set
        n = len(images)
        bus = ctx.bus

        if n == 0:
            bus.error("No images provided")
            return ReconstructionResult()

        if n == 1:
            bus.log("Single image: SfM impossible, returning empty geometry. "
                    "The pipeline will build an approximate textured billboard.",
                    level="warning")
            return ReconstructionResult(stats={"single_image": True})

        work = os.path.join(ctx.workdir, "opencv")
        os.makedirs(work, exist_ok=True)

        # --- 1. feature extraction ------------------------------------
        with ProgressContext(bus, "feature_extraction", 0.0, 0.2) as sub:
            grays, kps, descs, kpts, Ks = [], [], [], [], []
            for i, rec in enumerate(images):
                img, gray, (w, h), scale = _load_gray(rec.path, settings.max_image_size)
                if gray is None:
                    raise RuntimeError(f"Cannot read image {rec.path}")
                focal = rec.focal_pixels
                K = _build_K(w, h, focal * scale if focal else None)
                kp, pts, desc = _extract_features(gray, settings.num_features)
                grays.append(gray)
                kps.append(kp)
                kpts.append(pts)
                descs.append(desc)
                Ks.append(K)
                sub((i + 1) / n, rec.filename)

        # --- 2. pairwise matching -------------------------------------
        with ProgressContext(bus, "image_matching", 0.2, 0.45) as sub:
            kind = "sift" if descs[0] is not None and descs[0].dtype == np.float32 else "orb"
            window = min(n, max(5, n // 2))
            matches: Dict[Tuple[int, int], np.ndarray] = {}
            pairs = []
            for i in range(n):
                for j in range(i + 1, min(n, i + window + 1)):
                    pairs.append((i, j))
            if n <= 20:  # exhaustive for small sets
                pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
            for idx, (i, j) in enumerate(pairs):
                ctx.check_cancel()
                m = _match(descs[i], descs[j], kind=kind)
                if len(m) >= 15:
                    m = _verify_pair(m, kpts[i], kpts[j], Ks[i], Ks[j])
                    if len(m) >= 8:
                        matches[(i, j)] = m
                sub(idx / max(1, len(pairs)))

        if not matches:
            bus.error("No reliable image matches found — check overlap/quality.")
            return ReconstructionResult(stats={"matched_pairs": 0})

        # --- 3. incremental SfM ---------------------------------------
        result = self._incremental_sfm(ctx, images, kpts, Ks, matches, n)
        result.keypoints = kpts
        result.stats.update({"matched_pairs": len(matches), "engine": "opencv"})

        # --- 4. optional dense MVS ------------------------------------
        if settings.dense:
            try:
                dense = self._dense_mvs(ctx, images, Ks, result)
                result.dense_points = dense
            except Exception as exc:  # pragma: no cover - degrade gracefully
                bus.log(f"Dense MVS skipped: {exc}", level="warning")

        bus.log(f"OpenCV engine finished: {result.point_count()} sparse points, "
                f"{len(result.cameras)} cameras.", level="info")
        return result

    # ------------------------------------------------------------------
    def _incremental_sfm(self, ctx, images, kpts, Ks, matches, n):
        bus = ctx.bus
        with ProgressContext(bus, "sparse_reconstruction", 0.45, 0.9) as sub:
            # Choose seed pair with most essential-matrix inliers.
            best = None
            for (i, j), m in matches.items():
                p1, p2 = kpts[i][m[:, 0]], kpts[j][m[:, 1]]
                ninl, pose, mask = _essential_inliers(p1, p2, Ks[i], Ks[j])
                if pose is None:
                    continue
                score = ninl
                if best is None or score > best[0]:
                    best = (score, i, j, m, pose, mask)
            if best is None:
                raise RuntimeError("Could not initialise a seed pair")

            _, i0, i1, m01, (R1, t1), mask01 = best
            p0, p1 = kpts[i0][m01[:, 0]], kpts[i1][m01[:, 1]]
            P0 = Ks[i0] @ np.hstack([np.eye(3), np.zeros((3, 1))])
            P1 = Ks[i1] @ np.hstack([R1, t1.reshape(3, 1)])
            X = cv2.triangulatePoints(P0, P1, p0.T, p1.T)
            X = X[:3] / X[3:]
            inl = mask01.astype(bool).ravel()
            X = X.T[inl]
            p0, p1 = p0[inl], p1[inl]
            # Reject near-parallel-ray garbage (world frame == camera i0).
            keep_tri = _triangulation_ok(X, np.eye(3), np.zeros(3), R1, t1.ravel())
            X, p0, p1 = X[keep_tri], p0[keep_tri], p1[keep_tri]
            inl_idx = np.where(inl)[0][keep_tri]
            m01 = m01[inl_idx]

            # World frame == camera 0.
            cameras: List[Camera] = [
                Camera(i0, images.records[i0].path, int(round(2 * Ks[i0][0, 2])), int(round(2 * Ks[i0][1, 2])),
                       np.eye(3), np.zeros(3), Ks[i0]),
                Camera(i1, images.records[i1].path, int(round(2 * Ks[i1][0, 2])), int(round(2 * Ks[i1][1, 2])),
                       R1, t1.ravel(), Ks[i1]),
            ]
            cam_by_idx = {c.image_idx: c for c in cameras}
            # Track 3D points and their observations (image_idx -> kp_idx).
            points3d = [X[k] for k in range(X.shape[0])]
            obs: List[Dict[int, int]] = [
                {i0: int(m01[k, 0]), i1: int(m01[k, 1])}
                for k in range(m01.shape[0])
            ]
            # Fast lookup: image_idx -> {kp_idx: [point_ids]}
            obs_index: Dict[int, Dict[int, List[int]]] = {}
            for pid, ob in enumerate(obs):
                for img, kp in ob.items():
                    obs_index.setdefault(int(img), {}).setdefault(int(kp), []).append(pid)
            points3d, obs, obs_index = self._prune_far(points3d, obs, obs_index)
            registered = {i0, i1}

            # Order remaining images by number of matches to registered set.
            remaining = set(range(n)) - registered
            # Candidates are NOT discarded on the first failed pose: later
            # registrations add correspondences and a retry can succeed.
            # A retry only happens when the correspondence count grew since
            # the last failure, which bounds the total number of attempts.
            failed_corr: Dict[int, int] = {}
            while remaining:
                ctx.check_cancel()
                best_cand = None
                for cand in remaining:
                    corr_2d, corr_3d, corr_refs = [], [], []
                    seen_points, seen_keypoints = set(), set()
                    for reg in sorted(registered):
                        key = (min(cand, reg), max(cand, reg))
                        if key not in matches:
                            continue
                        m = matches[key]
                        a, b = (m[:, 0], m[:, 1]) if cand > reg else (m[:, 1], m[:, 0])
                        reg_kps = a.astype(int)
                        cand_kps = b.astype(int)
                        for reg_kp, cand_kp in zip(reg_kps, cand_kps):
                            rk = int(reg_kp)
                            if rk not in obs_index.get(reg, {}):
                                continue
                            for pid in obs_index[reg][rk]:
                                if (cand in obs[pid] or pid in seen_points or
                                        int(cand_kp) in seen_keypoints):
                                    continue
                                seen_points.add(pid)
                                seen_keypoints.add(int(cand_kp))
                                corr_2d.append(kpts[cand][int(cand_kp)])
                                corr_3d.append(points3d[pid])
                                corr_refs.append((pid, int(cand_kp)))
                                break
                    if (len(corr_3d) >= 8 and
                            len(corr_3d) > failed_corr.get(cand, -1) and
                            (best_cand is None or
                             len(corr_3d) > best_cand[1])):
                        best_cand = (cand, len(corr_3d),
                                     np.array(corr_2d, dtype=np.float32),
                                     np.array(corr_3d, dtype=np.float32), corr_refs)
                if best_cand is None:
                    if os.environ.get("PTM_DEBUG"):
                        dbg_corr = {}
                        for cand in remaining:
                            cnt = 0
                            for reg in registered:
                                key = (min(cand, reg), max(cand, reg))
                                if key not in matches:
                                    continue
                                m = matches[key]
                                a = m[:, 0] if cand > reg else m[:, 1]
                                cnt += sum(1 for rk in a.astype(int)
                                           if rk in obs_index.get(reg, {}))
                            dbg_corr[cand] = (cnt, failed_corr.get(cand))
                        print(f"[sfm] STOP remaining={sorted(remaining)} "
                              f"corr/failed={dbg_corr}", flush=True)
                    break
                cand, _cnt, c2d, c3d, corr_refs = best_cand
                K = Ks[cand]
                try:
                    ok, rvec, tvec, inl_pnp = cv2.solvePnPRansac(
                        c3d, c2d, K, None, iterationsCount=200,
                        reprojectionError=4.0, confidence=0.99,
                        flags=cv2.SOLVEPNP_EPNP)
                except cv2.error:
                    ok, rvec, tvec, inl_pnp = False, None, None, None
                if os.environ.get("PTM_DEBUG"):
                    print(f"[sfm] try cand={cand} corr={_cnt} "
                          f"pnp_ok={bool(ok)} inl={0 if inl_pnp is None else len(inl_pnp)}",
                          flush=True)
                # OpenCV's RANSAC mask can refer to its pre-refit model; EPNP
                # may return a substantially different pose after refitting.
                # Refine on the consensus, then independently verify the final
                # pose rather than trusting that stale mask.
                R, t_new = None, None
                n_pnp = 0
                if ok and inl_pnp is not None and len(inl_pnp) >= 6:
                    R, t_new, n_pnp = _refine_pnp(c3d, c2d, K, rvec, tvec, inl_pnp)
                pnp_valid = n_pnp >= 6 and n_pnp >= 0.35 * len(c3d)
                if not pnp_valid:
                    R, t_new = None, None
                # A near-planar 3D cloud (one cube face) makes PnP ambiguous:
                # several poses reproject it equally well, so a wrong pose can
                # still score 24/25 inliers.  Cross-check against the relative
                # pose from the essential matrix of the strongest registered
                # partner; also gives a pose when PnP itself failed.
                Xc = np.asarray(c3d, dtype=np.float64)
                sv = np.linalg.svd(Xc - Xc.mean(0), compute_uv=False)
                planar = sv[0] > 1e-9 and sv[2] < 0.05 * sv[0]
                if (not pnp_valid) or planar:
                    best_e = None  # (inlier_count, world rotation)
                    for reg in registered:
                        key = (min(cand, reg), max(cand, reg))
                        if key not in matches or len(matches[key]) < 10:
                            continue
                        m = matches[key]
                        a, b = ((m[:, 0], m[:, 1]) if cand > reg
                                else (m[:, 1], m[:, 0]))
                        ninl, pose_e, _ = _essential_inliers(
                            kpts[reg][a.astype(int)],
                            kpts[cand][b.astype(int)], Ks[reg], Ks[cand])
                        if pose_e is None or ninl < 10:
                            continue
                        R_w = pose_e[0] @ cam_by_idx[reg].R
                        if best_e is None or ninl > best_e[0]:
                            best_e = (ninl, R_w)
                    if best_e is not None:
                        R_E = best_e[1]
                        t_E = _solve_t_given_R(R_E, c2d, c3d, K)
                        n_E = (_reproj_inlier_count(R_E, t_E, c2d, c3d, K)
                               if t_E is not None else 0)
                        e_ok = (t_E is not None and n_E >= 6 and
                                n_E >= 0.35 * len(c3d))
                        if not pnp_valid:
                            if e_ok:
                                R, t_new = R_E, t_E
                            else:
                                failed_corr[cand] = _cnt
                                continue
                        elif planar and e_ok:
                            # Both poses fit at 4 px; the tiny off-plane
                            # component of the cloud decides at 1 px.
                            ang = np.degrees(np.arccos(np.clip(
                                (np.trace(R.T @ R_E) - 1) / 2, -1, 1)))
                            if ang > 10.0:
                                n1_pnp = _reproj_inlier_count(
                                    R, t_new, c2d, c3d, K, thresh=1.0)
                                n1_E = _reproj_inlier_count(
                                    R_E, t_E, c2d, c3d, K, thresh=1.0)
                                if n1_E > n1_pnp:
                                    R, t_new = R_E, t_E
                if R is None or t_new is None:
                    failed_corr[cand] = _cnt
                    continue
                tvec = t_new
                # Pose sanity: PnP on degenerate points can return a camera
                # far away from the scene or nearly coincident with an
                # existing camera.  Require the new centre to sit at a
                # distance from the scene comparable to the registered cams.
                C = -R.T @ tvec.ravel()
                if points3d:
                    P = np.asarray(points3d, dtype=np.float64)
                    ctr = np.median(P, axis=0)
                    d_new = float(np.linalg.norm(C - ctr))
                    d_exist = [float(np.linalg.norm(-c.R.T @ c.t - ctr))
                               for c in cameras]
                    d_ref = float(np.median(d_exist)) + 1e-9
                    if not (0.3 * d_ref <= d_new <= 3.0 * d_ref):
                        failed_corr[cand] = _cnt
                        continue
                depths = (R @ np.asarray(c3d).T + tvec.reshape(3, 1))[2]
                if np.median(depths) <= 0:
                    failed_corr[cand] = _cnt
                    continue
                # Pose validation: triangulate this view against its best
                # registered partner.  A duplicate/ambiguous pose yields a
                # near-zero baseline and almost no valid 3D points.
                best_reg, best_cnt = None, 0
                for reg in registered:
                    key = (min(cand, reg), max(cand, reg))
                    if key in matches and len(matches[key]) > best_cnt:
                        best_cnt = len(matches[key])
                        best_reg = reg
                if best_reg is not None:
                    key = (min(cand, best_reg), max(cand, best_reg))
                    m = matches[key]
                    a, b = (m[:, 0], m[:, 1]) if cand > best_reg else (m[:, 1], m[:, 0])
                    rc = cam_by_idx[best_reg]
                    Pc = Ks[cand] @ np.hstack([R, tvec.reshape(3, 1)])
                    Pr = Ks[best_reg] @ np.hstack([rc.R, rc.t.reshape(3, 1)])
                    Xv = _triangulate(Pr, Pc,
                                      kpts[best_reg][a.astype(int)].astype(np.float64),
                                      kpts[cand][b.astype(int)].astype(np.float64))
                    valid = int(_triangulation_ok(Xv, rc.R, rc.t.ravel(),
                                                  R, tvec.ravel()).sum())
                    if valid < max(6, int(0.05 * best_cnt)):
                        failed_corr[cand] = _cnt
                        continue
                new_cam = Camera(cand, images.records[cand].path,
                                 int(round(2 * K[0, 2])), int(round(2 * K[1, 2])), R, tvec.ravel(), K)
                cameras.append(new_cam)
                cam_by_idx[cand] = new_cam
                registered.add(cand)
                remaining.discard(cand)

                # Extend existing tracks only where the accepted pose agrees
                # with the observation. This makes them available to later views.
                camera_points = (R @ c3d.T + tvec.reshape(3, 1)).T
                for row, (pid, kp) in enumerate(corr_refs):
                    x = camera_points[row]
                    if x[2] <= 1e-6:
                        continue
                    uv = K @ (x / x[2])
                    if np.linalg.norm(uv[:2] - c2d[row]) < 4.0:
                        obs[pid][cand] = kp
                        obs_index.setdefault(cand, {}).setdefault(kp, []).append(pid)

                # Triangulate new points between this camera and its neighbours.
                for reg in list(registered):
                    if reg == cand:
                        continue
                    key = (min(cand, reg), max(cand, reg))
                    if key not in matches:
                        continue
                    m = matches[key]
                    a, b = (m[:, 0], m[:, 1]) if cand > reg else (m[:, 1], m[:, 0])
                    Pc = Ks[cand] @ np.hstack([R, tvec.reshape(3, 1)])
                    Pr = Ks[reg] @ np.hstack([cam_by_idx[reg].R,
                                              cam_by_idx[reg].t.reshape(3, 1)])
                    tri_pairs = []
                    for reg_kp, cand_kp in zip(a.astype(int), b.astype(int)):
                        if (int(reg_kp) in obs_index.get(reg, {}) or
                                int(cand_kp) in obs_index.get(cand, {})):
                            continue
                        tri_pairs.append((reg_kp, cand_kp))
                    if not tri_pairs:
                        continue
                    treg = np.array([kp for kp, _ in tri_pairs])
                    tcnd = np.array([kp for _, kp in tri_pairs])
                    Xn = _triangulate(Pr, Pc,
                                      kpts[reg][treg].astype(np.float64),
                                      kpts[cand][tcnd].astype(np.float64))
                    rc = cam_by_idx[reg]
                    good = _triangulation_ok(Xn, rc.R, rc.t.ravel(), R, tvec.ravel())
                    for k in np.where(good)[0]:
                        reg_kp, cand_kp = tri_pairs[k]
                        points3d.append(Xn[k])
                        pid = len(points3d) - 1
                        new_ob = {reg: int(reg_kp), cand: int(cand_kp)}
                        obs.append(new_ob)
                        for img, kp in new_ob.items():
                            obs_index.setdefault(int(img), {}).setdefault(int(kp), []).append(pid)
                # Keep only points consistent with the scene scale so the next
                # PnP step sees well-conditioned 3D-2D correspondences.
                points3d, obs, obs_index = self._prune_far(points3d, obs, obs_index)
                sub(1.0 - len(remaining) / max(1, n - 2))

            # Build sparse point array + outlier filter by reprojection error.
            if points3d:
                pts3 = np.array(points3d, dtype=np.float64)
                pts3, obs = self._filter_outliers(cameras, kpts, pts3, obs,
                                                  ctx.settings.outlier_ratio)
            else:
                pts3 = np.zeros((0, 3))

            # Optional bundle adjustment.
            if 0 < len(pts3) < 1500 and len(cameras) < 40:
                try:
                    pts3 = self._bundle_adjust(cameras, kpts, pts3, obs)
                except Exception:  # pragma: no cover
                    pass

        return ReconstructionResult(
            sparse_points=pts3 if pts3.shape[0] else None,
            cameras=cameras,
            stats={"registered_cameras": len(cameras)},
        )

    @staticmethod
    def _prune_far(points3d, obs, obs_index, factor=5.0):
        """Drop points far from the cloud median (near-parallel-ray garbage)."""
        if len(points3d) < 8:
            return points3d, obs, obs_index
        P = np.asarray(points3d, dtype=np.float64)
        ctr = np.median(P, axis=0)
        d = np.linalg.norm(P - ctr, axis=1)
        med = np.median(d)
        if med <= 0:
            return points3d, obs, obs_index
        keep = np.where(d <= factor * med)[0]
        if len(keep) == len(points3d):
            return points3d, obs, obs_index
        remap = {int(old): new for new, old in enumerate(keep)}
        points3d = [points3d[i] for i in keep]
        obs = [obs[i] for i in keep]
        new_index: Dict[int, Dict[int, List[int]]] = {}
        for pid, ob in enumerate(obs):
            for img, kp in ob.items():
                new_index.setdefault(int(img), {}).setdefault(int(kp), []).append(pid)
        return points3d, obs, new_index

    @staticmethod
    def _filter_outliers(cameras, kpts, pts3, obs, outlier_ratio):
        # Geometric sanity: triangulation of near-parallel rays yields points
        # arbitrarily far from the scene.  Keep points within a robust radius
        # of the point-cloud centroid (5x the median distance).
        if len(pts3) >= 5:
            centroid = np.median(pts3, axis=0)
            d = np.linalg.norm(pts3 - centroid, axis=1)
            med = np.median(d)
            if med > 0:
                keep_geo = d <= 5.0 * med
                if not keep_geo.all():
                    remap_geo = np.where(keep_geo)[0]
                    pts3 = pts3[keep_geo]
                    obs = [obs[i] for i in remap_geo]
        errs = []
        for pid, ob in enumerate(obs):
            max_e = 0.0
            for im_idx, kp_idx in ob.items():
                cam = next(c for c in cameras if c.image_idx == im_idx)
                uv = cam.project(pts3[pid].reshape(1, 3))[0]
                kp = kpts[im_idx][kp_idx]
                e = float(np.linalg.norm(uv - kp))
                max_e = max(max_e, e)
            errs.append(max_e)
        errs = np.array(errs)
        if len(errs) == 0:
            return pts3, obs
        thr = np.quantile(errs, 1.0 - outlier_ratio)
        keep = errs <= max(thr, 5.0)
        idx = np.where(keep)[0]
        remap = {old: new for new, old in enumerate(idx)}
        new_obs = []
        for old in idx:
            new_ob = {im: kp for im, kp in obs[old].items()}
            new_obs.append(new_ob)
        return pts3[idx], new_obs

    @staticmethod
    def _bundle_adjust(cameras, kpts, pts3, obs):
        from scipy.optimize import least_squares

        cam_index = {c.image_idx: i for i, c in enumerate(cameras)}
        # Parametrise cameras as angle-axis (3) + translation (3).
        cam_params = []
        for c in cameras:
            r, _ = cv2.Rodrigues(c.R)
            cam_params.append(np.concatenate([r.ravel(), c.t.ravel()]))
        cam_params = np.array(cam_params, dtype=np.float64).ravel()
        pts_param = pts3.ravel().astype(np.float64)

        cam_ids, pt_ids, kp_uv = [], [], []
        for pid, ob in enumerate(obs):
            for im_idx, kp_idx in ob.items():
                cam_ids.append(cam_index[im_idx])
                pt_ids.append(pid)
                kp_uv.append(kpts[im_idx][kp_idx])
        cam_ids = np.asarray(cam_ids, dtype=np.int64)
        pt_ids = np.asarray(pt_ids, dtype=np.int64)
        kp_uv = np.asarray(kp_uv, dtype=np.float64)
        Ks_obs = np.stack([cameras[ci].K for ci in cam_ids])  # (N,3,3)
        ncam = len(cameras)

        def residuals(p):
            cp = p[:ncam * 6].reshape(ncam, 6)
            pp = p[ncam * 6:].reshape(-1, 3)
            Rs = _batch_rodrigues(cp[:, :3])                       # (ncam,3,3)
            R = Rs[cam_ids]                                        # (N,3,3)
            t = cp[cam_ids, 3:]                                    # (N,3)
            Xc = np.einsum("nij,nj->ni", R, pp[pt_ids]) + t
            z = Xc[:, 2:3]
            z = np.where(np.abs(z) < 1e-12, 1e-12, z)
            Xn = Xc / z
            uv = np.einsum("nij,nj->ni", Ks_obs, Xn)
            return (uv[:, :2] - kp_uv).ravel()

        x0 = np.concatenate([cam_params, pts_param])
        cost0 = float(np.sum(residuals(x0) ** 2))
        sol = least_squares(residuals, x0, method="lm", max_nfev=20)
        out = sol.x[ncam * 6:].reshape(-1, 3)
        # Divergence guard: LM can blow up on degenerate geometry.  Accept the
        # refinement only if it actually reduced reprojection error and did not
        # scatter points absurdly far from the input cloud.
        spread0 = np.linalg.norm(pts3 - np.median(pts3, axis=0), axis=1).max()
        spread1 = np.linalg.norm(out - np.median(out, axis=0), axis=1).max()
        if (not np.all(np.isfinite(sol.x)) or sol.cost * 2 > cost0 or
                spread1 > 10.0 * max(spread0, 1e-9)):
            return pts3
        # update camera poses
        for i, c in enumerate(cameras):
            rvec = sol.x[i * 6:i * 6 + 3]
            tvec = sol.x[i * 6 + 3:i * 6 + 6]
            R, _ = cv2.Rodrigues(rvec)
            c.R = R
            c.t = tvec
        return out

    # ------------------------------------------------------------------
    def _dense_mvs(self, ctx, images, Ks, result: ReconstructionResult):
        bus = ctx.bus
        with ProgressContext(bus, "dense_reconstruction", 0.9, 0.98) as sub:
            # Use the registered pair with the most 3D points in common.
            cams = {c.image_idx: c for c in result.cameras}
            i0, i1 = result.cameras[0].image_idx, result.cameras[1].image_idx
            img0, gray0, _, _ = _load_gray(images.records[i0].path, ctx.settings.max_image_size)
            img1, gray1, _, _ = _load_gray(images.records[i1].path, ctx.settings.max_image_size)
            K, K1 = Ks[i0], Ks[i1]
            if gray0 is None or gray1 is None or gray0.shape != gray1.shape:
                bus.log("Dense stereo skipped: seed images have different sizes.", level="warning")
                return None
            R0, t0 = cams[i0].R, cams[i0].t
            R1, t1 = cams[i1].R, cams[i1].t
            R_rel = R1 @ R0.T
            t_rel = t1 - R1 @ R0.T @ t0
            R0t, R1t, P0t, P1t, Q, _, _ = cv2.stereoRectify(
                K, None, K1, None, gray0.shape[::-1], R_rel, t_rel, alpha=0)
            mapLx, mapLy = cv2.initUndistortRectifyMap(K, None, R0t, P0t[:3, :3],
                                                        gray0.shape[::-1], cv2.CV_32F)
            mapRx, mapRy = cv2.initUndistortRectifyMap(K1, None, R1t, P1t[:3, :3],
                                                        gray1.shape[::-1], cv2.CV_32F)
            r0 = cv2.remap(gray0, mapLx, mapLy, cv2.INTER_LINEAR)
            r1 = cv2.remap(gray1, mapRx, mapRy, cv2.INTER_LINEAR)
            wsize = 5
            sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=64,
                                         blockSize=wsize, P1=8 * 3 * wsize**2,
                                         P2=32 * 3 * wsize**2, mode=cv2.STEREO_SGBM_MODE_SGBM)
            disp = sgbm.compute(r0, r1).astype(np.float32) / 16.0
            pts3d = cv2.reprojectImageTo3D(disp, Q, handleMissingValues=True)
            mask = ((disp > 1.0) & np.isfinite(pts3d).all(axis=2) &
                    (pts3d[:, :, 2] > 0))
            pts = pts3d[mask].astype(np.float64)
            if not len(pts):
                return None
            # Q returns points in the rectified left-camera frame. Undo both
            # rectification and the left camera's world-to-camera transform.
            pts = (R0.T @ (R0t.T @ pts.T - t0.reshape(3, 1))).T
            if result.sparse_points is not None and len(result.sparse_points) >= 4:
                sparse = np.asarray(result.sparse_points)
                center = np.median(sparse, axis=0)
                radius = np.median(np.linalg.norm(sparse - center, axis=1))
                if radius > 1e-9:
                    pts = pts[np.linalg.norm(pts - center, axis=1) <= 5 * radius]
            if len(pts) < 4:
                return None
            if len(pts) > 200_000:
                pts = pts[np.linspace(0, len(pts) - 1, 200_000, dtype=int)]
            sub(1.0)
            return pts
