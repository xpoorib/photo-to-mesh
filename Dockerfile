FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY photo_to_mesh ./photo_to_mesh
RUN pip install --no-cache-dir .
ENTRYPOINT ["photo-to-mesh"]
