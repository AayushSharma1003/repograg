# ---- Stage 1: build the React/Vite frontend -------------------------------
FROM node:20-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- Stage 2: Python app ----------------------------------------------------
FROM python:3.11-slim

# git is needed for `git diff`-based incremental indexing and to clone the
# express.js showcase repo; build-essential covers any source builds pip falls
# back to for packages without a matching wheel.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch first — sentence-transformers will see it already installed
# and skip the multi-GB CUDA wheels (this Space has no GPU; the CUDA download
# was OOM-killing the build).
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.12.1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Full repo (minus .dockerignore entries — .git, venv, node_modules, *.db)
# so the self-indexed demo matches what browsing the actual source shows.
COPY . .
COPY --from=frontend /frontend/dist ./frontend/dist

# HF Spaces containers run as a non-root user by convention; create one and
# make sure it owns everything, including the HF model cache and the index
# directory written at container startup.
RUN useradd -m -u 1000 appuser
ENV HF_HOME=/app/.cache/huggingface
RUN mkdir -p "$HF_HOME" /app/indexes /app/showcase_repos && \
    chown -R appuser:appuser /app

USER appuser
ENV PYTHONPATH=/app/src
ENV REPOGRAG_INDEX_DIR=/app/indexes

# Showcase repo used for the second demo entry in indexes/showcase.json.
RUN git clone --depth 1 https://github.com/expressjs/express.git \
    /app/showcase_repos/express

# Indexing (embedding model download + embedding two repos) happens at
# container startup, not at build time — the builder VM was OOM-killing it.
COPY --chown=appuser:appuser docker-entrypoint.sh /app/docker-entrypoint.sh
RUN chmod +x /app/docker-entrypoint.sh
CMD ["/app/docker-entrypoint.sh"]

EXPOSE 7860
