# ---- Stage 1: build the React/Vite frontend -------------------------------
FROM node:20-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- Stage 2: Python app + pre-built indexes -------------------------------
FROM python:3.11-slim

# git is needed for `git diff`-based incremental indexing and to clone the
# express.js showcase repo; build-essential covers any source builds pip falls
# back to for packages without a matching wheel.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Full repo (minus .dockerignore entries — .git, venv, node_modules, *.db)
# so the self-indexed demo matches what browsing the actual source shows.
COPY . .
COPY --from=frontend /frontend/dist ./frontend/dist

# HF Spaces containers run as a non-root user by convention; create one and
# make sure it owns everything, including the HF model cache written below.
RUN useradd -m -u 1000 appuser
ENV HF_HOME=/app/.cache/huggingface
RUN mkdir -p "$HF_HOME" && chown -R appuser:appuser /app

USER appuser
ENV PYTHONPATH=/app/src
ENV REPOGRAG_INDEX_DIR=/app/indexes

# Showcase repo used for the second demo entry in indexes/showcase.json.
RUN git clone --depth 1 https://github.com/expressjs/express.git /app/showcase_repos/express

# Build both indexes at image-build time (bakes in the ~320MB embedding model
# download too) so the first real user request isn't slow.
RUN python3 -m repograg.cli index . --db /app/indexes/repograg.db && \
    python3 -m repograg.cli index /app/showcase_repos/express --db /app/indexes/express.db

EXPOSE 7860
CMD ["uvicorn", "repograg.server:app", "--host", "0.0.0.0", "--port", "7860"]
