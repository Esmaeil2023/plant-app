# ── Stage 1: builder ──────────────────────────────────────────────────────────
# We use a two-stage build so the final image doesn't contain pip, build tools,
# or the pip cache — only what's needed to run the app.
FROM python:3.13-slim AS builder

# Set the working directory inside the container.
# All subsequent COPY and RUN commands operate relative to this path.
WORKDIR /app

# Copy only the requirements file first.
# Docker caches each layer. If requirements.txt hasn't changed, Docker skips
# the pip install step entirely on the next build — much faster rebuilds.
COPY requirements.txt .

# Install dependencies into a separate directory (/install) rather than the
# system Python. This makes it easy to copy just the installed packages into
# the final stage without dragging along pip itself.
#
# --no-cache-dir: don't save the pip download cache inside the image layer.
# --prefix=/install: install packages here instead of site-packages.
#
# CPU-only PyTorch: the default torch wheel bundles CUDA (~2 GB).
# We override the index URL to get the CPU-only build (~200 MB).
# This keeps the image small enough to actually deploy.
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --prefix=/install \
    -r requirements.txt


# ── Stage 2: runtime ──────────────────────────────────────────────────────────
# Start fresh from the same slim base — none of the builder's pip cache,
# build tools, or intermediate files carry over.
FROM python:3.13-slim

WORKDIR /app

# Copy the installed packages from the builder stage.
# /install/lib/pythonX.Y/site-packages → the runtime Python's site-packages.
COPY --from=builder /install /usr/local

# Copy application source. We do this after installing dependencies so that
# changing app code doesn't invalidate the (slow) pip install layer.
COPY src/      src/
COPY api/      api/
COPY config_species.yaml  .
COPY config_disease.yaml  .

# Copy trained model weights if they exist (optional — the app handles missing
# model files gracefully with a FileNotFoundError message).
COPY models/   models/

# Expose the port uvicorn will listen on.
# EXPOSE is documentation — it doesn't actually open a port. You still need
# -p 8000:8000 when running `docker run`.
EXPOSE 8000

# Default command: start the FastAPI server.
# --host 0.0.0.0 is required inside Docker; the default 127.0.0.1 only
# accepts connections from inside the container, so the port mapping
# from the host would never reach it.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
