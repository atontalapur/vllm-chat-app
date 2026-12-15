# Trainer image. Built from the repo root, like the pipeline image:
#
#   docker compose --profile train run --rm trainer
#
# torch comes from PyPI: the CUDA build on x86_64 (the GPU box), the CPU build
# on arm64 (a laptop, for the smoke run). The CUDA runtime libraries ship in
# the wheels, so the base image is plain Python and the host only needs the
# NVIDIA container toolkit, which vLLM already requires.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # The job runs as the calling user, who has no home in the image.
    HOME=/tmp

# trl computes the loss with a Triton kernel on CUDA, and Triton compiles a
# small C module the first time it runs. Without a compiler the first training
# step fails.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
COPY pipeline/train/pyproject.toml pipeline/train/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
ENV PATH="/app/.venv/bin:$PATH"

COPY pipeline ./pipeline

CMD ["python", "-m", "pipeline.train.qlora"]
