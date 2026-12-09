# Job image for the batch stages of the loop. Built from the repo root so the
# `pipeline` package is importable as it is everywhere else:
#
#   docker compose --profile pipeline run --rm pipeline python -m pipeline.curate.select
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Same rule as the api image: dependencies come from pyproject.toml + uv.lock,
# never from a list repeated here.
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
COPY pipeline/pyproject.toml pipeline/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
ENV PATH="/app/.venv/bin:$PATH"

COPY pipeline ./pipeline

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# A job image has no default job. Name one.
CMD ["python", "-c", "print('name a job, e.g. python -m pipeline.curate.select')"]
