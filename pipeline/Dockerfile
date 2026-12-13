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

# The embedding model, baked in at the pinned revision so a run needs no
# network and cannot pick up a different model. Only embed.py is copied for
# this step, so editing any other file does not download it again.
ENV HF_HOME=/opt/hf
COPY pipeline/curate/embed.py /tmp/embed.py
RUN python /tmp/embed.py && chmod -R a+rX /opt/hf && rm /tmp/embed.py
ENV HF_HUB_OFFLINE=1

COPY pipeline ./pipeline

# No chown of /app: nothing writes there, and a recursive chown would copy
# the whole virtualenv, torch included, into a second layer.
RUN useradd -m -u 1000 appuser
USER appuser

# A job image has no default job. Name one.
CMD ["python", "-c", "print('name a job, e.g. python -m pipeline.curate.select')"]
