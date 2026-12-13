"""Sentence embeddings for the two similarity checks (S3-2, S3-3).

One model, pinned to a commit, loaded on the CPU. The pipeline image installs
the CPU-only build of torch on x86 Linux and its compose service reserves no
GPU, so this cannot land on the card the model server and the trainer share,
whatever the host has.

The weights are baked into the image at build time:

    python pipeline/curate/embed.py     # downloads MODEL at REVISION

and the image then sets HF_HUB_OFFLINE=1, so a curation run never reaches the
network and never picks up a different model than the one it was tested with.

sentence-transformers is imported inside `load`, so everything else in the
package stays importable without it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# The commit of MODEL that the thresholds in dedupe.py were measured against.
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DEVICE = "cpu"


def load() -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL, revision=REVISION, device=DEVICE)


def similarity(model: Any, a: Sequence[str], b: Sequence[str]) -> list[list[float]]:
    """Cosine similarity of every text in `a` against every text in `b`."""
    if not a or not b:
        return [[] for _ in a]
    ea = model.encode(list(a), normalize_embeddings=True, show_progress_bar=False)
    eb = model.encode(list(b), normalize_embeddings=True, show_progress_bar=False)
    rows: list[list[float]] = (ea @ eb.T).tolist()
    return rows


if __name__ == "__main__":
    print(f"cached {MODEL}@{REVISION[:8]} on {load().device}")
