"""Wrapper over Zvec embedded vector store."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np

try:
    import zvec
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "zvec is required for vector storage. Install via `pip install zvec`."
    ) from exc


class ZvecStore:
    """Light abstraction around zvec index building and querying."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.index = zvec.Index(str(db_path))

    def build(self, embeddings: np.ndarray, metadata: Iterable[dict]) -> None:
        if embeddings.shape[0] != len(list(metadata)):
            raise ValueError("Embeddings and metadata length mismatch")
        self.index.add(embeddings, metadata)
        self.index.commit()

    def query(self, embedding: np.ndarray, top_k: int = 5) -> List[dict]:
        results = self.index.search(embedding, topk=top_k)
        return results  # already metadata-rich
