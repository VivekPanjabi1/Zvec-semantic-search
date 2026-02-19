"""Embedding module for Zvec semantic retrieval."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


LOGGER = logging.getLogger(__name__)


class EmbeddingModel:
    """Wrapper around a SentenceTransformer model with batching helpers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.model = SentenceTransformer(model_name, device=self.device)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"Failed to load embedding model '{model_name}'") from exc

        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        LOGGER.info("[EMBED] Loaded model '%s' on %s", model_name, self.device)

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Embed a list of texts in batches with L2 normalization."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        all_embeddings: List[np.ndarray] = []
        total = len(texts)
        for start in tqdm(range(0, total, batch_size), desc="Embedding", unit="batch"):
            end = min(start + batch_size, total)
            batch = texts[start:end]
            batch_embeddings = self.model.encode(
                batch,
                batch_size=len(batch),
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=False,
            ).astype(np.float32)

            norms = np.linalg.norm(batch_embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            batch_embeddings = batch_embeddings / norms
            all_embeddings.append(batch_embeddings)

        return np.vstack(all_embeddings)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from ingest import chunk_documents, load_documents

    dataset_path = Path("scripts/data") / "sample_docs.txt"
    documents = load_documents(str(dataset_path))
    chunks = chunk_documents(documents)
    sample = chunks[:100]

    model = EmbeddingModel()
    embeddings = model.embed_texts(sample)

    print(f"[EMBED] Texts embedded: {len(sample)}")
    print(f"[EMBED] Embedding shape: {embeddings.shape}")
    print(f"[EMBED] Embedding dtype: {embeddings.dtype}")
