"""Search interface built on top of embeddings and Zvec store."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from embed import EmbeddingService
from zvec_store import ZvecStore


def semantic_search(
    query: str,
    documents: List[str],
    store: ZvecStore,
    embedder: EmbeddingService,
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """Embed the query, search Zvec, and pair with original documents."""
    query_vec = embedder.embed([query])[0]
    results = store.query(query_vec, top_k=top_k)
    output: List[Tuple[str, float]] = []
    for hit in results:
        doc_idx = hit["metadata"].get("doc_idx", -1)
        score = hit.get("score", 0.0)
        doc_text = documents[doc_idx] if 0 <= doc_idx < len(documents) else ""
        output.append((doc_text, score))
    return output
