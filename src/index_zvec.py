"""Zvec indexing utilities for local semantic search."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

try:
    import zvec
except ImportError as exc:  # pragma: no cover
    raise ImportError("Zvec package is required. Install via `pip install zvec`.") from exc


LOGGER = logging.getLogger(__name__)
EMBED_DIMENSION = 384
COLLECTION_NAME = "zvec_semantic_search"
VECTOR_FIELD = "embedding"
TEXT_FIELD = "content"
ID_FIELD = "doc_id"


def _ensure_directory(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


class ZvecIndex:
    """Local Zvec collection used for vector indexing and search."""

    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        _ensure_directory(self.db_path)
        self._init_zvec()
        self.collection = self._open_or_create_collection()
        LOGGER.info("[ZVEC] Collection ready at %s", self.db_path)

    def _init_zvec(self) -> None:
        try:
            zvec.init()
        except RuntimeError:
            # Already initialized; safe to continue
            pass

    def _collection_schema(self) -> zvec.CollectionSchema:
        scalar_fields = [
            zvec.FieldSchema(ID_FIELD, zvec.DataType.STRING, nullable=False),
            zvec.FieldSchema(TEXT_FIELD, zvec.DataType.STRING, nullable=False),
        ]
        vector_fields = [
            zvec.VectorSchema(
                VECTOR_FIELD,
                zvec.DataType.VECTOR_FP32,
                dimension=EMBED_DIMENSION,
            )
        ]
        return zvec.CollectionSchema(
            name=COLLECTION_NAME,
            fields=scalar_fields,
            vectors=vector_fields,
        )

    def _open_or_create_collection(self) -> zvec.Collection:
        schema = self._collection_schema()
        if self.db_path.exists():
            return zvec.open(str(self.db_path))
        try:
            return zvec.create_and_open(str(self.db_path), schema)
        except (RuntimeError, ValueError):
            return zvec.open(str(self.db_path))

    def build_index(
        self,
        texts: Sequence[str],
        embeddings: np.ndarray,
        batch_size: int = 256,
    ) -> None:
        """Insert embeddings and texts into the collection."""
        # Reset existing collection contents to avoid duplicate inserts
        try:
            self.collection.destroy()
        except Exception:
            pass
        self.collection = self._open_or_create_collection()

        if embeddings.ndim != 2:
            raise ValueError("Embeddings array must be 2-dimensional")
        if embeddings.shape[0] != len(texts):
            raise ValueError("Number of texts and embeddings must match")
        if embeddings.shape[1] != EMBED_DIMENSION:
            raise ValueError(
                f"Embeddings must have dimension {EMBED_DIMENSION}, got {embeddings.shape[1]}"
            )
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        total = len(texts)
        doc_id = 0
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_docs = self._build_docs(
                range(start, end), texts, embeddings[start:end]
            )
            self.collection.insert(batch_docs)
            doc_id = end

        self.collection.flush()
        LOGGER.info("[ZVEC] Indexed %d texts", total)

    def _build_docs(
        self,
        indices: Iterable[int],
        texts: Sequence[str],
        embedding_slice: np.ndarray,
    ) -> List[zvec.Doc]:
        docs: List[zvec.Doc] = []
        for offset, idx in enumerate(indices):
            vector = embedding_slice[offset].astype(np.float32).tolist()
            doc = zvec.Doc(
                id=f"chunk-{idx}",
                fields={TEXT_FIELD: texts[idx], ID_FIELD: f"chunk-{idx}"},
                vectors={VECTOR_FIELD: vector},
            )
            docs.append(doc)
        return docs

    def search(
        self, query_embedding: np.ndarray, top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """Search the collection and return (text, score) tuples."""
        if query_embedding.ndim == 2:
            if query_embedding.shape[0] != 1:
                raise ValueError("Query embedding batch must have exactly one vector")
            query_embedding = query_embedding[0]
        if query_embedding.ndim != 1:
            raise ValueError("Query embedding must be a 1D vector")

        vector_query = zvec.VectorQuery(
            field_name=VECTOR_FIELD,
            vector=query_embedding.astype(np.float32).tolist(),
        )

        results = self.collection.query(
            vectors=vector_query,
            topk=top_k,
            output_fields=[TEXT_FIELD],
        )

        formatted: List[Tuple[str, float]] = []
        for doc in results:
            text = doc.field(TEXT_FIELD) or ""
            score = doc.score if doc.score is not None else 0.0
            formatted.append((text, float(score)))
        return formatted


def _resolve_dataset_path() -> Path:
    candidates = [
        Path("scripts") / "data" / "refined_chunks.txt",
        Path("data") / "sample_docs.txt",
        Path("scripts") / "data" / "sample_docs.txt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find sample_docs.txt. Run prepare_wikitext.py first."
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from embed import EmbeddingModel
    from ingest import chunk_documents, load_documents

    dataset_path = _resolve_dataset_path()
    documents = load_documents(str(dataset_path))
    chunks = chunk_documents(documents)

    embedder = EmbeddingModel()
    embeddings = embedder.embed_texts(chunks)

    index = ZvecIndex(db_path="zvec_index")
    index.build_index(chunks, embeddings)

    query_embedding = embedder.embed_texts(["What is semantic search?"])
    results = index.search(query_embedding, top_k=3)

    print("[ZVEC] Top matches for 'What is semantic search?':")
    for rank, (text, score) in enumerate(results, start=1):
        snippet = text[:120].replace("\n", " ")
        suffix = "..." if len(text) > 120 else ""
        print(f"  {rank}. score={score:.4f} text={snippet}{suffix}")
