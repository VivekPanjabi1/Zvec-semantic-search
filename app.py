"""Simple CLI entry point for semantic search demo."""
from __future__ import annotations

from pathlib import Path

from src.embed import EmbeddingService
from src.ingest import chunk_documents, load_documents
from src.search import semantic_search
from src.zvec_store import ZvecStore

DATA_PATH = Path("data/sample_docs.txt")
DB_PATH = Path("zvec_index")


def main() -> None:
    docs = load_documents(DATA_PATH)
    chunks = chunk_documents(docs)
    embedder = EmbeddingService()
    store = ZvecStore(DB_PATH)
    embeddings = embedder.embed(chunks)
    store.build(embeddings, [{"doc_idx": idx} for idx in range(len(chunks))])

    while True:
        try:
            query = input("Query (blank to exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        results = semantic_search(query, chunks, store, embedder)
        print("\nTop matches:\n")
        for rank, (text, score) in enumerate(results, 1):
            print(f"{rank}. score={score:.4f} text={text[:100]}...")
        print("\n---\n")


if __name__ == "__main__":
    main()
