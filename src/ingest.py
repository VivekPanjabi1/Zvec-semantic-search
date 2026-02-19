"""Document ingestion utilities for Zvec semantic retrieval."""
from __future__ import annotations

from pathlib import Path
from typing import List

import logging


LOGGER = logging.getLogger(__name__)


def load_documents(path: str) -> list[str]:
    """Load newline-delimited documents from a UTF-8 encoded file.

    Args:
        path: Path to the dataset file.

    Returns:
        A list of non-empty, stripped document strings.

    Raises:
        FileNotFoundError: If the file does not exist.
        RuntimeError: If the file cannot be read.
    """

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover
        raise RuntimeError(f"Unable to read dataset: {file_path}") from exc

    documents: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if stripped:
            documents.append(stripped)

    LOGGER.info("[INGEST] Loaded %d documents from %s", len(documents), file_path)
    return documents


def chunk_documents(docs: list[str], chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """Split documents into overlapping character chunks.

    Args:
        docs: The source documents.
        chunk_size: Maximum characters per chunk.
        overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        A list of chunk strings in source order.

    Raises:
        ValueError: If chunk_size or overlap are invalid.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in range [0, chunk_size)")

    step = chunk_size - overlap
    chunks: list[str] = []

    for doc in docs:
        if not doc:
            continue

        start = 0
        doc_length = len(doc)
        while start < doc_length:
            end = min(start + chunk_size, doc_length)
            chunk = doc[start:end]

            if len(chunk) < 50 and start != 0:
                break

            chunks.append(chunk)

            if end >= doc_length:
                break

            start += step

    LOGGER.info(
        "[INGEST] Created %d chunks (chunk_size=%d overlap=%d)", len(chunks), chunk_size, overlap
    )
    return chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    dataset_path = Path("data") / "sample_docs.txt"

    try:
        documents = load_documents(str(dataset_path))
    except Exception as exc:  # pragma: no cover - CLI feedback only
        print(f"[INGEST] Failed to load dataset: {exc}")
        raise SystemExit(1) from exc

    chunks = chunk_documents(documents)

    print(f"[INGEST] Documents loaded: {len(documents)}")
    print(f"[INGEST] Chunks generated: {len(chunks)}")

    preview = chunks[:2]
    for idx, chunk in enumerate(preview, start=1):
        snippet = chunk[:120]
        suffix = "..." if len(chunk) > 120 else ""
        print(f"[INGEST] Chunk {idx}: {snippet}{suffix}")
