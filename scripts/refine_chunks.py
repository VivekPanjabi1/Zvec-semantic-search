"""Refine WikiText chunks for improved semantic search."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Tuple

INPUT_PATH = Path("scripts/data/sample_docs.txt")
OUTPUT_PATH = Path("scripts/data/refined_chunks.txt")
MIN_CHARS = 100
MERGE_THRESHOLD = 200

WHITESPACE_RE = re.compile(r"\s+")
PUNCTUATION_RE = re.compile(r"[\w\d]")

LOGGER = logging.getLogger(__name__)


def load_chunks(path: Path) -> list[str]:
    """Load raw chunks from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Chunk file not found: {path}")
    return path.read_text(encoding="utf-8").splitlines()


def normalize(text: str) -> str:
    """Normalize whitespace and trim."""
    return WHITESPACE_RE.sub(" ", text).strip()


def looks_like_header(text: str) -> bool:
    """Heuristic to detect section headers or noisy punctuation lines."""
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.startswith("=") or stripped.endswith("="):
        return True
    # Consider a line header-like if alphanumeric content is sparse
    alnum_matches = PUNCTUATION_RE.findall(stripped)
    alnum_ratio = len(alnum_matches) / max(len(stripped), 1)
    return alnum_ratio < 0.4


def filter_chunks(chunks: list[str]) -> list[str]:
    """Apply cleaning rules to raw chunks."""
    cleaned: list[str] = []
    for chunk in chunks:
        normalized = normalize(chunk)
        if len(normalized) < MIN_CHARS:
            continue
        if looks_like_header(normalized):
            continue
        cleaned.append(normalized)
    return cleaned


def merge_short_chunks(chunks: list[str]) -> Tuple[list[str], int]:
    """Merge consecutive short chunks to form fuller passages."""
    merged: list[str] = []
    buffer = ""
    merge_count = 0

    def flush_buffer() -> None:
        nonlocal buffer
        if buffer:
            merged.append(buffer)
            buffer = ""

    for chunk in chunks:
        if len(chunk) < MERGE_THRESHOLD:
            if buffer:
                buffer = f"{buffer} {chunk}".strip()
                merge_count += 1
            else:
                buffer = chunk
        else:
            flush_buffer()
            merged.append(chunk)

    flush_buffer()
    return merged, merge_count


def write_chunks(chunks: List[str], path: Path) -> None:
    """Persist refined chunks to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chunks), encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    original_chunks = load_chunks(INPUT_PATH)
    filtered_chunks = filter_chunks(original_chunks)
    refined_chunks, merge_count = merge_short_chunks(filtered_chunks)
    write_chunks(refined_chunks, OUTPUT_PATH)

    LOGGER.info("[REFINE] Original chunks: %d", len(original_chunks))
    LOGGER.info("[REFINE] After filtering: %d", len(filtered_chunks))
    LOGGER.info("[REFINE] Chunks merged: %d", merge_count)
    LOGGER.info("[REFINE] Output written to %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()
