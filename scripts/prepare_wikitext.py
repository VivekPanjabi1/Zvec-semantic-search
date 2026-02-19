"""Prepare a cleaned WikiText subset for Zvec semantic retrieval."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

from datasets import load_dataset
from tqdm import tqdm

DATASET_NAME = "wikitext"
DATASET_CONFIG = "wikitext-103-v1"
DATASET_SPLIT = "train"
OUTPUT_PATH = Path("data") / "sample_docs.txt"
DOCUMENT_LIMIT = 2000
MIN_CHARS = 50
SPACE_PATTERN = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace and strip edges."""
    return SPACE_PATTERN.sub(" ", text).strip()


def looks_like_section_title(text: str) -> bool:
    """Return True when text resembles a Wiki section header."""
    return text.lstrip().startswith("=")


def clean_line(line: str) -> str | None:
    """Normalize and validate a single line from the dataset."""
    stripped = line.strip()
    if not stripped:
        return None
    if looks_like_section_title(stripped):
        return None

    normalized = normalize_whitespace(stripped)
    if len(normalized) < MIN_CHARS:
        return None
    return normalized


def prepare_documents(limit: int = DOCUMENT_LIMIT) -> list[str]:
    """Load, clean, and return up to `limit` WikiText documents."""
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split=DATASET_SPLIT)

    documents: list[str] = []
    for row in tqdm(dataset, desc="Processing WikiText", unit="line"):
        text = row.get("text", "")
        cleaned = clean_line(text)
        if cleaned:
            documents.append(cleaned)
            if len(documents) >= limit:
                break

    if not documents:
        raise RuntimeError("No documents produced from dataset. Check cleaning rules.")

    return documents


def write_documents(docs: Iterable[str], output_path: Path) -> None:
    """Persist cleaned documents to disk as newline-delimited text."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(docs)
    output_path.write_text(content, encoding="utf-8")


def main(limit: int = DOCUMENT_LIMIT) -> None:
    """Entry point for preparing the WikiText dataset."""
    documents = prepare_documents(limit=limit)
    write_documents(documents, OUTPUT_PATH)

    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"[PREP] Raw rows processed: {len(documents)} (limit reached: {len(documents) == limit})")
    print(f"[PREP] Documents written: {len(documents)}")
    print(f"[PREP] Output size (MB): {size_mb:.2f}")


if __name__ == "__main__":
    main()
