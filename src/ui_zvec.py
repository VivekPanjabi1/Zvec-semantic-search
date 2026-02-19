"""Streamlit UI for the Zvec semantic search demo."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import streamlit as st

from embed import EmbeddingModel
from index_zvec import ZvecIndex, _resolve_dataset_path

LOGGER = logging.getLogger(__name__)
QUERY_PLACEHOLDER = "Enter your query here"
RESULT_LIMIT = 5


@st.cache_resource(show_spinner=False)
def load_index() -> ZvecIndex:
    LOGGER.info("[UI] Loading Zvec index")
    dataset_path = _resolve_dataset_path()
    LOGGER.info("[UI] Dataset path resolved: %s", dataset_path)
    index = ZvecIndex(db_path="zvec_index")
    return index


@st.cache_resource(show_spinner=False)
def load_embedder() -> EmbeddingModel:
    LOGGER.info("[UI] Loading embedding model")
    return EmbeddingModel()


def embed_query(embedder: EmbeddingModel, query: str) -> np.ndarray:
    start = time.perf_counter()
    embedding = embedder.embed_texts([query])
    duration = time.perf_counter() - start
    return embedding, duration


def run_search(index: ZvecIndex, query_embedding: np.ndarray, top_k: int) -> Tuple[List[Tuple[str, float]], float]:
    start = time.perf_counter()
    results = index.search(query_embedding, top_k=top_k)
    duration = time.perf_counter() - start
    return results, duration


def render_sidebar(index: ZvecIndex) -> None:
    st.sidebar.header("Index Stats")
    try:
        stats = index.collection.stats
        st.sidebar.metric("Documents", f"{stats.total_docs}")
        st.sidebar.metric("Chunks", f"{stats.total_docs}")
    except Exception:
        st.sidebar.metric("Documents", "N/A")
        st.sidebar.metric("Chunks", "N/A")
    st.sidebar.metric("Embedding dim", "384")


def truncate_text(text: str, limit: int = 250) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def display_results(results: List[Tuple[str, float]]) -> None:
    st.subheader("Results")
    if not results:
        st.info("No matches found.")
        return

    for rank, (text, score) in enumerate(results, start=1):
        bar_color = "#e8f0fe"
        with st.container():
            st.markdown(
                f"<div style='background-color:{bar_color}; padding:0.6rem; border-radius:0.5rem;'>"
                f"<strong>#{rank}</strong> — Score: {score:.2f}<br>"
                f"<span style='color:#333;'>{truncate_text(text)}</span></div>",
                unsafe_allow_html=True,
            )


def display_metrics(chunk_count: int, embed_time: float, search_time: float) -> None:
    st.subheader("Performance Metrics")
    cols = st.columns(3)
    cols[0].metric("Indexed chunks", f"{chunk_count}")
    throughput = "N/A"
    if embed_time > 0:
        throughput = f"{RESULT_LIMIT / embed_time:.1f} texts/s"
    cols[1].metric("Embedding throughput", throughput)
    cols[2].metric("Query latency", f"{search_time * 1000:.1f} ms")


def main() -> None:
    st.set_page_config(page_title="Zvec Semantic Search Demo", layout="wide")
    st.title("Zvec Semantic Search Demo")

    index = load_index()
    embedder = load_embedder()
    render_sidebar(index)

    query = st.text_input("Query", value="", placeholder=QUERY_PLACEHOLDER)
    run_search_btn = st.button("Search")

    if run_search_btn and query.strip():
        embedding, embed_duration = embed_query(embedder, query)
        results, search_duration = run_search(index, embedding, RESULT_LIMIT)
        display_results(results)
        try:
            chunk_count = index.collection.stats.total_docs
        except Exception:
            chunk_count = 0
        display_metrics(chunk_count, embed_duration, search_duration)
    elif run_search_btn:
        st.warning("Please enter a query before searching.")


if __name__ == "__main__":
    main()
