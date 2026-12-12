"""Unit tests for Phase 2 Qdrant indexing, similarity search, and span helper."""

from unittest.mock import patch

import numpy as np

from app.retrieval import (
    get_qdrant_client,
    index_jobs,
    load_sample_jobs,
    similar_jobs,
)


class _FakeEmbedder:
    """Deterministic keyword-based 6-dim embedder for fast offline unit tests."""

    _KEYWORDS = ("python", "langgraph", "fastapi", "react", "kubernetes", "kotlin", "sql")

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        vecs = []
        for t in texts:
            tl = t.lower()
            v = np.array([1.0 if kw in tl else 0.0 for kw in self._KEYWORDS], dtype=float)
            if normalize_embeddings and np.linalg.norm(v) > 0:
                v = v / np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


def test_sample_jobs_count_in_range() -> None:
    jobs = load_sample_jobs()
    assert 40 <= len(jobs) <= 60


def test_index_and_similar_jobs_in_memory() -> None:
    jobs = load_sample_jobs()
    client = get_qdrant_client(":memory:")
    embedder = _FakeEmbedder()

    with patch("app.retrieval.log_retrieval_span") as mock_span:
        count = index_jobs(jobs=jobs, client=client, embedder=embedder)
        assert count == len(jobs)

        hits = similar_jobs(
            "Python LangGraph FastAPI engineer",
            top_k=3,
            client=client,
            embedder=embedder,
        )
        assert len(hits) == 3
        assert hits[0]["source"] == "index"
        assert any("LangGraph" in h["title"] or "Python" in h["title"] for h in hits)
        mock_span.assert_called_once()


def test_gibberish_query_scores_zero_with_fake_embedder() -> None:
    jobs = load_sample_jobs()[:10]
    client = get_qdrant_client(":memory:")
    embedder = _FakeEmbedder()

    with patch("app.retrieval.log_retrieval_span"):
        index_jobs(jobs=jobs, client=client, embedder=embedder)
        hits = similar_jobs("zxqvbnm qwertyuiop asdfgh", top_k=3, client=client, embedder=embedder)
        assert all(h["score"] == 0.0 for h in hits)
