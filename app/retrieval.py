"""Embeddings, Qdrant indexing/search, optional cross-encoder reranking, and Langfuse spans."""

from __future__ import annotations

import json
import os
import sys
import types
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_jobs.json"
QDRANT_LOCAL_PATH = Path(__file__).resolve().parent.parent / "qdrant_data"
DEFAULT_COLLECTION = "jobs"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _ensure_grpc_importable() -> None:
    """Provide a minimal grpc stub only if native cygrpc DLL is blocked by OS policy."""
    if "grpc" in sys.modules:
        return
    try:
        import grpc  # noqa: F401
    except ImportError:
        class _DummyType(type):
            def __getattr__(cls, name: str) -> Any:
                return _DummyType(name, (), {})

        class _GrpcStub(types.ModuleType):
            def __getattr__(self, name: str) -> Any:
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                if name == "RpcError":
                    return Exception
                return _DummyType(name, (), {})

        sys.modules["grpc"] = _GrpcStub("grpc")


_ensure_grpc_importable()

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: E402


@lru_cache(maxsize=1)
def get_embedder() -> Any:
    """Load and cache the sentence-transformers embedding model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def get_cross_encoder() -> Any:
    """Load and cache the optional cross-encoder reranker."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(CROSS_ENCODER_MODEL_NAME)


def get_qdrant_client(path: str | Path | None = None) -> QdrantClient:
    """Return a QdrantClient using QDRANT_URL if set, else local disk mode."""
    qdrant_url = os.getenv("QDRANT_URL", "").strip()
    if qdrant_url:
        return QdrantClient(url=qdrant_url)
    target = Path(path) if path is not None else QDRANT_LOCAL_PATH
    if str(target) == ":memory:":
        return QdrantClient(":memory:")
    target.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(target))


def load_sample_jobs(path: Path = DATA_PATH) -> list[dict[str, Any]]:
    """Load synthetic job postings from JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def _job_to_text(job: dict[str, Any]) -> str:
    """Format a job posting into a single searchable text string."""
    skills = ", ".join(job.get("skills") or [])
    parts = [
        f"{job.get('title', '')} at {job.get('company', '')} ({job.get('location', '')})",
        f"Skills: {skills}" if skills else "",
        job.get("description", ""),
    ]
    return ". ".join(p for p in parts if p)


def _point_uuid(job_id: str) -> str:
    """Generate a deterministic UUID string from a job's string id."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, job_id))


def log_retrieval_span(
    query: str,
    top_k_ids: list[str],
    scores: list[float],
    trace_id: str | None = None,
    reranked: bool = False,
) -> None:
    """Log a Qdrant retrieval span to Langfuse if keys are configured."""
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return
    try:
        from app.observability import get_langfuse_client

        lf = get_langfuse_client()
        if trace_id:
            lf.span(
                trace_id=trace_id,
                name="qdrant_retrieval",
                input={"query": query, "reranked": reranked},
                output={"top_k_ids": top_k_ids, "scores": scores},
            )
        else:
            trace = lf.trace(name="qdrant_retrieval", input={"query": query})
            trace.span(
                name="qdrant_search",
                input={"query": query, "reranked": reranked},
                output={"top_k_ids": top_k_ids, "scores": scores},
            )
        lf.flush()
    except Exception:
        # Never fail retrieval because of telemetry
        pass


def index_jobs(
    jobs: list[dict[str, Any]] | None = None,
    client: QdrantClient | None = None,
    collection_name: str = DEFAULT_COLLECTION,
    embedder: Any | None = None,
) -> int:
    """Embed and index job postings into Qdrant, returning the stored vector count."""
    items = jobs if jobs is not None else load_sample_jobs()
    qclient = client if client is not None else get_qdrant_client()
    model = embedder if embedder is not None else get_embedder()

    texts = [_job_to_text(job) for job in items]
    vectors = model.encode(texts, normalize_embeddings=True)
    dim = len(vectors[0])

    if qclient.collection_exists(collection_name):
        qclient.delete_collection(collection_name)

    qclient.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=_point_uuid(str(job["id"])),
            vector=vec.tolist() if hasattr(vec, "tolist") else list(vec),
            payload={**job, "source": job.get("source", "index")},
        )
        for job, vec in zip(items, vectors)
    ]
    qclient.upsert(collection_name=collection_name, points=points)
    return int(qclient.count(collection_name=collection_name).count)


def similar_jobs(
    query: str,
    top_k: int = 5,
    client: QdrantClient | None = None,
    collection_name: str = DEFAULT_COLLECTION,
    embedder: Any | None = None,
    trace_id: str | None = None,
    rerank: bool = False,
) -> list[dict[str, Any]]:
    """Search Qdrant for the most similar jobs to query, with optional cross-encoder rerank."""
    qclient = client if client is not None else get_qdrant_client()
    model = embedder if embedder is not None else get_embedder()

    query_vec = model.encode([query], normalize_embeddings=True)[0]
    q_list = query_vec.tolist() if hasattr(query_vec, "tolist") else list(query_vec)

    fetch_limit = max(top_k, 20) if rerank else top_k
    response = qclient.query_points(
        collection_name=collection_name,
        query=q_list,
        limit=fetch_limit,
    )

    results: list[dict[str, Any]] = []
    for pt in response.points:
        payload = dict(pt.payload or {})
        payload["score"] = float(pt.score)
        payload["source"] = "index"
        results.append(payload)

    if rerank and results:
        ce = get_cross_encoder()
        pairs = [(query, _job_to_text(job)) for job in results]
        ce_scores = ce.predict(pairs)
        for job, ce_score in zip(results, ce_scores):
            job["rerank_score"] = float(ce_score)
        results.sort(key=lambda j: j["rerank_score"], reverse=True)

    results = results[:top_k]
    log_retrieval_span(
        query=query,
        top_k_ids=[str(j.get("id", "")) for j in results],
        scores=[float(j.get("score", 0.0)) for j in results],
        trace_id=trace_id,
        reranked=rerank,
    )
    return results
