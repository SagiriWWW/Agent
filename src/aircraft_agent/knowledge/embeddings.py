"""CPU local embedding inference and versioned Qdrant local collections.

Only explicit build downloads model weights. Queries require a local cache.
"""

from __future__ import annotations
import json
from aircraft_agent.common import file_locks as fcntl
import os
import uuid
from functools import lru_cache
from pathlib import Path

from .ingestion import canonical, digest, write_once
from .retrieval import corpus_fingerprint, normalize_filter

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=2)
def encoder(model, cache, local_only=True):
    from fastembed import TextEmbedding

    return TextEmbedding(
        model_name=model, cache_dir=cache, threads=2, local_files_only=local_only
    )


def build_index(store, model=DEFAULT_MODEL):
    from qdrant_client import QdrantClient, models
    import numpy as np

    chunks = store.chunks()
    if not chunks:
        raise ValueError("no text chunks to index")
    for doc in store.documents():
        store.verify_document(doc["document_id"])
    fingerprint = corpus_fingerprint(chunks)
    version = digest(canonical([fingerprint, model, 1]))[:24]
    directory = store.root / "indexes" / version
    manifest_file = directory / "manifest.json"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
    else:
        # Build in a unique staging directory; readers keep using the previous snapshot.
        stage = store.root / "indexes" / ("building-" + uuid.uuid4().hex)
        stage.mkdir(parents=True)
        cache = os.environ.get(
            "AIRCRAFT_KB_MODEL_CACHE",
            str(Path.home() / ".cache/aircraft-agent/embeddings"),
        )
        embedding = encoder(model, cache, False)
        client = QdrantClient(path=str(stage / "qdrant"))
        dimension = None
        try:
            for start in range(0, len(chunks), 32):
                group = chunks[start : start + 32]
                vectors = list(
                    embedding.passage_embed(
                        [c["content"] for c in group], batch_size=32
                    )
                )
                if len(vectors) != len(group):
                    raise ValueError("embedding count mismatch")
                if dimension is None:
                    dimension = len(vectors[0])
                    client.create_collection(
                        "fault_knowledge",
                        vectors_config=models.VectorParams(
                            size=dimension, distance=models.Distance.COSINE
                        ),
                    )
                points = []
                for c, v in zip(group, vectors):
                    if (
                        len(v) != dimension
                        or not np.isfinite(v).all()
                        or not np.linalg.norm(v)
                    ):
                        raise ValueError("invalid embedding")
                    payload = {
                        "chunk_id": c["chunk_id"],
                        **{
                            k: normalize_filter(k, str(c.get(k, "")))
                            for k in (
                                "source",
                                "source_type",
                                "system",
                                "component",
                                "aircraft_type",
                                "engine_type",
                                "fault_type",
                            )
                        },
                    }
                    points.append(
                        models.PointStruct(
                            id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])),
                            vector=v.tolist(),
                            payload=payload,
                        )
                    )
                client.upsert("fault_knowledge", points=points)
                if start % 320 == 0:
                    print(
                        f"Embedded {min(start + 32, len(chunks))}/{len(chunks)}",
                        flush=True,
                    )
            manifest = {
                "model": model,
                "dimension": dimension,
                "corpus_fingerprint": fingerprint,
                "count": len(chunks),
                "version": version,
                "query_prefix": "model query_embed",
                "document_prefix": "model passage_embed",
                "minimum_cosine": 0.35,
                "threshold_status": "conservative initial heuristic; not calibrated diagnostic confidence",
                "cache_dir": cache,
            }
        finally:
            client.close()
        write_once(stage / "manifest.json", canonical(manifest))
        stage.rename(directory)
    store.root.joinpath("indexes").mkdir(parents=True, exist_ok=True)
    temp = store.root / "indexes" / f"current-{uuid.uuid4().hex}.tmp"
    temp.write_bytes(canonical(manifest))
    os.replace(temp, store.root / "indexes/current.json")
    return manifest


def vector_search(store, chunks, query, filters, limit):
    from qdrant_client import QdrantClient, models

    manifest = json.loads((store.root / "indexes/current.json").read_text())
    if corpus_fingerprint(chunks) != manifest["corpus_fingerprint"]:
        raise RuntimeError("stale vector index: rebuild after corpus changes")
    requested = os.environ.get("AIRCRAFT_KB_EMBEDDING_MODEL", manifest["model"])
    if requested != manifest["model"]:
        raise RuntimeError("embedding model/index mismatch")
    embedding = encoder(manifest["model"], manifest["cache_dir"], True)
    vector = list(embedding.query_embed(query))[0]
    if len(vector) != manifest["dimension"]:
        raise RuntimeError("embedding dimension/index mismatch")
    directory = store.root / "indexes" / manifest["version"]
    # Serialize the full client lifecycle across threads AND application processes.
    with (directory / "query.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            client = QdrantClient(path=str(directory / "qdrant"))
            try:
                filt = (
                    models.Filter(
                        must=[
                            models.FieldCondition(
                                key=k, match=models.MatchValue(value=v)
                            )
                            for k, v in filters.items()
                        ]
                    )
                    if filters
                    else None
                )
                results = client.query_points(
                    "fault_knowledge",
                    query=vector.tolist(),
                    query_filter=filt,
                    limit=limit,
                    score_threshold=manifest["minimum_cosine"],
                ).points
                return {r.payload["chunk_id"]: r.score for r in results}, manifest
            finally:
                client.close()
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
