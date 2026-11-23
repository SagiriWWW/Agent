"""BM25 and optional dense retrieval with strict metadata filtering and RRF."""

from __future__ import annotations
import math
import os
import re
from collections import Counter
from pathlib import Path

from .ingestion import KnowledgeStore, canonical, digest
from .models import SearchInput

TERMS = {
    "发动机": "engine",
    "振动": "vibration",
    "液压": "hydraulic",
    "压力": "pressure",
    "电气": "electrical",
    "电力": "electrical",
    "电源": "electrical power",
    "发电机": "generator",
    "故障": "failure",
    "异常": "abnormal",
    "轴承": "bearing",
    "泵": "pump",
    "维修": "maintenance",
    "导线": "wiring",
    "线路": "wiring",
    "失效": "failure",
    "泄漏": "leak",
    "燃油": "fuel",
}
SYSTEM_ALIASES = {
    "液压系统": "hydraulic",
    "液压": "hydraulic",
    "hydraulic system": "hydraulic",
    "发动机": "engine",
    "发动机系统": "engine",
    "电气": "electrical",
    "电气系统": "electrical",
    "electrical system": "electrical",
}
STOP = {
    "the",
    "a",
    "an",
    "of",
    "and",
    "or",
    "to",
    "in",
    "on",
    "was",
    "were",
    "is",
    "for",
    "with",
    "it",
    "at",
    "by",
    "from",
    "as",
    "this",
    "that",
}


def tokens(text):
    latin = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]
    cjk = []
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        cjk.extend(run[i : i + 2] for i in range(len(run) - 1))
        if len(run) == 1:
            cjk.append(run)
    return latin + cjk


def expand(query):
    return query + " " + " ".join(v for k, v in TERMS.items() if k in query)


def normalize_filter(key, value):
    value = " ".join(value.strip().casefold().split())
    return SYSTEM_ALIASES.get(value, value) if key == "system" else value


def corpus_fingerprint(chunks):
    return digest(canonical(chunks))


def bm25(chunks, query):
    terms = set(tokens(expand(query)))
    if not terms or not chunks:
        return {}
    counts = [Counter(tokens(c["content"])) for c in chunks]
    lengths = [sum(c.values()) for c in counts]
    avg = sum(lengths) / len(lengths) or 1
    df = Counter(t for c in counts for t in c)
    scores = {}
    for c, freq, length in zip(chunks, counts, lengths):
        score = 0.0
        for t in terms:
            f = freq[t]
            if f:
                idf = math.log(1 + (len(chunks) - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * f * 2.5 / (f + 1.5 * (1 - 0.75 + 0.75 * length / avg))
        if score > 0:
            scores[c["chunk_id"]] = score
    return scores


def search(
    store,
    query,
    aircraft_type=None,
    system=None,
    component=None,
    source_type=None,
    top_k=5,
    *,
    engine_type=None,
    fault_type=None,
    source=None,
    mode="auto",
):
    args = SearchInput(
        query=query,
        aircraft_type=aircraft_type,
        system=system,
        component=component,
        source_type=source_type,
        top_k=top_k,
        engine_type=engine_type,
        fault_type=fault_type,
        source=source,
    )
    if mode not in ("auto", "bm25", "vector", "hybrid"):
        raise ValueError("invalid retrieval mode")
    all_chunks = store.chunks()
    index_path = store.root / "indexes/current.json"
    selected_mode = (
        ("hybrid" if index_path.exists() else "bm25") if mode == "auto" else mode
    )
    if selected_mode in ("vector", "hybrid") and not index_path.exists():
        raise RuntimeError(
            "vector index is missing; build it or select bm25 explicitly"
        )
    filters = {
        k: normalize_filter(k, v)
        for k, v in args.model_dump().items()
        if k not in ("query", "top_k") and v is not None
    }
    reference = re.search(r"(?i)\b(case_id|source_id|ACN)\s*[:=#]\s*(\S+)", args.query)
    chunks = [
        c
        for c in all_chunks
        if all(normalize_filter(k, str(c.get(k, ""))) == v for k, v in filters.items())
    ]
    if reference:
        field = (
            "source_id"
            if reference.group(1).lower() == "acn"
            else reference.group(1).lower()
        )
        chunks = [
            c
            for c in chunks
            if str(c.get(field, "")).casefold() == reference.group(2).casefold()
        ]
    sparse = bm25(chunks, args.query) if selected_mode != "vector" else {}
    dense = {}
    index_info = None
    if selected_mode in ("hybrid", "vector") and not reference:
        from .embeddings import vector_search

        dense, index_info = vector_search(
            store, all_chunks, args.query, filters, limit=max(50, top_k * 10)
        )
        allowed = {c["chunk_id"] for c in chunks}
        dense = {k: v for k, v in dense.items() if k in allowed}

    def ranked(scores):
        return sorted(scores, key=lambda k: (-scores[k], k))

    score = {}
    if selected_mode == "hybrid":
        for channel in (sparse, dense):
            for rank, key in enumerate(ranked(channel)[: max(50, top_k * 10)], 1):
                score[key] = score.get(key, 0) + 1 / (60 + rank)
    else:
        score = dense if selected_mode == "vector" else sparse
    if reference:
        score = {c["chunk_id"]: 1.0 for c in chunks}
    byid = {c["chunk_id"]: c for c in chunks}
    results = []
    seen = set()
    verified = {}
    for key in ranked(score):
        c = byid[key]
        # Avoid repeating overlapping chunks and the same source record within a document.
        identity = (c["document_id"], c["source_id"])
        if identity in seen:
            continue
        seen.add(identity)
        doc = verified.get(c["document_id"])
        if not doc:
            doc = store.verify_document(c["document_id"])
            verified[c["document_id"]] = doc
        locator = (
            f"PDF page {c['page_number']}"
            if c["page_number"]
            else f"record {c['source_id']}"
        )
        results.append(
            {
                **c,
                "score": score[key],
                "score_type": "exact_reference"
                if reference
                else "rrf"
                if selected_mode == "hybrid"
                else "cosine"
                if selected_mode == "vector"
                else "bm25",
                "bm25_score": sparse.get(key),
                "vector_score": dense.get(key),
                "document_type": c["source_type"],
                "raw_path": str(store.root / doc["raw_path"]),
                "raw_sha256": doc["sha256"],
                "citation": f"{c['document_name']} | {locator} | {c['source_url']}",
                "similarity_is_diagnosis": False,
            }
        )
        if len(results) >= top_k:
            break
    return {
        "schema_version": 1,
        "summary": f"检索到 {len(results)} 条来源片段；相似内容不证明当前试验故障原因。",
        "status": "matched" if results else "no_match",
        "match_scope": "exact_reference" if reference else "related_material",
        "query": args.query,
        "expanded_query": expand(args.query),
        "mode": "exact_reference" if reference else selected_mode,
        "capabilities": {
            "bm25": True,
            "vector_index": index_path.exists(),
            "reranker": False,
        },
        "filters": filters,
        "corpus_fingerprint": corpus_fingerprint(all_chunks),
        "vector_index": index_info,
        "results": results,
        "limitations": [
            "报告者陈述不等于调查结论；资料不能替代当前试验验证。",
            "no_match仅表示当前知识库未找到，不证明该故障不存在。",
            "适航资料是下载时的历史版本，未自动认证当前生效/替代状态。",
        ],
    }


def search_fault_knowledge(
    query,
    aircraft_type=None,
    system=None,
    component=None,
    source_type=None,
    top_k=5,
    *,
    engine_type=None,
    fault_type=None,
    source=None,
):
    from aircraft_agent.common.config import PROJECT_ROOT

    root = Path(os.environ.get("AIRCRAFT_KB_ROOT", str(PROJECT_ROOT / "data")))
    return search(
        KnowledgeStore(root),
        query,
        aircraft_type,
        system,
        component,
        source_type,
        top_k,
        engine_type=engine_type,
        fault_type=fault_type,
        source=source,
        mode=os.environ.get("AIRCRAFT_KB_MODE", "auto"),
    )
