"""Synthetic fixtures test contracts, not real-world retrieval quality."""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest


def kb(tmp_path):
    from aircraft_agent.knowledge.ingestion import KnowledgeStore

    return KnowledgeStore(tmp_path / "kb")


def add(store, tmp_path, rows, source="faa_sdr", kind="fault_cases"):
    path = tmp_path / f"{source}.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return store.import_file(
        path,
        source=source,
        source_url=f"https://example.org/{source}.json",
        source_type=kind,
    )


def seeded(tmp_path):
    store = kb(tmp_path)
    add(
        store,
        tmp_path,
        [
            dict(
                source_id="S1",
                aircraft_type="A320",
                engine_type="CFM56",
                system="engine",
                component="bearing",
                fault_type="vibration",
                failure_description="Engine abnormal vibration detected during climb.",
            ),
            dict(
                source_id="S2",
                aircraft_type="B737",
                system="electrical",
                failure_description="Electrical generator failure and smoke.",
            ),
        ],
    )
    add(
        store,
        tmp_path,
        [
            dict(
                source_id="M1",
                aircraft_type="A320",
                system="hydraulic",
                failure_description="Hydraulic system low pressure; maintenance replaced the pump.",
                corrective_actions=["Replaced the pump."],
            )
        ],
        "nasa_asrs",
        "maintenance_reports",
    )
    add(
        store,
        tmp_path,
        [
            dict(
                source_id="N1",
                aircraft_type="DC-10",
                system="hydraulic",
                failure_description="Hydraulic pressure loss following engine failure.",
                investigation_findings=["Hydraulic lines were severed."],
            )
        ],
        "ntsb",
        "accident_reports",
    )
    add(
        store,
        tmp_path,
        [
            dict(
                source_id="AD1",
                aircraft_type="B737",
                system="electrical",
                failure_description="Inspect electrical wiring for damage.",
            )
        ],
        "faa_ad",
        "regulatory_documents",
    )
    return store


def test_raw_preserved_idempotent_and_traceable(tmp_path):
    store = kb(tmp_path)
    rows = [
        dict(source_id="R1", failure_description="Engine vibration", reported_causes=[])
    ]
    a = add(store, tmp_path, rows)
    b = add(store, tmp_path, rows)
    assert a["document_id"] == b["document_id"]
    docs = store.documents()
    assert len(docs) == 1
    path = store.root / docs[0]["raw_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == docs[0]["sha256"]
    cases = store.cases()
    assert len(cases) == 1 and cases[0]["reported_causes"] == []
    assert cases[0]["original_text"] and cases[0]["source_id"] == "R1"
    # Tampering must be detected before retrieval, never silently repaired.
    path.write_text("tampered")
    with pytest.raises(ValueError, match="hash"):
        store.verify_document(a["document_id"])


@pytest.mark.parametrize(
    "query,expected",
    [("发动机异常振动", "S1"), ("液压系统压力异常", "M1"), ("电气系统异常", "S2")],
)
def test_requested_queries(tmp_path, query, expected):
    from aircraft_agent.knowledge.retrieval import search

    result = search(seeded(tmp_path), query, mode="bm25")
    assert expected in [x["source_id"] for x in result["results"]]
    assert all(
        x["source_url"] and x["document_name"] and x["content"]
        for x in result["results"]
    )


def test_filters_and_no_fabrication(tmp_path):
    from aircraft_agent.knowledge.retrieval import search

    store = seeded(tmp_path)
    assert (
        search(store, "ZXQ987 nonexistent flux capacitor", mode="bm25")["results"] == []
    )
    assert (
        search(store, "engine vibration", aircraft_type="A321", mode="bm25")["results"]
        == []
    )
    r = search(
        store,
        "hydraulic pressure",
        system="液压系统",
        source_type="maintenance_reports",
        mode="bm25",
    )
    assert [x["source_id"] for x in r["results"]] == ["M1"]
    r = search(
        store,
        "engine vibration",
        engine_type="cfm56",
        component="bearing",
        fault_type="vibration",
        source="faa_sdr",
        mode="bm25",
    )
    assert [x["source_id"] for x in r["results"]] == ["S1"]
    assert {
        x["source"] for x in search(store, "hydraulic pressure", mode="bm25")["results"]
    } == {"ntsb", "nasa_asrs"}
    with pytest.raises(ValueError):
        search(store, "engine", top_k=0, mode="bm25")
    with pytest.raises(ValueError):
        search(store, " ", mode="bm25")


def test_hybrid_requires_real_index(tmp_path):
    from aircraft_agent.knowledge.retrieval import search

    with pytest.raises(RuntimeError, match="index"):
        search(seeded(tmp_path), "engine", mode="hybrid")


def test_pdf_pages_and_docx_sections(tmp_path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    store = kb(tmp_path)
    pdf = tmp_path / "pages.pdf"
    writer = PdfWriter()
    for text in ["ENGINE VIBRATION", "HYDRAULIC PRESSURE"]:
        page = writer.add_blank_page(600, 800)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): writer._add_object(font)}
                )
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 700 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(pdf)
    store.import_file(
        pdf,
        source="ntsb",
        source_url="https://example.org/test.pdf",
        source_type="accident_reports",
    )
    assert {c["page_number"] for c in store.chunks()} == {1, 2}
    from docx import Document

    doc = Document()
    doc.add_heading("Electrical inspection", 1)
    doc.add_paragraph("Inspect wire insulation.")
    path = tmp_path / "test.docx"
    doc.save(path)
    store.import_file(
        path,
        source="faa_ad",
        source_url="https://example.org/test.docx",
        source_type="regulatory_documents",
    )
    assert any(
        c["section"] == "Electrical inspection" and c["page_number"] is None
        for c in store.chunks()
    )


def test_download_error_recorded_not_ingested(tmp_path, monkeypatch):
    import httpx
    from aircraft_agent.knowledge.sources import download

    def fail(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "stream", fail)
    store = kb(tmp_path)
    result = download(store, "faa_sdr", "https://example.org/file.csv", "fault_cases")
    assert result["status"] == "failed" and result["reason"]
    assert store.documents() == []


def test_zip_numeric_index_and_zip_slip(tmp_path):
    from aircraft_agent.knowledge.datasets import import_cmapss

    store = kb(tmp_path)
    path = tmp_path / "sim.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "readme.txt",
            "Simulated degradation. 26 columns: unit, cycle, three settings, 21 sensors.",
        )
        z.writestr(
            "train_FD001.txt",
            "1 1 " + " ".join(["0"] * 24) + "\n1 2 " + " ".join(["1"] * 24) + "\n",
        )
    d = store.import_file(
        path,
        source="nasa_cmapss",
        source_url="https://example.org/sim.zip",
        source_type="time_series",
    )
    m = import_cmapss(store, d["document_id"])
    assert m["files"][1]["rows"] == 2 or m["files"][0]["rows"] == 2
    assert not any("0 0 0 0" in c["content"] for c in store.chunks())
    path = tmp_path / "evil.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("../escape", "bad")
    d = store.import_file(
        path,
        source="nasa_cmapss",
        source_url="https://example.org/evil.zip",
        source_type="time_series",
    )
    with pytest.raises(ValueError, match="path"):
        import_cmapss(store, d["document_id"])
    assert not (store.root / "escape").exists()


def test_executor_and_conversation_integration(tmp_path, monkeypatch):
    from aircraft_agent.tools.executor import ToolExecutor
    from aircraft_agent.agent.runtime import RunStore
    from aircraft_agent.agent import conversation

    store = seeded(tmp_path)
    monkeypatch.setenv("AIRCRAFT_KB_ROOT", str(store.root))
    monkeypatch.setenv("AIRCRAFT_KB_MODE", "bm25")
    ctx = RunStore(tmp_path / "runs").create_run("lookup")
    result = ToolExecutor(ctx).execute(
        "search_fault_knowledge", {"query": "engine vibration"}
    )
    assert result["results"][0]["source_id"] == "S1"
    assert ctx.tool_results[-1]["tool"] == "search_fault_knowledge"
    result = conversation.execute_tool(
        "search_fault_knowledge", {"query": "hydraulic"}, ctx
    )
    assert result["results"]
    with pytest.raises(Exception):
        conversation.execute_tool(
            "search_fault_knowledge", {"query": "engine", "top_k": 1000}, ctx
        )


def test_faa_real_column_contract(tmp_path):
    store = kb(tmp_path)
    path = tmp_path / "sdr.csv"
    path.write_text(
        "OperatorControlNumber,AircraftModel,EngineModel,JASCCode,PartName,PartCondition,Discrepancy\nFAA123,A320,CFM56,2910,PUMP,LEAK,Hydraulic pressure loss\n"
    )
    store.import_file(
        path,
        source="faa_sdr",
        source_url="https://example.org/sdr.csv",
        source_type="fault_cases",
    )
    case = store.cases()[0]
    assert case["source_id"] == "FAA123"
    assert case["system"] == "hydraulic"
    assert case["failure_description"] == "Hydraulic pressure loss"
    assert case["reported_causes"] == []
    assert case["aircraft_type"] == "A320"


def test_asrs_continuation_and_multiple_records(tmp_path):
    from aircraft_agent.knowledge.ingestion import asrs_units

    pages = [
        {
            "text": "ACN: 123\nMake Model Name: A320\nNarrative: hydraulic leak",
            "page": 5,
            "record": 5,
            "section": "",
            "row": {},
        },
        {
            "text": "Continuation of narrative.\nACN: 456\nMake Model Name: B737\nNarrative: smoke",
            "page": 6,
            "record": 6,
            "section": "",
            "row": {},
        },
    ]
    units = list(asrs_units(pages))
    assert len(units) == 3
    assert (
        units[1]["row"]["source_id"] == "123"
        and units[1]["row"]["aircraft_type"] == "A320"
    )
    assert units[2]["row"]["source_id"] == "456" and units[2]["page"] == 6


def test_hybrid_qdrant_filters_and_stale_index(tmp_path, monkeypatch):
    """Real Qdrant integration; tiny deterministic embeddings are ONLY a test double."""
    pytest.importorskip("qdrant_client")
    import numpy as np
    from aircraft_agent.knowledge import embeddings
    from aircraft_agent.knowledge.retrieval import search

    class FixtureEncoder:
        def passage_embed(self, texts, **kwargs):
            for text in texts:
                low = text.lower()
                yield np.array(
                    [
                        float("hydraulic" in low),
                        float("engine" in low),
                        float("electrical" in low),
                        0.01,
                    ],
                    dtype=np.float32,
                )

        def query_embed(self, text):
            return self.passage_embed([text])

    monkeypatch.setattr(embeddings, "encoder", lambda *a, **kw: FixtureEncoder())
    store = seeded(tmp_path)
    manifest = embeddings.build_index(store, model="test-only-fixture")
    result = search(
        store, "hydraulic pressure", mode="hybrid", source_type="maintenance_reports"
    )
    assert [r["source_id"] for r in result["results"]] == ["M1"]
    assert (
        result["results"][0]["vector_score"] > 0.8
        and result["results"][0]["bm25_score"] > 0
    )
    assert result["results"][0]["score_type"] == "rrf"
    assert manifest["count"] == len(store.chunks())
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel = list(
            pool.map(lambda _: search(store, "hydraulic", mode="hybrid"), range(8))
        )
    assert all(r["results"] for r in parallel)
    monkeypatch.setenv("AIRCRAFT_KB_EMBEDDING_MODEL", "other-model")
    with pytest.raises(RuntimeError, match="mismatch"):
        search(store, "engine", mode="vector")
    monkeypatch.delenv("AIRCRAFT_KB_EMBEDDING_MODEL")
    add(
        store,
        tmp_path,
        [dict(source_id="NEW", failure_description="New engine fault")],
        source="new_source",
    )
    with pytest.raises(RuntimeError, match="stale"):
        search(store, "engine", mode="hybrid")


def test_unknown_fields_dates_and_sources_not_guessed(tmp_path):
    store = kb(tmp_path)
    add(
        store,
        tmp_path,
        [
            dict(
                source_id="R",
                failure_description="Maybe engine bearing wear caused vibration. DifficultyDate=2025-01-01",
            )
        ],
    )
    case = store.cases()[0]
    assert (
        case["reported_causes"] == []
        and case["publish_date"] == ""
        and case["engine_type"] == ""
    )


def test_unknown_numeric_filename_stays_out_of_retrieval(tmp_path):
    from aircraft_agent.knowledge.datasets import import_cmapss

    store = kb(tmp_path)
    path = tmp_path / "unknown.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("trajectory_001.txt", "1 2 3 4 5\n6 7 8 9 0\n")
    doc = store.import_file(
        path,
        source="nasa_cmapss",
        source_url="https://example.org/unknown.zip",
        source_type="time_series",
    )
    manifest = import_cmapss(store, doc["document_id"])
    assert manifest["files"][0]["kind"] != "documentation"
    assert store.chunks() == []


def test_slow_stream_checks_deadline_on_received_chunks(tmp_path, monkeypatch):
    from aircraft_agent.knowledge import sources
    import httpx

    ticks = iter([0, 2])
    monkeypatch.setattr(sources.time, "monotonic", lambda: next(ticks))

    class Response:
        status_code = 200
        url = "https://example.org/slow.csv"
        headers = {}

        def raise_for_status(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def iter_raw(self):
            yield b"a"

        def iter_bytes(self, chunk_size):
            raise AssertionError("buffered deadline is unsafe")

    monkeypatch.setattr(httpx, "stream", lambda *a, **kw: Response())
    result = sources.download(
        kb(tmp_path),
        "faa_sdr",
        "https://example.org/slow.csv",
        "fault_cases",
        max_seconds=1,
    )
    assert "time limit" in result["reason"]


def test_explicit_case_reference_never_returns_nearby_cases(tmp_path):
    from aircraft_agent.knowledge.retrieval import search

    store = seeded(tmp_path)
    result = search(store, "source_id:DOES-NOT-EXIST engine vibration", mode="bm25")
    assert result["results"] == [] and result["status"] == "no_match"
    result = search(store, "source_id:S1", mode="bm25")
    assert [r["source_id"] for r in result["results"]] == ["S1"]
    assert result["match_scope"] == "exact_reference"
    case = store.cases()[0]
    result = search(store, "case_id:" + case["case_id"], mode="bm25")
    assert {r["case_id"] for r in result["results"]} == {case["case_id"]}


def test_chinese_originals_are_keyword_searchable(tmp_path):
    from aircraft_agent.knowledge.retrieval import search

    store = kb(tmp_path)
    add(
        store,
        tmp_path,
        [dict(source_id="CN", failure_description="发动机出现异常振动，检查轴承。")],
    )
    assert search(store, "异常振动", mode="bm25")["results"][0]["source_id"] == "CN"


def test_duplicate_anonymous_rows_share_record_with_all_locations(tmp_path):
    store = kb(tmp_path)
    add(
        store,
        tmp_path,
        [
            {"failure_description": "Engine vibration"},
            {"failure_description": "Engine vibration"},
        ],
    )
    assert len(store.cases()) == 1
    assert store.chunks()[0]["duplicate_record_numbers"] == [1, 2]


def test_exact_reference_preserves_punctuation(tmp_path):
    from aircraft_agent.knowledge.retrieval import search

    store = kb(tmp_path)
    add(
        store,
        tmp_path,
        [
            {"source_id": "ABC", "failure_description": "Engine vibration"},
            {"source_id": "ABC/1", "failure_description": "Hydraulic leak"},
            {"failure_description": "Electrical smoke"},
        ],
    )
    assert [
        r["source_id"] for r in search(store, "source_id:ABC/1", mode="bm25")["results"]
    ] == ["ABC/1"]
    assert [
        r["source_id"]
        for r in search(store, "source_id:record:3", mode="bm25")["results"]
    ] == ["record:3"]
    assert search(store, "source_id:ABC/NO-SUCH-RECORD", mode="bm25")["results"] == []
