"""Report generation, frozen snapshot, and read-only historical access checks."""
import html
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aircraft_agent.agent.runtime import RunStore
from aircraft_agent.common.utils import hash_json
from aircraft_agent.evidence.verification import read_evidence_snapshot
from aircraft_agent.interface import app as web
from aircraft_agent.telemetry.coverage import (
    CLAIMS_FILE, COVERAGE_FILE, SNAPSHOT_FILE, build_report_coverage, verify_report_claims,
)
from aircraft_agent.telemetry.reporting import build_markdown_report, write_report_files
from aircraft_agent.tools.executor import ToolExecutor


@pytest.fixture
def run(tmp_path):
    store = RunStore(tmp_path / "runs")
    context = store.create_run("报告时序及产物一致性")
    store.save_bytes(context, data=b"x,y\n1,2\n3,4\n", original_name="a.csv", kind="dataset")
    executor = ToolExecutor(context)
    executor.execute("profile_dataset")
    return store, context, executor


def load(context, name):
    return json.loads((context.artifacts_dir / name).read_text())


def files(root):
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def test_write_report_double_render_keeps_contract_and_stable_claim_ids(run, monkeypatch):
    _, context, executor = run
    import aircraft_agent.tools.executor as module
    original = module.write_report_files
    renders = []
    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        renders.append((load(context, CLAIMS_FILE), load(context, COVERAGE_FILE)))
        return result
    monkeypatch.setattr(module, "write_report_files", capture)
    before_nodes = len(context.evidence.nodes)
    result = executor.execute("write_report", {"schema_version": 1, "final_summary": "summary"})
    assert set(result) == {"schema_version", "report_markdown", "report_html", "summary"}
    assert len(renders) == 2
    first, second = renders
    assert first[1]["snapshot"]["node_count"] == before_nodes
    assert second[1]["snapshot"]["node_count"] == before_nodes + 1
    assert first[1]["snapshot"]["chain_hash"] != second[1]["snapshot"]["chain_hash"]
    assert first[0]["claims"] == second[0]["claims"]
    assert first[1]["verified_coverage"] == second[1]["verified_coverage"]
    assert all(c["tool"] != "write_report" for c in second[0]["source_calls"])
    report_node = context.evidence.nodes[-1]
    assert report_node.output_hash == hash_json(result)
    assert len(context.evidence.nodes) == before_nodes + 1


def test_render_snapshot_survives_later_final_chain_append_and_can_be_rechecked(run):
    _, context, executor = run
    executor.execute("write_report")
    before = files(context.artifacts_dir)
    saved_coverage = load(context, COVERAGE_FILE)
    context.evidence.add(type="agent_trace", tool_name="agent_orchestrator", arguments={}, output={}, summary="later")
    assert files(context.artifacts_dir) == before
    raw, verification = read_evidence_snapshot(context.artifacts_dir / SNAPSHOT_FILE)
    rechecked = verify_report_claims(load(context, CLAIMS_FILE), raw, verification)
    assert rechecked == saved_coverage
    assert saved_coverage["snapshot"]["chain_hash"] != context.evidence.chain_hash()
    write_report_files(context)
    new = load(context, COVERAGE_FILE)
    assert new["snapshot"]["node_count"] == saved_coverage["snapshot"]["node_count"] + 1
    assert new["verified_coverage"] == saved_coverage["verified_coverage"]


@pytest.mark.parametrize("run_kind", ["analysis", "demo"])
def test_json_markdown_html_share_every_value_id_and_metric(run, run_kind):
    _, context, executor = run
    context.run_kind = run_kind
    executor.execute("write_report")
    catalog, coverage = load(context, CLAIMS_FILE), load(context, COVERAGE_FILE)
    md = context.report_markdown_path.read_text()
    page = context.report_html_path.read_text()
    assert catalog["snapshot"] == coverage["snapshot"]
    for claim in catalog["claims"]:
        assert f"claim_id=`{claim['claim_id']}`" in md
        assert html.escape(claim["claim_id"]) in page
        assert f"`{claim['display_value']}`" in md
        assert html.escape(claim["display_value"]) in page
    for metric in ("reference_coverage", "verified_coverage"):
        m = coverage[metric]
        text = f"{m['numerator']}/{m['denominator']} = {m['ratio']:.2%}"
        assert text in md and text in page
    assert coverage["snapshot"]["chain_hash"] in md and coverage["snapshot"]["chain_hash"] in page


def test_history_reads_never_generate_or_write_back_coverage(run, monkeypatch):
    store, context, executor = run
    executor.execute("write_report")
    monkeypatch.setattr(web, "store", store)
    monkeypatch.setattr(web, "settings", replace(web.settings, storage_dir=store.storage_dir))
    client = TestClient(web.app)
    for historical in (False, True):
        if historical:
            for name in (CLAIMS_FILE, COVERAGE_FILE, SNAPSHOT_FILE):
                (context.artifacts_dir / name).unlink()
        before = files(context.run_dir)
        assert client.get(f"/runs/{context.run_id}").status_code == 200
        assert client.get(f"/api/runs/{context.run_id}/evidence/verify").json()["status"] == "pass"
        assert client.get(f"/runs/{context.run_id}/evidence").status_code == 200
        for name in (CLAIMS_FILE, COVERAGE_FILE, SNAPSHOT_FILE):
            assert client.get(f"/runs/{context.run_id}/artifacts/{name}").status_code == (404 if historical else 200)
        assert files(context.run_dir) == before


@pytest.mark.parametrize("mutation", ["field_swap", "label_swap", "sum_omit", "sum_duplicate"])
def test_frozen_field_schema_cannot_be_rebound(run, mutation):
    _, context, executor = run
    executor.execute("profile_dataset")
    bundle = build_report_coverage(context)
    catalog = bundle["catalog"]
    claim = next(c for c in catalog["claims"] if c["key"] == ("total_rows" if mutation.startswith("sum") else "rows"))
    if mutation == "field_swap":
        claim["required_sources"][0]["result_path"] = ["profile", "columns"]
        claim["value"] = 2
        claim["display_value"] = "2"
    elif mutation == "label_swap":
        claim["label"] = "推测的诊断准确率"
    elif mutation == "sum_omit":
        claim["required_sources"] = []
    else:
        claim["required_sources"] *= 2
        claim["value"] *= 2
        claim["display_value"] = str(claim["value"])
    verify_report_claims(catalog, bundle["raw_snapshot"], bundle["coverage"]["snapshot_verification"])
    assert "source_mismatch" in claim["validation"]["reasons"]


@pytest.mark.parametrize("raw", [{"schema_version": 2, "nodes": [{"node_id": []}]}, {"schema_version": "bad", "nodes": []}, None])
def test_malformed_chain_still_renders_unassessable_report(run, raw):
    _, context, _ = run
    context.evidence.path.write_text(json.dumps(raw))
    md = build_markdown_report(context)
    assert "不可评估" in md
    assert "null/5 = null" in md


def test_malformed_nested_profile_is_retained_as_unverifiable(run):
    _, context, _ = run
    context.tool_results[0]["result"]["profile"]["column_profiles"] = [None]
    bundle = build_report_coverage(context)
    claims = [c for c in bundle["catalog"]["claims"] if c["key"] == "column_profiles"]
    assert claims
    assert all("unverifiable" in c["validation"]["reasons"] for c in claims)


@pytest.mark.parametrize("tool,field,bad", [("apply_rules", "rule_results", 123), ("mine_association_rules", "rules", {}), ("apply_rules", "rule_results", [None])])
def test_malformed_rule_collections_keep_fixed_claims(run, tool, field, bad):
    _, context, _ = run
    context.tool_results.append({"tool": tool, "arguments": {}, "result": {"dataset_id": "x", field: bad}})
    bundle = build_report_coverage(context)
    category = "rule_execution" if tool == "apply_rules" else "association"
    claims = [c for c in bundle["catalog"]["claims"] if c["category"] == category]
    assert len(claims) >= (4 if category == "rule_execution" else 10)
    assert any("unverifiable" in c["validation"]["reasons"] for c in claims)


def test_required_second_dataset_cannot_be_omitted_even_with_consistent_sum(run):
    store, context, executor = run
    other = store.save_bytes(context, data=b"x\n1\n2\n3\n", original_name="b.csv", kind="dataset")
    executor.execute("profile_dataset", {"dataset_id": other.file_id})
    bundle = build_report_coverage(context)
    claim = next(c for c in bundle["catalog"]["claims"] if c["key"] == "total_rows")
    claim["required_sources"] = claim["required_sources"][:1]
    claim["value"], claim["display_value"] = 2, "2"
    verify_report_claims(bundle["catalog"], bundle["raw_snapshot"], bundle["coverage"]["snapshot_verification"])
    assert "source_mismatch" in claim["validation"]["reasons"]


def test_multiple_dataset_report_has_real_anchors_and_latest_summary_source(run):
    store, context, executor = run
    other = store.save_bytes(context, data=b"x\n1\n2\n3\n", original_name="b.csv", kind="dataset")
    executor.execute("profile_dataset", {"dataset_id": other.file_id})
    executor.execute("profile_dataset", {"dataset_id": context.dataset_file_ids[0]})
    executor.execute("write_report")
    catalog = load(context, CLAIMS_FILE)
    page = context.report_html_path.read_text()
    assert len(catalog["claims"]) == 13
    assert all(f'id="{c["claim_id"]}"' in page for c in catalog["claims"])
    latest = next(c for c in catalog["claims"] if c["claim_id"] == f"{context.run_id}:tool:2:rows")
    hero = page.partition('aria-label="报告摘要"')[2].partition('</section>')[0]
    assert latest["claim_id"] in hero
    assert latest["display_value"] in hero


def test_invalid_reference_id_type_never_crashes_report(run):
    _, context, _ = run
    context.tool_results[0]["evidence_reference"]["node_id"] = ["invalid"]
    bundle = build_report_coverage(context)
    assert bundle["coverage"]["reference_coverage"]["numerator"] == 0
    assert bundle["coverage"]["verified_coverage"]["numerator"] == 0
    assert "missing_reference" in build_markdown_report(context, bundle=bundle)
