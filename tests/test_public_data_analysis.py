import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from aircraft_agent.agent.runtime import RunStore
from aircraft_agent.common.config import Settings
from aircraft_agent.evidence.chain import verify_chain
from aircraft_agent.interface import app as app_module


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def approved(tmp_path, monkeypatch):
    from aircraft_agent.telemetry import public_data as data

    root = tmp_path / "source"
    root.mkdir()
    raw = root / "case-raw"
    raw.mkdir()
    features = b"gyro_rad[0],gyro_rad[1],gyro_rad[2]\n0.1,0.2,0.3\n0.2,0.3,0.4\n"
    (raw / "features.csv").write_bytes(features)
    manifest = {"schema": "rflymad-raw-v1", "source_sha256": "a" * 64,
                "features": ["gyro_rad[0]", "gyro_rad[1]", "gyro_rad[2]"], "rows": 2,
                "usage": "development", "test_eligible": False,
                "artifacts": {"features.csv": sha(features)}}
    (raw / "manifest.json").write_text(json.dumps(manifest))
    method = dict(alarm_count=1, positive_outputs=2, alarm_time_difference_us=100,
                  classifications={"early": 0, "matched": 1, "duplicate": 0, "late": 0},
                  support={"raw_span_us": 1000, "integration_support_us": 900,
                           "ready_integration_support_us": 800}, alarms=[])
    result = {"case": "case", "source_sha256": "a" * 64, "reference_us": 10,
              "first_us": 0, "last_us": 1000, "independent_flight_certified": False,
              "methods": {name: method for name in ("single", "three", "forest")}}
    (root / "case-result.json").write_text(json.dumps(result))
    for name in ("single", "three", "forest"):
        (root / f"case-{name}-scores.csv").write_text("score,alarm\n1,true\n")
    hashes = {str(p.relative_to(root)): sha(p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    (root / "hashes.json").write_text(json.dumps(hashes))
    spec = data.PublicCase("fixture", "RflyMAD 合成夹具", "case", "publisher_fault", root,
                           sha((root / "hashes.json").read_bytes()))
    monkeypatch.setattr(data, "CASES", {"fixture": spec})
    return spec, root, result


def settings(tmp_path, key="fixture-key", protocol="responses"):
    return Settings(storage_dir=tmp_path / "runs", provider="bailian", openai_api_key=key,
                    openai_model="fixture-model", base_url="https://example.invalid/v1",
                    force_openai=True, max_tool_steps=10, api_protocol=protocol)


def test_public_data_entry_exists():
    response = TestClient(app_module.app).get("/public-data")
    assert response.status_code == 200
    assert "RflyMAD" in response.text
    assert "历史分析复用" in response.text


def test_approved_data_has_actual_rows_and_bound_sources(approved):
    from aircraft_agent.telemetry.public_data import load_case
    spec, root, _ = approved
    before = {str(p): sha(p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    loaded = load_case(spec.case_id)
    assert loaded["profile"]["rows"] == 2
    assert loaded["profile"]["columns"] == 3
    assert loaded["profile"]["preview"][0]["gyro_rad[0]"] == "0.1"
    assert loaded["analysis"]["methods"]["forest"]["alarm_count"] == 1
    assert loaded["analysis_mode"] == "frozen_result_reuse"
    assert {str(p): sha(p.read_bytes()) for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("target", ["case-raw/features.csv", "case-result.json", "case-forest-scores.csv", "hashes.json"])
def test_changed_source_is_rejected_before_model(approved, target):
    from aircraft_agent.telemetry.public_data import load_case
    _, root, _ = approved
    (root / target).write_text("tampered")
    with pytest.raises(ValueError, match="hash|完整性"):
        load_case("fixture")


def test_symlink_source_is_rejected(approved, tmp_path):
    from aircraft_agent.telemetry.public_data import load_case
    _, root, _ = approved
    original = root / "case-raw/features.csv"
    other = tmp_path / "same.csv"
    other.write_bytes(original.read_bytes())
    original.unlink()
    original.symlink_to(other)
    with pytest.raises(ValueError, match="链接|路径"):
        load_case("fixture")


def fake_response(text):
    return SimpleNamespace(output_text=text, id="fixture-response-id", model="fixture-model", status="completed",
                           usage=SimpleNamespace(model_dump=lambda: {"input_tokens": 50, "output_tokens": 20}))


@pytest.mark.parametrize("protocol", ["responses", "chat_completions"])
def test_model_uses_bounded_real_client_path_and_known_fact_ids(approved, tmp_path, monkeypatch, protocol):
    from aircraft_agent.agent import public_analysis as service
    calls = []
    answer = {"observations": [{"text": "合成测试：数据有两行。", "fact_ids": ["data.rows"]}],
              "limitations": ["开发观察"], "suggestions": ["复核原始记录"]}
    def create(**kwargs):
        calls.append(kwargs)
        if protocol == "responses":
            return fake_response(json.dumps(answer))
        return SimpleNamespace(id="fixture-response-id", model="fixture-model",
                               choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(answer)))],
                               usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 50, "completion_tokens": 20}))
    client = SimpleNamespace(responses=SimpleNamespace(create=create),
                             chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    def options(**kwargs):
        assert kwargs["max_retries"] == 0
        assert kwargs["timeout"] == 90
        return client
    client.with_options = options
    monkeypatch.setattr(service, "build_llm_provider", lambda _: SimpleNamespace(client=client))
    context = RunStore(tmp_path / "runs").create_run("合成测试")
    result = service.run_public_analysis(context, settings(tmp_path, protocol=protocol), "fixture")
    assert result["model"]["status"] == "completed"
    assert result["model"]["response_id"] == "fixture-response-id"
    assert result["model"]["usage"]
    assert len(calls) == 1
    assert calls[0]["model"] == "fixture-model"
    assert "fixture-key" not in json.dumps(result)
    assert context.status == "complete"
    assert verify_chain(context.evidence.to_dict()).valid
    assert context.report_html_path.is_file()
    assert "真实模型解读" in context.report_html_path.read_text()


def test_no_credentials_is_blocked_not_offline_success(approved, tmp_path, monkeypatch):
    from aircraft_agent.agent import public_analysis as service
    monkeypatch.setattr(service, "build_llm_provider", lambda _: pytest.fail("must not call model"))
    context = RunStore(tmp_path / "runs").create_run("blocked")
    result = service.run_public_analysis(context, settings(tmp_path, key=None), "fixture")
    assert result["model"]["status"] == "blocked"
    assert context.status == "failed"
    assert result["dataset"]["rows"] == 2
    assert not result["model"].get("response_id")


def test_unknown_model_fact_reference_rejected():
    from aircraft_agent.agent.public_analysis import validate_interpretation
    with pytest.raises(ValueError, match="引用"):
        validate_interpretation('{"observations":[{"text":"无依据","fact_ids":["invented"]}],"limitations":[],"suggestions":[]}', {"data.rows"})


def test_model_exception_is_visible_and_has_no_credential_leak(approved, tmp_path, monkeypatch):
    from aircraft_agent.agent import public_analysis as service
    monkeypatch.setattr(service, "build_llm_provider", lambda _: (_ for _ in ()).throw(RuntimeError("secret-fixture-key")))
    context = RunStore(tmp_path / "runs").create_run("failure")
    result = service.run_public_analysis(context, settings(tmp_path), "fixture")
    assert result["model"]["status"] == "failed"
    assert context.status == "failed"
    assert "secret-fixture-key" not in json.dumps(result)
    assert "secret-fixture-key" not in context.report_html_path.read_text()


def test_public_data_web_rejects_unknown_source():
    response = TestClient(app_module.app).post("/public-data/runs", data={"case_id": "../../etc/passwd"})
    assert response.status_code in (400, 422)


def test_import_only_is_explicitly_not_a_model_success(approved, tmp_path, monkeypatch):
    from aircraft_agent.agent import public_analysis as service
    monkeypatch.setattr(service, "build_llm_provider", lambda _: pytest.fail("import only must not call model"))
    context = RunStore(tmp_path / "runs").create_run("data only")
    result = service.run_public_analysis(context, settings(tmp_path), "fixture", import_only=True)
    assert context.status == "complete"
    assert result["model"]["status"] == "not_requested"
    assert result["model"]["requests"] == 0
    assert len(context.agent_trace) == 2
    assert not any(node.type == "model_call" for node in context.evidence.nodes)
    assert "本次仅接入数据，未请求模型" in context.report_html_path.read_text()


def test_web_public_data_run_uses_same_pipeline_and_report(approved, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "store", RunStore(tmp_path / "web-runs"))
    monkeypatch.setattr(app_module, "settings", replace(settings(tmp_path), storage_dir=tmp_path / "web-runs"))
    client = TestClient(app_module.app)
    response = client.post("/public-data/runs", data={"case_id": "fixture", "analysis_mode": "import_only"}, follow_redirects=False)
    assert response.status_code == 303
    run_id = response.headers["location"].split("/")[2]
    data = client.get(f"/api/runs/{run_id}").json()
    assert data["run_kind"] == "public_data"
    assert data["status"] == "complete"
    report = client.get(f"/runs/{run_id}")
    assert "三方法已保存结果" in report.text
    assert "本次仅接入数据" in report.text
    artifact = client.get(f"/runs/{run_id}/artifacts/public_result.json")
    assert artifact.status_code == 200 and artifact.json()["dataset"]["rows"] == 2
    assert client.get(f"/api/runs/{run_id}/evidence/verify").json()["valid"] is True


@pytest.mark.parametrize("policy,url", [("frozen-native", "http://127.0.0.1:11436/v1"), (None, "http://127.0.0.1:11436/v1")])
def test_native_stop_is_not_bypassed_by_summary_entry(approved, tmp_path, monkeypatch, policy, url):
    from aircraft_agent.agent import public_analysis as service
    monkeypatch.setattr(service, "build_llm_provider", lambda _: pytest.fail("frozen endpoint must not be called"))
    context = RunStore(tmp_path / "runs").create_run("native stopped")
    config = replace(settings(tmp_path), model_input_policy=policy, base_url=url)
    result = service.run_public_analysis(context, config, "fixture")
    assert result["model"]["status"] == "blocked"
    assert result["model"]["requests"] == 0


def test_provider_quota_error_is_preserved_and_redacted(approved, tmp_path, monkeypatch):
    from aircraft_agent.agent import public_analysis as service
    class QuotaError(Exception):
        status_code = 403
        code = "AllocationQuota.FreeTierOnly"
        body = {"message": "Free quota exhausted; fixture-key"}
    def denied(**_):
        raise QuotaError()
    client = SimpleNamespace(responses=SimpleNamespace(create=denied))
    client.with_options = lambda **_: client
    monkeypatch.setattr(service, "build_llm_provider", lambda _: SimpleNamespace(client=client))
    context = RunStore(tmp_path / "runs").create_run("quota")
    result = service.run_public_analysis(context, settings(tmp_path), "fixture")
    assert result["model"]["status"] == "blocked"
    assert result["model"]["requests"] == 1
    assert result["model"]["provider_error_code"] == "AllocationQuota.FreeTierOnly"
    assert "fixture-key" not in json.dumps(result)
    assert "免费额度已耗尽" in context.report_html_path.read_text()


@pytest.mark.parametrize("raw", [
    '{"observations":[],"limitations":[],"suggestions":[]}',
    '{"observations":[{"text":"无引用","fact_ids":[]}],"limitations":[],"suggestions":[]}',
    'not json',
])
def test_model_without_valid_grounding_is_not_accepted(raw):
    from aircraft_agent.agent.public_analysis import validate_interpretation
    with pytest.raises(ValueError):
        validate_interpretation(raw, {"data.rows"})
