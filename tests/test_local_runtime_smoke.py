from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from aircraft_agent.agent import local_runtime_smoke as smoke
from aircraft_agent.agent.local_runtime_smoke import extract_run_summary, write_smoke_outputs
from aircraft_agent.common.utils import read_json, write_json


def _fake_run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "run-1"
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True)
    write_json(
        run_dir / "manifest.json",
        {
            "run_id": "run-1",
            "created_at": "2026-07-13T02:00:00Z",
            "updated_at": "2026-07-13T02:01:00Z",
            "status": "complete",
            "chain_hash": "chain-123",
            "report_html_path": str(artifacts / "report.html"),
            "report_markdown_path": str(artifacts / "report.md"),
            "model_config": {
                "mode": "model_auto",
                "provider": "custom_openai",
                "model": "local-model",
                "base_url": "http://127.0.0.1:11434/v1",
                "api_protocol": "chat_completions",
            },
            "agent_trace": [
                {"action": "profile_dataset"},
                {"action": "parse_rule_library"},
                {"action": "apply_rules"},
                {"action": "validate_analysis"},
                {"action": "write_report"},
            ],
            "toolbox_manifest": [],
            "validation_results": [
                {
                    "status": "passed",
                    "missing_tools": [],
                    "evidence_verification": {"valid": True, "verified": True},
                }
            ],
            "evidence_verification": {"valid": True, "verified": True},
        },
    )
    write_json(
        run_dir / "run_metadata.json",
        {"evidence": {"node_count": 6, "chain_hash": "chain-123", "verification": {"valid": True}}},
    )
    write_json(
        run_dir / "evidence_chain.json",
        {
            "schema_version": 2,
            "chain_hash": "chain-123",
            "nodes": [
                {
                    "type": "model_call",
                    "tool_name": "chat_completions",
                    "model_response_id": "resp-1",
                    "arguments": {
                        "provider": "custom_openai",
                        "model": "local-model",
                        "base_url": "http://127.0.0.1:11434/v1",
                        "api_protocol": "chat_completions",
                    },
                },
                {"type": "tool_call", "tool_name": "profile_dataset"},
                {"type": "tool_call", "tool_name": "parse_rule_library"},
                {"type": "tool_call", "tool_name": "apply_rules"},
                {"type": "tool_call", "tool_name": "validate_analysis"},
                {"type": "tool_call", "tool_name": "write_report"},
            ],
        },
    )
    (artifacts / "report.html").write_text("<html>ok</html>", encoding="utf-8")
    (artifacts / "report.md").write_text("# ok", encoding="utf-8")
    return run_dir


def test_extract_run_summary_reads_manifest_metadata_and_evidence(tmp_path: Path) -> None:
    run_dir = _fake_run_dir(tmp_path)

    summary = extract_run_summary(
        run_dir,
        elapsed_seconds=3.25,
        runtime_label="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434/v1/",
        requested_api_protocol="chat_completions",
    )

    assert summary["run_id"] == "run-1"
    assert summary["record_id"] == "run-1"
    assert summary["recorded_at"] == "2026-07-13T02:01:00Z"
    assert summary["runtime_label"] == "ollama"
    assert summary["model"] == "local-model"
    assert summary["base_url"] == "http://127.0.0.1:11434/v1/"
    assert summary["api_protocol"] == "chat_completions"
    assert summary["requested_provider"] == "custom_openai"
    assert summary["requested_model"] == "local-model"
    assert summary["requested_base_url"] == "http://127.0.0.1:11434/v1/"
    assert summary["requested_api_protocol"] == "chat_completions"
    assert summary["observed_provider"] == "custom_openai"
    assert summary["observed_model"] == "local-model"
    assert summary["observed_base_url"] == "http://127.0.0.1:11434/v1"
    assert summary["observed_api_protocol"] == "chat_completions"
    assert summary["runtime_config_matches"] is True
    assert summary["runtime_config_mismatch_reasons"] == []
    assert summary["status"] == "complete"
    assert summary["run_status"] == "complete"
    assert summary["validation_status"] == "passed"
    assert summary["missing_tools"] == []
    assert summary["verify_chain_valid"] is True
    assert summary["verify_chain_verified"] is True
    assert summary["chain_hash"] == "chain-123"
    assert summary["model_call_count"] == 1
    assert summary["tool_call_count"] == 5
    assert summary["agent_step_count"] == 5
    assert summary["called_tool_names"] == [
        "profile_dataset",
        "parse_rule_library",
        "apply_rules",
        "validate_analysis",
        "write_report",
    ]
    assert summary["required_critical_tools"] == [
        "profile_dataset",
        "parse_rule_library",
        "apply_rules",
        "validate_analysis",
    ]
    assert summary["missing_critical_tools"] == []
    assert summary["elapsed_seconds"] == 3.25
    assert summary["reports_present"] is True
    assert summary["provider_model_response_count"] == 1
    assert summary["benchmark_success"] is True
    assert summary["benchmark_verdict"] == "PASS"


def test_write_smoke_outputs_writes_json_and_markdown(tmp_path: Path) -> None:
    summary = {
        "record_id": "record-1",
        "recorded_at": "2026-07-13T00:00:00Z",
        "run_id": "run-1",
        "runtime_label": "ollama",
        "model": "local-model",
        "base_url": "http://127.0.0.1:11434/v1",
        "api_protocol": "chat_completions",
        "requested_provider": "custom_openai",
        "requested_model": "local-model",
        "requested_base_url": "http://127.0.0.1:11434/v1",
        "requested_api_protocol": "chat_completions",
        "observed_provider": "custom_openai",
        "observed_model": "local-model",
        "observed_base_url": "http://127.0.0.1:11434/v1",
        "observed_api_protocol": "chat_completions",
        "runtime_config_matches": True,
        "runtime_config_mismatch_reasons": [],
        "status": "complete",
        "validation_status": "passed",
        "missing_tools": [],
        "verify_chain_valid": True,
        "verify_chain_verified": True,
        "chain_hash": "chain-123",
        "called_tool_names": [
            "profile_dataset",
            "parse_rule_library",
            "apply_rules",
            "validate_analysis",
            "write_report",
        ],
        "required_critical_tools": [
            "profile_dataset",
            "parse_rule_library",
            "apply_rules",
            "validate_analysis",
        ],
        "missing_critical_tools": [],
        "elapsed_seconds": 3.25,
        "fallback_detected": False,
        "notes": [],
    }

    paths = write_smoke_outputs(summary, tmp_path)

    json_path = Path(paths["json"])
    markdown_path = Path(paths["markdown"])
    assert json.loads(json_path.read_text(encoding="utf-8"))["run_id"] == "run-1"
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Local Runtime Smoke Result" in markdown
    assert "`chain-123`" in markdown
    assert "ollama" in markdown
    assert "Record ID: `record-1`" in markdown
    assert "Requested provider: `custom_openai`" in markdown
    assert "Observed model: `local-model`" in markdown
    assert "Runtime config matches: `True`" in markdown
    assert "verify_chain verified: `True`" in markdown
    assert "Called tools: `profile_dataset, parse_rule_library, apply_rules, validate_analysis, write_report`" in markdown
    assert "Required critical tools: `profile_dataset, parse_rule_library, apply_rules, validate_analysis`" in markdown
    assert "Missing critical tools: `None`" in markdown


def test_extract_run_summary_rejects_missing_report(tmp_path: Path) -> None:
    run_dir = _fake_run_dir(tmp_path)
    (run_dir / "artifacts" / "report.md").unlink()

    summary = extract_run_summary(
        run_dir,
        elapsed_seconds=1.0,
        runtime_label="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434/v1",
        requested_api_protocol="chat_completions",
    )

    assert summary["status"] == "complete"
    assert summary["run_status"] == "complete"
    assert summary["reports_present"] is False
    assert summary["benchmark_success"] is False
    assert "reports missing" in summary["benchmark_failure_reasons"]


def test_extract_run_summary_rejects_model_call_without_provider_response(tmp_path: Path) -> None:
    run_dir = _fake_run_dir(tmp_path)
    evidence_path = run_dir / "evidence_chain.json"
    evidence = read_json(evidence_path)
    evidence["nodes"][0]["model_response_id"] = None
    write_json(evidence_path, evidence)

    summary = extract_run_summary(
        run_dir,
        elapsed_seconds=1.0,
        runtime_label="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434/v1",
        requested_api_protocol="chat_completions",
    )

    assert summary["model_call_count"] == 1
    assert summary["provider_model_response_count"] == 0
    assert summary["benchmark_success"] is False
    assert "no provider model response" in summary["benchmark_failure_reasons"]


@pytest.mark.parametrize(
    ("failure_case", "expected_reason"),
    [
        ("run_status", "run did not complete"),
        ("validation", "validation did not pass"),
        ("chain", "evidence verification did not pass"),
    ],
)
def test_extract_run_summary_rejects_failed_required_gate(
    tmp_path: Path,
    failure_case: str,
    expected_reason: str,
) -> None:
    run_dir = _fake_run_dir(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = read_json(manifest_path)
    if failure_case == "run_status":
        manifest["status"] = "failed"
    elif failure_case == "validation":
        manifest["validation_results"][-1]["status"] = "failed"
    else:
        manifest["evidence_verification"]["valid"] = False
    write_json(manifest_path, manifest)

    summary = extract_run_summary(
        run_dir,
        elapsed_seconds=1.0,
        runtime_label="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434/v1",
        requested_api_protocol="chat_completions",
    )

    assert summary["benchmark_success"] is False
    assert expected_reason in summary["benchmark_failure_reasons"]


@pytest.mark.parametrize(
    "omitted_tool",
    ["profile_dataset", "parse_rule_library", "apply_rules", "validate_analysis"],
)
def test_extract_run_summary_rejects_each_missing_critical_tool(
    tmp_path: Path,
    omitted_tool: str,
) -> None:
    run_dir = _fake_run_dir(tmp_path)
    evidence_path = run_dir / "evidence_chain.json"
    evidence = read_json(evidence_path)
    evidence["nodes"] = [
        node
        for node in evidence["nodes"]
        if not (node.get("type") == "tool_call" and node.get("tool_name") == omitted_tool)
    ]
    write_json(evidence_path, evidence)

    summary = extract_run_summary(
        run_dir,
        elapsed_seconds=1.0,
        runtime_label="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434/v1",
        requested_api_protocol="chat_completions",
    )

    assert omitted_tool not in summary["called_tool_names"]
    assert summary["missing_critical_tools"] == [omitted_tool]
    assert summary["benchmark_success"] is False
    assert f"critical tools missing: {omitted_tool}" in summary["benchmark_failure_reasons"]


@pytest.mark.parametrize(
    ("failure_case", "expected_reason"),
    [
        ("validation_missing_tools", "validation reports missing tools: write_report"),
        ("chain_not_verified", "evidence verification was not verified"),
        ("missing_chain_hash", "chain hash missing"),
    ],
)
def test_extract_run_summary_rejects_strengthened_claim_gate(
    tmp_path: Path,
    failure_case: str,
    expected_reason: str,
) -> None:
    run_dir = _fake_run_dir(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = read_json(manifest_path)
    if failure_case == "validation_missing_tools":
        manifest["validation_results"][-1]["missing_tools"] = ["write_report"]
    elif failure_case == "chain_not_verified":
        manifest["evidence_verification"]["verified"] = False
    else:
        manifest["chain_hash"] = None
        metadata_path = run_dir / "run_metadata.json"
        metadata = read_json(metadata_path)
        metadata["evidence"]["chain_hash"] = None
        write_json(metadata_path, metadata)
        evidence_path = run_dir / "evidence_chain.json"
        evidence = read_json(evidence_path)
        evidence["chain_hash"] = None
        write_json(evidence_path, evidence)
    write_json(manifest_path, manifest)

    summary = extract_run_summary(
        run_dir,
        elapsed_seconds=1.0,
        runtime_label="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434/v1",
        requested_api_protocol="chat_completions",
    )

    assert summary["benchmark_success"] is False
    assert expected_reason in summary["benchmark_failure_reasons"]


@pytest.mark.parametrize(
    ("field", "observed_value", "expected_reason"),
    [
        pytest.param(
            "provider",
            "openai",
            "provider mismatch: requested 'custom_openai', observed 'openai'",
            id="provider-mismatch",
        ),
        pytest.param(
            "provider",
            None,
            "provider missing from provider response evidence",
            id="provider-missing",
        ),
        pytest.param(
            "model",
            "other-model",
            "model mismatch: requested 'local-model', observed 'other-model'",
            id="model-mismatch",
        ),
        pytest.param(
            "model",
            None,
            "model missing from provider response evidence",
            id="model-missing",
        ),
        pytest.param(
            "base_url",
            "http://127.0.0.1:8000/v1",
            "base_url mismatch: requested 'http://127.0.0.1:11434/v1', observed 'http://127.0.0.1:8000/v1'",
            id="base-url-mismatch",
        ),
        pytest.param(
            "base_url",
            None,
            "base_url missing from provider response evidence",
            id="base-url-missing",
        ),
        pytest.param(
            "api_protocol",
            "responses",
            "api_protocol mismatch: requested 'chat_completions', observed 'responses'",
            id="protocol-mismatch",
        ),
        pytest.param(
            "api_protocol",
            None,
            "api_protocol missing from provider response evidence",
            id="protocol-missing",
        ),
    ],
)
def test_extract_run_summary_rejects_mismatched_or_missing_observed_runtime_config(
    tmp_path: Path,
    field: str,
    observed_value: str | None,
    expected_reason: str,
) -> None:
    run_dir = _fake_run_dir(tmp_path)
    evidence_path = run_dir / "evidence_chain.json"
    evidence = read_json(evidence_path)
    observed_arguments = evidence["nodes"][0]["arguments"]
    if observed_value is None:
        observed_arguments.pop(field)
    else:
        observed_arguments[field] = observed_value
    write_json(evidence_path, evidence)

    summary = extract_run_summary(
        run_dir,
        elapsed_seconds=1.0,
        runtime_label="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434/v1/",
        requested_api_protocol="chat_completions",
    )

    assert summary["model"] == "local-model"
    assert summary["base_url"] == "http://127.0.0.1:11434/v1/"
    assert summary["api_protocol"] == "chat_completions"
    assert summary[f"observed_{field}"] == observed_value
    assert summary["runtime_config_matches"] is False
    assert expected_reason in summary["runtime_config_mismatch_reasons"]
    assert "runtime configuration mismatch" in summary["benchmark_failure_reasons"]
    assert summary["benchmark_success"] is False


def test_complete_fallback_run_is_not_pass_and_markdown_is_failed(tmp_path: Path) -> None:
    run_dir = _fake_run_dir(tmp_path)
    evidence_path = run_dir / "evidence_chain.json"
    evidence = read_json(evidence_path)
    evidence["nodes"][0].update(
        {
            "model_response_id": None,
            "summary": "模型 API 调用失败，已回退到本地确定性流程。",
        }
    )
    write_json(evidence_path, evidence)

    summary = extract_run_summary(
        run_dir,
        elapsed_seconds=1.0,
        runtime_label="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434/v1",
        requested_api_protocol="chat_completions",
    )
    paths = write_smoke_outputs(summary, tmp_path / "benchmarks")
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")

    assert summary["status"] == "complete"
    assert summary["fallback_detected"] is True
    assert summary["benchmark_success"] is False
    assert summary["benchmark_verdict"] == "FAIL"
    assert "Verdict: **FAIL**" in markdown


def test_run_cli_demo_uses_explicit_demo_inputs_and_runtime_environment(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(smoke.subprocess, "run", fake_run)
    config = smoke.SmokeConfig(
        base_url="http://127.0.0.1:11434/v1",
        model="local-model",
        api_key="secret",
        protocol="chat_completions",
        force_model_api=True,
    )

    code, stdout, stderr, elapsed = smoke.run_cli_demo(config)

    command = captured["command"]
    kwargs = captured["kwargs"]
    assert "--demo" not in command
    assert command[-4:] == [
        "--rule",
        str(smoke.DEMO_RULE_PATH),
        "--dataset",
        str(smoke.DEMO_DATASET_PATH),
    ]
    assert kwargs["env"]["LLM_PROVIDER"] == "custom_openai"
    assert kwargs["env"]["LLM_API_PROTOCOL"] == "chat_completions"
    assert kwargs["env"]["LLM_BASE_URL"] == config.base_url
    assert kwargs["env"]["LLM_API_KEY"] == "secret"
    assert kwargs["env"]["LLM_MODEL"] == "local-model"
    assert kwargs["env"]["AGENT_MVP_FORCE_MODEL_API"] == "1"
    assert code == 0
    assert stdout == "ok"
    assert stderr == ""
    assert elapsed >= 0


def test_run_smoke_records_timeout_as_auditable_failure(monkeypatch, tmp_path: Path) -> None:
    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(
            command,
            kwargs["timeout"],
            output="partial stdout",
            stderr="partial stderr",
        )

    monkeypatch.setattr(smoke.subprocess, "run", fake_run)
    config = smoke.SmokeConfig(
        base_url="http://127.0.0.1:11434/v1",
        model="local-model",
        output_dir=tmp_path,
        timeout=7,
    )

    summary = smoke.run_smoke(config)

    assert summary["status"] == "failed"
    assert summary["record_id"]
    assert summary["recorded_at"]
    assert summary["run_id"] is None
    assert summary["benchmark_success"] is False
    assert summary["benchmark_verdict"] == "FAIL"
    assert summary["stdout"] == "partial stdout"
    assert "partial stderr" in summary["stderr"]
    assert any("timed out after 7 seconds" in note for note in summary["notes"])
    output = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert output["benchmark_success"] is False


def test_run_smoke_records_cli_failure(monkeypatch, tmp_path: Path) -> None:
    def fake_run_cli_demo(config):
        return 1, "no run id", "connection refused", 0.25

    monkeypatch.setattr(smoke, "run_cli_demo", fake_run_cli_demo)
    summary = smoke.run_smoke(
        smoke.SmokeConfig(
            base_url="http://127.0.0.1:9/v1",
            model="missing",
            runtime_label="unavailable",
            output_dir=tmp_path,
            timeout=1,
        )
    )

    assert summary["status"] == "failed"
    assert summary["record_id"]
    assert summary["recorded_at"]
    assert summary["run_id"] is None
    assert summary["run_status"] == "failed"
    assert summary["verify_chain_valid"] is False
    assert summary["validation_status"] is None
    assert summary["elapsed_seconds"] == 0.25
    assert "connection refused" in summary["stderr"]
    assert summary["requested_provider"] == "custom_openai"
    assert summary["requested_model"] == "missing"
    assert summary["requested_base_url"] == "http://127.0.0.1:9/v1"
    assert summary["requested_api_protocol"] == "chat_completions"

    output_path = next(tmp_path.glob("*.json"))
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["status"] == "failed"
    assert output["verify_chain_valid"] is False
    assert "connection refused" in output["stderr"]
    assert summary["record_id"] in output_path.stem
    markdown = next(tmp_path.glob("*.md")).read_text(encoding="utf-8")
    assert f"Record ID: `{summary['record_id']}`" in markdown
    assert f"Recorded at: `{summary['recorded_at']}`" in markdown


@pytest.mark.parametrize("exit_code", [1, smoke.TIMEOUT_EXIT_CODE], ids=["failure", "timeout"])
def test_run_smoke_preserves_repeated_no_run_attempts(
    monkeypatch,
    tmp_path: Path,
    exit_code: int,
) -> None:
    def fake_run_cli_demo(config):
        return exit_code, "no run id", "runtime unavailable", 0.25

    monkeypatch.setattr(smoke, "run_cli_demo", fake_run_cli_demo)
    config = smoke.SmokeConfig(
        base_url="http://127.0.0.1:9/v1",
        model="missing",
        runtime_label="unavailable",
        output_dir=tmp_path,
        timeout=1,
    )

    first = smoke.run_smoke(config)
    second = smoke.run_smoke(config)

    assert first["run_id"] is None
    assert second["run_id"] is None
    assert first["record_id"] != second["record_id"]
    json_paths = sorted(tmp_path.glob("*.json"))
    markdown_paths = sorted(tmp_path.glob("*.md"))
    assert len(json_paths) == 2
    assert len(markdown_paths) == 2
    assert {path.stem for path in json_paths} == {first["record_id"], second["record_id"]}
    assert all(path.is_file() for path in (*json_paths, *markdown_paths))


@pytest.mark.parametrize("manifest_state", ["missing", "malformed"])
def test_run_smoke_records_artifact_extraction_failure(
    monkeypatch,
    tmp_path: Path,
    manifest_state: str,
) -> None:
    run_dir = _fake_run_dir(tmp_path)
    manifest_path = run_dir / "manifest.json"
    if manifest_state == "missing":
        manifest_path.unlink()
    else:
        manifest_path.write_text("{not valid json", encoding="utf-8")
    stdout = "x" * 4500 + f"\n运行 ID: {run_dir.name}\n"
    stderr = "e" * 4500

    def fake_run_cli_demo(config):
        return 0, stdout, stderr, 0.75

    monkeypatch.setattr(smoke, "run_cli_demo", fake_run_cli_demo)
    monkeypatch.setenv("AGENT_MVP_STORAGE_DIR", str(tmp_path / "runs"))
    output_dir = tmp_path / "benchmarks"

    summary = smoke.run_smoke(
        smoke.SmokeConfig(
            base_url="http://127.0.0.1:11434/v1/",
            model="local-model",
            protocol="chat_completions",
            runtime_label="ollama",
            output_dir=output_dir,
            timeout=1,
        )
    )

    assert summary["run_id"] == "run-1"
    assert summary["record_id"]
    assert summary["recorded_at"]
    assert summary["status"] == "failed"
    assert summary["run_status"] == "failed"
    assert summary["benchmark_success"] is False
    assert summary["requested_provider"] == "custom_openai"
    assert summary["requested_model"] == "local-model"
    assert summary["requested_base_url"] == "http://127.0.0.1:11434/v1/"
    assert summary["requested_api_protocol"] == "chat_completions"
    assert summary["elapsed_seconds"] == 0.75
    assert len(summary["stdout"]) <= 4000
    assert len(summary["stderr"]) <= 4000
    assert summary["artifact_extraction_error"]
    assert "artifact extraction failed" in summary["reason"].lower()
    assert any("artifact extraction failed" in note.lower() for note in summary["notes"])
    json_path = next(output_dir.glob("*.json"))
    markdown = next(output_dir.glob("*.md")).read_text(encoding="utf-8")
    assert "run-1" in json_path.stem
    assert summary["record_id"] not in json_path.stem
    assert f"Record ID: `{summary['record_id']}`" in markdown
    assert "Artifact extraction error:" in markdown


def test_run_smoke_attributes_protocol_to_successful_evidence_when_manifest_omits_it(
    monkeypatch,
    tmp_path: Path,
) -> None:
    run_dir = _fake_run_dir(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["model_config"].pop("api_protocol")
    manifest["model_config"]["provider"] = "untrusted-manifest-provider"
    manifest["model_config"]["model"] = "untrusted-manifest-model"
    manifest["model_config"]["base_url"] = "http://127.0.0.1:1/v1"
    write_json(manifest_path, manifest)

    def fake_run_cli_demo(config):
        return 0, f"运行 ID: {run_dir.name}\n", "", 0.5

    monkeypatch.setattr(smoke, "run_cli_demo", fake_run_cli_demo)
    monkeypatch.setenv("AGENT_MVP_STORAGE_DIR", str(tmp_path / "runs"))
    output_dir = tmp_path / "benchmarks"

    summary = smoke.run_smoke(
        smoke.SmokeConfig(
            base_url="http://127.0.0.1:11434/v1",
            model="local-model",
            protocol="chat_completions",
            runtime_label="ollama",
            output_dir=output_dir,
            timeout=1,
        )
    )

    assert summary["api_protocol"] == "chat_completions"
    assert summary["observed_api_protocol"] == "chat_completions"
    assert summary["runtime_config_matches"] is True
    assert summary["benchmark_success"] is True

    output = json.loads(next(output_dir.glob("*.json")).read_text(encoding="utf-8"))
    markdown = next(output_dir.glob("*.md")).read_text(encoding="utf-8")
    assert summary["record_id"] == "run-1"
    assert summary["recorded_at"] == "2026-07-13T02:01:00Z"
    assert output["record_id"] == summary["record_id"]
    assert output["recorded_at"] == summary["recorded_at"]
    assert output["api_protocol"] == "chat_completions"
    assert output["observed_api_protocol"] == "chat_completions"
    assert f"Record ID: `{summary['record_id']}`" in markdown
    assert f"Recorded at: `{summary['recorded_at']}`" in markdown
    assert "API protocol: `chat_completions`" in markdown


def test_extract_run_summary_uses_created_at_when_updated_at_is_missing(tmp_path: Path) -> None:
    run_dir = _fake_run_dir(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = read_json(manifest_path)
    manifest.pop("updated_at")
    write_json(manifest_path, manifest)

    summary = extract_run_summary(
        run_dir,
        elapsed_seconds=0.5,
        runtime_label="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434/v1",
        requested_api_protocol="chat_completions",
    )

    assert summary["record_id"] == "run-1"
    assert summary["recorded_at"] == "2026-07-13T02:00:00Z"


@pytest.mark.parametrize(("benchmark_success", "expected_code"), [(True, 0), (False, 1)])
def test_main_exit_code_follows_benchmark_success(monkeypatch, benchmark_success: bool, expected_code: int) -> None:
    monkeypatch.setattr(
        smoke,
        "run_smoke",
        lambda config: {
            "status": "complete",
            "benchmark_success": benchmark_success,
            "benchmark_verdict": "PASS" if benchmark_success else "FAIL",
            "fallback_detected": not benchmark_success,
        },
    )

    code = smoke.main(["--base-url", "http://127.0.0.1:11434/v1", "--model", "local-model"])

    assert code == expected_code


def test_discover_runtime_candidates_uses_probe_function() -> None:
    checked: list[str] = []

    def fake_probe(url: str, timeout: float = 2.0) -> bool:
        checked.append(url)
        return url == "http://127.0.0.1:11434/v1"

    candidates = smoke.discover_runtime_candidates(probe=fake_probe)

    assert checked == [
        "http://127.0.0.1:11434/v1",
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:1234/v1",
    ]
    assert candidates == [
        smoke.RuntimeCandidate(label="ollama", base_url="http://127.0.0.1:11434/v1")
    ]


def test_discover_runtime_candidates_respects_explicit_empty_list() -> None:
    checked: list[str] = []

    candidates = smoke.discover_runtime_candidates(
        candidates=[],
        probe=lambda url: checked.append(url) or True,
    )

    assert candidates == []
    assert checked == []


@pytest.mark.parametrize(
    "base_url",
    [
        "http://127.0.0.1:11434/v1",
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:1234/v1",
    ],
)
def test_probe_models_endpoint_checks_exact_models_url(monkeypatch, base_url: str) -> None:
    requested: list[tuple[str, float]] = []

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    def fake_urlopen(url: str, *, timeout: float):
        requested.append((url, timeout))
        return FakeResponse()

    monkeypatch.setattr(smoke.urllib.request, "urlopen", fake_urlopen)

    assert smoke.probe_models_endpoint(base_url, timeout=0.25) is True
    assert requested == [(f"{base_url}/models", 0.25)]


def test_write_blocked_result_records_missing_runtime(tmp_path: Path) -> None:
    paths = smoke.write_blocked_result(tmp_path, checked=["ollama", "vllm", "lm_studio"])

    record = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    required_blocked_fields = {
        "run_id": None,
        "runtime_label": None,
        "model": None,
        "base_url": None,
        "elapsed_seconds": 0.0,
        "chain_hash": None,
        "verify_chain_valid": False,
        "verify_chain_verified": False,
        "validation_status": "not_run",
        "fallback_detected": False,
        "status": "blocked",
        "benchmark_success": False,
        "benchmark_verdict": "BLOCKED",
        "reason": "No reachable local runtime was detected.",
        "checked": ["ollama", "vllm", "lm_studio"],
        "notes": ["No reachable local runtime; harness and fake tests can still be completed."],
    }
    assert {key: record[key] for key in required_blocked_fields} == required_blocked_fields
    assert record["record_id"]
    assert record["recorded_at"]
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "Verdict: **BLOCKED**" in markdown
    assert "No reachable local runtime" in markdown
    assert f"Record ID: `{record['record_id']}`" in markdown
    assert f"Recorded at: `{record['recorded_at']}`" in markdown
    assert "Run ID: `None`" in markdown
    assert "Runtime: `None`" in markdown
    assert "Model: `None`" in markdown
    assert "Base URL: `None`" in markdown
    assert "Elapsed seconds: `0.0`" in markdown
    assert "chain_hash: `None`" in markdown
    assert "verify_chain valid: `False`" in markdown
    assert "Validation status: `not_run`" in markdown
    assert "Fallback detected: `False`" in markdown


def test_write_blocked_result_preserves_each_record(tmp_path: Path) -> None:
    first = smoke.write_blocked_result(tmp_path, checked=["ollama", "vllm", "lm_studio"])
    second = smoke.write_blocked_result(tmp_path, checked=["ollama", "vllm", "lm_studio"])

    first_json = Path(first["json"])
    second_json = Path(second["json"])
    first_markdown = Path(first["markdown"])
    second_markdown = Path(second["markdown"])
    assert first_json != second_json
    assert first_markdown != second_markdown
    assert all(path.is_file() for path in (first_json, second_json, first_markdown, second_markdown))
    assert all("None_None_None" not in path.name for path in (first_json, second_json))

    first_record = json.loads(first_json.read_text(encoding="utf-8"))
    second_record = json.loads(second_json.read_text(encoding="utf-8"))
    assert first_record["record_id"] != second_record["record_id"]
    assert first_record["record_id"] in first_json.stem
    assert second_record["record_id"] in second_json.stem
