from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from aircraft_agent.interface import cli


_DIGEST = "a" * 64
_RECOVERY_ID = "b" * 32


def _run(monkeypatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["aircraft-agent", *args])
    with pytest.raises(SystemExit) as error:
        cli.main()
    return error.value.code


def _result(*, status="planned", exit_code=0) -> dict:
    return {
        "status": status,
        "exit_code": exit_code,
        "reason": "只有有效 append pending 可恢复",
        "plan_digest": _DIGEST,
        "recovery_id": _RECOVERY_ID,
        "scope": "仅处理证据存储；不执行 Agent 任务或工具",
        "plan": {"action": "cancel_unappended", "files": {"evidence_chain.jsonl": "original hash"}},
    }


@pytest.fixture(autouse=True)
def _forbid_execution(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("recovery CLI must not configure, create, or execute an Agent run")

    for name in ("get_settings", "RunStore", "AgentRunner", "ToolExecutor", "create_batch_job", "run_batch_job"):
        monkeypatch.setattr(cli, name, fail)


def _forbid_storage_access(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("invalid CLI arguments must be rejected before accessing evidence storage")

    for name in ("plan_evidence_recovery", "apply_evidence_recovery", "verify_evidence_file", "check_evidence_storage"):
        monkeypatch.setattr(cli, name, fail)


@pytest.mark.parametrize("json_args", [[], ["--json"]])
def test_recovery_cli_defaults_to_full_json_plan_and_never_applies(tmp_path, monkeypatch, capsys, json_args):
    result = _result()
    calls = []
    (tmp_path / "historical-report.html").write_bytes(b"historical material")
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}

    def plan(path, *, recovery_id):
        calls.append((path, recovery_id))
        return result

    def fail(*args, **kwargs):
        pytest.fail("default recovery mode must never apply a plan")

    monkeypatch.setattr(cli, "plan_evidence_recovery", plan)
    monkeypatch.setattr(cli, "apply_evidence_recovery", fail)
    assert _run(monkeypatch, "--recover-evidence-storage", str(tmp_path), *json_args) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == result and output.err == ""
    assert calls == [(tmp_path, None)]
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()} == before


def test_recovery_cli_inspects_known_id_without_apply(tmp_path, monkeypatch, capsys):
    calls = []
    result = _result(status="in_progress", exit_code=8)

    def plan(path, *, recovery_id):
        calls.append((path, recovery_id))
        return result

    monkeypatch.setattr(cli, "plan_evidence_recovery", plan)
    assert _run(monkeypatch, "--recover-evidence-storage", str(tmp_path), "--recovery-id", _RECOVERY_ID) == 8
    assert json.loads(capsys.readouterr().out) == result
    assert calls == [(tmp_path, _RECOVERY_ID)]


@pytest.mark.parametrize("apply_mode", [False, True])
def test_recovery_cli_normalizes_hex_case_for_strict_api(tmp_path, monkeypatch, capsys, apply_mode):
    calls = []
    result = _result()

    def plan(path, *, recovery_id):
        calls.append((recovery_id, None))
        return result

    def apply(path, *, plan_digest, operator, recovery_id):
        calls.append((recovery_id, plan_digest))
        return result

    monkeypatch.setattr(cli, "plan_evidence_recovery", plan)
    monkeypatch.setattr(cli, "apply_evidence_recovery", apply)
    arguments = ["--recover-evidence-storage", str(tmp_path), "--recovery-id", _RECOVERY_ID.upper()]
    if apply_mode:
        arguments += ["--apply", "--plan-digest", _DIGEST.upper(), "--operator", "tester"]
    assert _run(monkeypatch, *arguments) == 0
    assert json.loads(capsys.readouterr().out) == result
    assert calls == [(_RECOVERY_ID, _DIGEST if apply_mode else None)]


@pytest.mark.parametrize("recovery_id", [None, _RECOVERY_ID])
def test_recovery_cli_apply_passes_exact_binding_and_operator(tmp_path, monkeypatch, capsys, recovery_id):
    result = _result(status="completed")
    calls = []

    def apply(path, *, plan_digest, operator, recovery_id):
        calls.append((path, plan_digest, operator, recovery_id))
        return result

    def fail(*args, **kwargs):
        pytest.fail("apply API must recheck the bound plan itself")

    monkeypatch.setattr(cli, "apply_evidence_recovery", apply)
    monkeypatch.setattr(cli, "plan_evidence_recovery", fail)
    arguments = ["--recover-evidence-storage", str(tmp_path), "--apply", "--plan-digest", _DIGEST,
                 "--operator", " 本地验收操作者声明 "]
    if recovery_id is not None:
        arguments += ["--recovery-id", recovery_id]
    assert _run(monkeypatch, *arguments) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == result and output.err == ""
    assert calls == [(tmp_path, _DIGEST, " 本地验收操作者声明 ", recovery_id)]


@pytest.mark.parametrize("arguments", [
    ["--verify-evidence", "evidence_chain.json"],
    ["--verify", "evidence_chain.json"],
    ["--verify-evidence-storage", "run"],
])
def test_recovery_cli_modes_are_mutually_exclusive(monkeypatch, capsys, arguments):
    _forbid_storage_access(monkeypatch)
    assert _run(monkeypatch, "--recover-evidence-storage", "run", *arguments) == 2
    output = capsys.readouterr()
    assert output.out == "" and "not allowed with argument" in output.err


@pytest.mark.parametrize("execution_args", [
    ["--demo"], ["--batch-last-avg"], ["--batch-dir", "runs"], ["--batch-dir", ""],
    ["--max-datasets", "0"], ["--max-datasets", "1"], ["--rule", "rule.json"],
    ["--rule", ""], ["--dataset", "dataset.csv"], ["--dataset", ""],
    ["--goal", "analysis"], ["--goal", ""],
])
@pytest.mark.parametrize("apply_args", [[], ["--apply", "--plan-digest", _DIGEST, "--operator", "tester"]])
def test_recovery_cli_rejects_every_execution_option_before_reading(monkeypatch, capsys, execution_args, apply_args):
    _forbid_storage_access(monkeypatch)
    assert _run(monkeypatch, "--recover-evidence-storage", "run", *apply_args, *execution_args) == 2
    output = capsys.readouterr()
    assert output.out == "" and "不能与执行参数" in output.err
    assert execution_args[0] in output.err


@pytest.mark.parametrize("modifiers", [
    ["--apply"], ["--plan-digest", _DIGEST], ["--operator", "tester"], ["--operator", ""],
    ["--recovery-id", _RECOVERY_ID], ["--recovery-id", ""],
])
@pytest.mark.parametrize("mode", [[], ["--verify-evidence", "snapshot.json"], ["--verify-evidence-storage", "run"]])
def test_recovery_modifiers_require_recovery_mode(monkeypatch, capsys, modifiers, mode):
    _forbid_storage_access(monkeypatch)
    assert _run(monkeypatch, *mode, *modifiers) == 2
    output = capsys.readouterr()
    assert output.out == "" and "仅可与 --recover-evidence-storage 一起使用" in output.err


@pytest.mark.parametrize("arguments", [
    ["--plan-digest", _DIGEST], ["--operator", "tester"],
    ["--plan-digest", _DIGEST, "--operator", "tester"],
])
def test_recovery_digest_and_operator_require_explicit_apply(monkeypatch, capsys, arguments):
    _forbid_storage_access(monkeypatch)
    assert _run(monkeypatch, "--recover-evidence-storage", "run", *arguments) == 2
    output = capsys.readouterr()
    assert output.out == "" and "仅可与 --apply 一起使用" in output.err


@pytest.mark.parametrize("arguments", [
    [], ["--operator", "tester"], ["--plan-digest", _DIGEST],
    ["--plan-digest", _DIGEST, "--operator", ""],
    ["--plan-digest", _DIGEST, "--operator", " \t\n"],
])
def test_recovery_apply_requires_digest_and_nonblank_operator(monkeypatch, capsys, arguments):
    _forbid_storage_access(monkeypatch)
    assert _run(monkeypatch, "--recover-evidence-storage", "run", "--apply", *arguments) == 2
    output = capsys.readouterr()
    assert output.out == "" and "必须同时提供 --plan-digest 和非空 --operator" in output.err


@pytest.mark.parametrize("digest", ["", "a" * 63, "a" * 65, "g" * 64, "../" + "a" * 61])
def test_recovery_cli_rejects_malformed_plan_digest_before_apply(monkeypatch, capsys, digest):
    _forbid_storage_access(monkeypatch)
    assert _run(monkeypatch, "--recover-evidence-storage", "run", "--apply", "--plan-digest", digest,
                "--operator", "tester") == 2
    output = capsys.readouterr()
    assert output.out == "" and "64 位十六进制摘要" in output.err


@pytest.mark.parametrize("recovery_id", ["", "b" * 31, "b" * 33, "z" * 32, "../" + "b" * 29])
def test_recovery_cli_rejects_malformed_recovery_id_before_inspection(monkeypatch, capsys, recovery_id):
    _forbid_storage_access(monkeypatch)
    assert _run(monkeypatch, "--recover-evidence-storage", "run", "--recovery-id", recovery_id) == 2
    output = capsys.readouterr()
    assert output.out == "" and "32 位十六进制 recovery_id" in output.err


@pytest.mark.parametrize("status,code", [
    ("planned", 0), ("no_recovery_needed", 0), ("completed", 0), ("refused", 1),
    ("busy", 8), ("stale_plan", 9), ("failed", 10),
])
@pytest.mark.parametrize("apply_args", [[], ["--apply", "--plan-digest", _DIGEST, "--operator", "tester"]])
def test_recovery_cli_preserves_result_and_exit_code(monkeypatch, capsys, status, code, apply_args):
    result = _result(status=status, exit_code=code)
    monkeypatch.setattr(cli, "plan_evidence_recovery", lambda *args, **kwargs: result)
    monkeypatch.setattr(cli, "apply_evidence_recovery", lambda *args, **kwargs: result)
    assert _run(monkeypatch, "--recover-evidence-storage", "unused", *apply_args) == code
    output = capsys.readouterr()
    assert json.loads(output.out) == result and output.err == ""
