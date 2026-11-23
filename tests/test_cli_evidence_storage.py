from __future__ import annotations

import fcntl
import json
from pathlib import Path
import sys

import pytest

from aircraft_agent.evidence.chain import EvidenceStore
from aircraft_agent.evidence.storage import STORAGE_EXIT_CODES
from aircraft_agent.interface import cli


def _new(path: Path) -> EvidenceStore:
    store = EvidenceStore.create(path)
    store.add(type="tool_call", tool_name="cli_test", arguments={}, output={"ok": True}, summary="CLI evidence")
    return store


def _files(path: Path) -> dict:
    return {str(p.relative_to(path)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in path.rglob("*") if p.is_file()}


def _run(monkeypatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["aircraft-agent", *args])
    with pytest.raises(SystemExit) as error:
        cli.main()
    return error.value.code


@pytest.fixture(autouse=True)
def _forbid_execution(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("storage checks must not configure, create, or execute an Agent run")

    for name in ("get_settings", "RunStore", "AgentRunner", "ToolExecutor", "create_batch_job", "run_batch_job"):
        monkeypatch.setattr(cli, name, fail)


def test_storage_cli_json_reads_consistent_view_without_changing_run(tmp_path, monkeypatch, capsys):
    store = _new(tmp_path)
    (tmp_path / "manifest.json").write_text("invalid unrelated metadata")
    before = _files(tmp_path)
    assert _run(monkeypatch, "--verify-evidence-storage", str(tmp_path), "--json") == 0
    output = capsys.readouterr()
    result = json.loads(output.out)
    assert result["status"] == "consistent"
    assert result["storage_protocol_version"] == 1 and result["mode"] == "jsonl_snapshot"
    assert result["comparable"] is True and result["consistent"] is True
    assert result["write_blocked"] is False and result["write_state"] == "ready"
    assert result["snapshot"]["status"] == result["log"]["status"] == "pass"
    assert result["snapshot"]["actual_chain_hash"] == result["log"]["actual_chain_hash"] == store.chain_hash()
    assert result["snapshot"]["node_count"] == result["log"]["node_count"] == 1
    assert result["scope"] and output.err == ""
    assert _files(tmp_path) == before


def test_storage_cli_human_output_separates_snapshot_and_log(tmp_path, monkeypatch, capsys):
    _new(tmp_path)
    assert _run(monkeypatch, "--verify-evidence-storage", str(tmp_path)) == 0
    output = capsys.readouterr().out
    assert "双文件内容一致" in output
    assert "快照完整性: pass" in output and "追加日志完整性: pass" in output
    assert "本次视图可比较: true" in output and "停止追加: false" in output
    assert "存储协议版本: 1" in output and "检查边界:" in output


def test_storage_cli_pending_consistent_files_never_exit_zero(tmp_path, monkeypatch, capsys):
    store = _new(tmp_path)
    (tmp_path / "evidence_pending.json").write_text('{"operation":"incomplete"}')
    before = _files(tmp_path)
    assert _run(monkeypatch, "--verify-evidence-storage", str(tmp_path), "--json") == 8
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "consistent" and result["consistent"] is True
    assert result["write_blocked"] is True and result["write_state"] == "recovery_required"
    assert _run(monkeypatch, "--verify-evidence", str(store.path), "--json") == 0
    assert json.loads(capsys.readouterr().out)["status"] == "pass"
    assert _files(tmp_path) == before


def test_snapshot_cli_still_passes_when_log_is_corrupt_but_storage_check_fails(tmp_path, monkeypatch, capsys):
    store = _new(tmp_path)
    with (tmp_path / "evidence_chain.jsonl").open("ab") as file:
        file.write(b"{half a record")
    before = _files(tmp_path)
    assert _run(monkeypatch, "--verify", str(store.path), "--json") == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "pass" and "log" not in result
    assert _run(monkeypatch, "--verify-evidence-storage", str(tmp_path), "--json") == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "log_corrupt" and result["snapshot"]["status"] == "pass"
    assert _files(tmp_path) == before


def test_storage_cli_rechecks_current_files_each_time(tmp_path, monkeypatch, capsys):
    _new(tmp_path)
    assert _run(monkeypatch, "--verify-evidence-storage", str(tmp_path), "--json") == 0
    assert json.loads(capsys.readouterr().out)["status"] == "consistent"
    (tmp_path / "evidence_chain.jsonl").unlink()
    before = _files(tmp_path)
    assert _run(monkeypatch, "--verify-evidence-storage", str(tmp_path), "--json") == 1
    assert json.loads(capsys.readouterr().out)["status"] == "missing_log"
    assert _files(tmp_path) == before


@pytest.mark.parametrize("name", ["evidence_chain.jsonl", "evidence_storage.json", "evidence_pending.json"])
def test_storage_cli_surrogate_duplicate_keys_return_safe_json_error(tmp_path, monkeypatch, capsys, name):
    _new(tmp_path)
    (tmp_path / name).write_bytes(b'{"\\ud800":1,"\\ud800":2}\n')
    before = _files(tmp_path)
    assert _run(monkeypatch, "--verify-evidence-storage", str(tmp_path), "--json") != 0
    output = capsys.readouterr()
    output.out.encode("utf-8")
    result = json.loads(output.out)
    assert result["write_blocked"] is True and result["exit_code"] != 0
    assert output.err == "" and _files(tmp_path) == before


def test_storage_cli_legacy_and_missing_run_never_create_log_or_lock(tmp_path, monkeypatch, capsys):
    modern = _new(tmp_path / "modern")
    old = tmp_path / "legacy"
    old.mkdir()
    (old / "evidence_chain.json").write_bytes(modern.path.read_bytes())
    before = _files(tmp_path)
    assert _run(monkeypatch, "--verify-evidence-storage", str(old), "--json") == 3
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "legacy_no_log" and result["snapshot"]["status"] == "pass"
    missing = tmp_path / "missing"
    assert _run(monkeypatch, "--verify-evidence-storage", str(missing), "--json") == 4
    assert json.loads(capsys.readouterr().out)["status"] == "file_not_found"
    assert not missing.exists() and _files(tmp_path) == before


def test_storage_cli_busy_is_not_a_comparable_success(tmp_path, monkeypatch, capsys):
    _new(tmp_path)
    before = _files(tmp_path)
    with (tmp_path / ".evidence.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert _run(monkeypatch, "--verify-evidence-storage", str(tmp_path), "--json") == 8
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "busy" and result["comparable"] is False
    assert result["consistent"] is False and _files(tmp_path) == before


@pytest.mark.parametrize("alias", ["--verify-evidence", "--verify"])
def test_storage_and_snapshot_cli_modes_are_mutually_exclusive(monkeypatch, capsys, alias):
    def fail(*args):
        pytest.fail("mode conflicts must be rejected before reading storage")

    monkeypatch.setattr(cli, "verify_evidence_file", fail)
    monkeypatch.setattr(cli, "check_evidence_storage", fail)
    assert _run(monkeypatch, "--verify-evidence-storage", "run", alias, "snapshot.json", "--json") == 2
    output = capsys.readouterr()
    assert output.out == "" and "not allowed with argument" in output.err


@pytest.mark.parametrize("execution_args", [
    ["--demo"], ["--batch-last-avg"], ["--batch-dir", "runs"], ["--batch-dir", ""],
    ["--max-datasets", "0"], ["--max-datasets", "1"], ["--rule", "rule.json"],
    ["--rule", ""], ["--dataset", "dataset.csv"], ["--dataset", ""],
    ["--goal", "analysis"], ["--goal", ""],
])
def test_storage_cli_rejects_every_execution_option_before_reading(monkeypatch, capsys, execution_args):
    def fail(*args):
        pytest.fail("execution conflicts must be rejected before reading storage")

    monkeypatch.setattr(cli, "check_evidence_storage", fail)
    assert _run(monkeypatch, "--verify-evidence-storage", "run", *execution_args) == 2
    output = capsys.readouterr()
    assert output.out == "" and "不能与执行参数" in output.err
    assert execution_args[0] in output.err


@pytest.mark.parametrize("status,code", list(STORAGE_EXIT_CODES.items()))
def test_storage_cli_exit_code_contract(monkeypatch, capsys, status, code):
    result = {"status": status, "exit_code": code}
    monkeypatch.setattr(cli, "check_evidence_storage", lambda path: result)
    assert _run(monkeypatch, "--verify-evidence-storage", "unused", "--json") == code
    assert json.loads(capsys.readouterr().out) == result


def test_storage_cli_uses_transaction_exit_code_over_consistent_content_status(monkeypatch, capsys):
    result = {"status": "consistent", "consistent": True, "write_blocked": True, "exit_code": 8}
    monkeypatch.setattr(cli, "check_evidence_storage", lambda path: result)
    assert _run(monkeypatch, "--verify-evidence-storage", "unused", "--json") == 8
    assert json.loads(capsys.readouterr().out) == result
