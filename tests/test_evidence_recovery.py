"""Real evidence recovery checks using interrupted ordinary append transactions."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path

import pytest

from aircraft_agent.evidence.chain import EvidenceStore, compute_chain_hash, compute_node_hash
from aircraft_agent.evidence import recovery, storage
from aircraft_agent.evidence.storage import EvidenceStorageError, check_evidence_storage


def _add(store: EvidenceStore, summary="recovery integration", *, advance_tail=True):
    return store.add(type="tool_call", tool_name="recovery_test", arguments={"value": summary},
                     output={"ok": True}, summary=summary, advance_tail=advance_tail)


def _disk(path: Path) -> dict:
    """Entry set, raw bytes, and mtimes; access times may change on a read."""
    entries = {str(item.relative_to(path)): ("directory" if item.is_dir() else item.read_bytes(),
                                            item.stat().st_mtime_ns)
               for item in path.rglob("*")}
    if path.exists():
        entries["."] = ("directory", path.stat().st_mtime_ns)
    return entries


def _write(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _interrupted(path: Path, monkeypatch, *, case="A", advance_tail=True, seed=True):
    store = EvidenceStore.create(path)
    if seed:
        _add(store, "original prefix")
    old_instance = EvidenceStore(path)
    before = {name: (path / name).read_bytes() for name in
              (storage.SNAPSHOT_FILE, storage.LOG_FILE, storage.PROTOCOL_FILE)}
    for name in ("manifest.json", "metadata.json", "events.jsonl", "report.html", "report.md"):
        (path / name).write_bytes(f"untouched historical {name}".encode())
    with monkeypatch.context() as fault:
        if case == "A":
            def fail_write(*args, **kwargs):
                raise OSError("injected before first append byte")
            fault.setattr(storage, "_write_record", fail_write)
        else:
            original_write = storage.write_json
            def fail_snapshot(target, value):
                if target.name == storage.SNAPSHOT_FILE:
                    if case == "B_equal":
                        original_write(target, value)
                    raise OSError("injected snapshot publication interruption")
                return original_write(target, value)
            fault.setattr(storage, "write_json", fail_snapshot)
        with pytest.raises(EvidenceStorageError):
            _add(store, "interrupted candidate", advance_tail=advance_tail)
    assert (path / storage.PENDING_FILE).is_file()
    assert check_evidence_storage(path)["write_blocked"] is True
    return store, old_instance, before


def _plan(path: Path, *, recovery_id=None):
    before = _disk(path)
    plan = recovery.plan_evidence_recovery(path, recovery_id=recovery_id)
    assert _disk(path) == before, "preflight must preserve every byte, mtime, and entry"
    return plan


def _apply(path: Path, plan: dict):
    return recovery.apply_evidence_recovery(path, plan_digest=plan["plan_digest"],
                                            recovery_id=plan["recovery_id"], operator="local test declaration")


def _assert_refused_read_only(path: Path) -> dict:
    plan = _plan(path)
    assert plan["status"] == "refused" and plan["exit_code"] == 8, plan
    assert plan["reason"] and plan["scope"] and plan["manual_materials"]
    before = _disk(path)
    outcome = recovery.apply_evidence_recovery(path, plan_digest=plan.get("plan_digest") or "0" * 64,
                                               operator="refused-state test")
    assert outcome["status"] in {"refused", "stale_plan"} and outcome["exit_code"] == 8, outcome
    assert _disk(path) == before
    return plan


def _assert_original_archive_and_final_audit(path: Path, plan: dict, original_disk: dict):
    folder = path / "evidence_recoveries" / plan["recovery_id"]
    intent = json.loads((folder / "intent.json").read_bytes())
    audit_raw = (folder / "final.json").read_bytes()
    audit = json.loads(audit_raw)
    for name, fingerprint in plan["before"]["files"].items():
        backup = folder / (name + ".original")
        if fingerprint["exists"]:
            assert backup.read_bytes() == original_disk[name][0]
            assert hashlib.sha256(backup.read_bytes()).hexdigest() == fingerprint["sha256"]
            assert backup.stat().st_size == fingerprint["size"]
        else:
            assert not backup.exists()
    for record in (intent, audit):
        assert record["recovery_id"] == plan["recovery_id"]
        assert record["plan_digest"] == plan["plan_digest"]
        assert record["action"] == plan["action"] and record["reason"]
        assert record["operator_declaration"] == "local test declaration"
        assert record["identity_authenticated"] is record["time_trusted"] is False
        assert datetime.fromisoformat(record["local_time"]).tzinfo is not None
        assert record["before"] == plan["before"]
    assert audit["result"] == "finalized"
    assert audit["historical_fsync_proven"] is False and audit["log_resynced_this_recovery"] is True
    assert audit["after"]["files"][storage.LOG_FILE] == plan["before"]["files"][storage.LOG_FILE]
    assert audit["after"]["log_record_count"] == plan["before"]["log_record_count"]
    assert audit["after"]["snapshot_node_count"] == audit["after"]["log_record_count"]
    assert audit["after"]["tail_node_ids"] == plan["before"]["tail_node_ids"]
    guard = json.loads((path / "evidence_recovery.json").read_bytes())
    assert guard["phase"] == "released" and guard["recovery_id"] == plan["recovery_id"]
    assert guard["audit_sha256"] == hashlib.sha256(audit_raw).hexdigest()


@pytest.mark.parametrize("seed", [False, True])
def test_recovery_a_cancels_only_unappended_node_and_invalidates_old_instances(tmp_path, monkeypatch, seed):
    failed, old, original = _interrupted(tmp_path, monkeypatch, seed=seed)
    pending = json.loads((tmp_path / storage.PENDING_FILE).read_bytes())
    before_apply = _disk(tmp_path)
    plan = _plan(tmp_path)
    assert plan["status"] == "planned" and plan["exit_code"] == 0
    assert plan["action"] == "cancel_append" and plan["before"]
    assert len(plan["plan_digest"]) == 64 and len(plan["recovery_id"]) == 32
    assert plan == _plan(tmp_path), "unchanged preflight must produce a repeatable bound plan"
    result = _apply(tmp_path, plan)
    assert result["status"] == "completed" and result["exit_code"] == 0, result
    assert (tmp_path / storage.LOG_FILE).read_bytes() == original[storage.LOG_FILE]
    assert (tmp_path / storage.SNAPSHOT_FILE).read_bytes() == original[storage.SNAPSHOT_FILE]
    assert not (tmp_path / storage.PENDING_FILE).exists()
    _assert_original_archive_and_final_audit(tmp_path, plan, before_apply)
    for name in ("manifest.json", "metadata.json", "events.jsonl", "report.html", "report.md"):
        assert _disk(tmp_path)[name] == before_apply[name]
    ready = check_evidence_storage(tmp_path)
    assert ready["write_state"] == "ready" and ready["write_blocked"] is False
    for previous in (failed, old):
        unchanged = _disk(tmp_path)
        with pytest.raises(EvidenceStorageError):
            _add(previous, "must not release old instance")
        assert _disk(tmp_path) == unchanged
    fresh = EvidenceStore(tmp_path)
    assert len(fresh.nodes) == int(seed)
    assert pending["record"]["node"]["node_id"] not in [node.node_id for node in fresh.nodes]
    assert fresh.tail_node_ids == ([fresh.nodes[-1].node_id] if seed else [])
    new_node = _add(fresh, "ordinary append after recovery")
    assert len(fresh.nodes) == int(seed) + 1 and fresh.tail_node_ids == [new_node.node_id]
    assert check_evidence_storage(tmp_path)["write_state"] == "ready"


@pytest.mark.parametrize("case", ["B_behind", "B_equal"])
@pytest.mark.parametrize("advance_tail", [False, True])
def test_recovery_b_publishes_complete_visible_record_and_keeps_log_bytes(tmp_path, monkeypatch, case, advance_tail):
    _, _, original = _interrupted(tmp_path, monkeypatch, case=case, advance_tail=advance_tail)
    pending = json.loads((tmp_path / storage.PENDING_FILE).read_bytes())
    log_before = (tmp_path / storage.LOG_FILE).read_bytes()
    before_apply = _disk(tmp_path)
    assert len(log_before.splitlines()) == 2
    plan = _plan(tmp_path)
    assert plan["status"] == "planned" and plan["action"] == "complete_append", plan
    outcome = _apply(tmp_path, plan)
    assert outcome["status"] == "completed", outcome
    assert (tmp_path / storage.LOG_FILE).read_bytes() == log_before
    assert (tmp_path / storage.PROTOCOL_FILE).read_bytes() == original[storage.PROTOCOL_FILE]
    assert not (tmp_path / storage.PENDING_FILE).exists()
    _assert_original_archive_and_final_audit(tmp_path, plan, before_apply)
    fresh = EvidenceStore(tmp_path)
    assert fresh.to_list()[-1] == pending["record"]["node"]
    assert len(fresh.nodes) == 2 and fresh.tail_node_ids == pending["record"]["tail_node_ids"]
    assert check_evidence_storage(tmp_path)["write_state"] == "ready"
    appended = _add(fresh, "normal append after forward completion")
    assert appended.parent_ids == pending["record"]["tail_node_ids"]
    assert len(fresh.nodes) == 3 and check_evidence_storage(tmp_path)["write_state"] == "ready"


def test_recovery_complete_visible_record_with_unknown_original_fsync_is_resynced(tmp_path, monkeypatch):
    store = EvidenceStore.create(tmp_path)
    _add(store, "prefix")
    with monkeypatch.context() as fault:
        def interrupted_fsync(log):
            raise OSError("original append durability unknown")
        fault.setattr(storage, "_fsync_log", interrupted_fsync)
        with pytest.raises(EvidenceStorageError) as error:
            _add(store, "visible but fsync failed")
        assert error.value.state == "uncertain"
    before = (tmp_path / storage.LOG_FILE).read_bytes()
    plan = _plan(tmp_path)
    assert plan["action"] == "complete_append"
    result = _apply(tmp_path, plan)
    assert result["status"] == "completed", result
    assert (tmp_path / storage.LOG_FILE).read_bytes() == before
    assert len(EvidenceStore(tmp_path).nodes) == 2


@pytest.mark.parametrize("case", ["A", "B_behind"])
def test_completed_recovery_id_retry_never_replays_or_rolls_back_later_append(tmp_path, monkeypatch, case):
    _interrupted(tmp_path, monkeypatch, case=case)
    plan = _plan(tmp_path)
    assert _apply(tmp_path, plan)["status"] == "completed"
    fresh = EvidenceStore(tmp_path)
    _add(fresh, "later ordinary business evidence")
    before = _disk(tmp_path)
    retry = _apply(tmp_path, plan)
    assert retry["status"] == "stale_plan", retry
    assert _disk(tmp_path) == before
    historical = _plan(tmp_path, recovery_id=plan["recovery_id"])
    assert historical["status"] == "completed" and historical["recovery_id"] == plan["recovery_id"]
    assert historical["original_plan_digest"] == plan["plan_digest"]
    retry = _apply(tmp_path, historical)
    assert retry["status"] == "completed" and retry["recovery_id"] == plan["recovery_id"], retry
    assert _disk(tmp_path) == before
    assert _plan(tmp_path)["status"] == "no_recovery_needed"
    assert len(EvidenceStore(tmp_path).nodes) == (3 if case == "B_behind" else 2)


def test_healthy_preflight_returns_no_recovery_without_creating_materials(tmp_path):
    store = EvidenceStore.create(tmp_path)
    _add(store)
    plan = _plan(tmp_path)
    assert plan["status"] == "no_recovery_needed" and plan["exit_code"] == 0
    assert not (tmp_path / "evidence_recoveries").exists()
    assert not (tmp_path / "evidence_recovery.json").exists()


@pytest.mark.parametrize("case", ["A", "B_behind"])
def test_initial_apply_can_derive_the_preflight_id_when_id_option_is_omitted(tmp_path, monkeypatch, case):
    _interrupted(tmp_path, monkeypatch, case=case)
    plan = _plan(tmp_path)
    result = recovery.apply_evidence_recovery(tmp_path, plan_digest=plan["plan_digest"], operator="test operator")
    assert result["status"] == "completed" and result["recovery_id"] == plan["recovery_id"]
    assert check_evidence_storage(tmp_path)["write_state"] == "ready"


@pytest.mark.parametrize("field", ["storage_protocol_version", "mode", "operation", "committed_count", "previous_chain_hash", "record"])
def test_recovery_rejects_each_missing_pending_field(tmp_path, monkeypatch, field):
    _interrupted(tmp_path, monkeypatch)
    path = tmp_path / storage.PENDING_FILE
    pending = json.loads(path.read_bytes())
    del pending[field]
    _write(path, pending)
    _assert_refused_read_only(tmp_path)


@pytest.mark.parametrize("field,value", [
    ("extra", True), ("storage_protocol_version", True), ("storage_protocol_version", "1"),
    ("storage_protocol_version", 2), ("mode", "legacy_snapshot"), ("operation", "initialize"),
    ("operation", "unknown"), ("committed_count", True), ("committed_count", -1),
    ("committed_count", "1"), ("committed_count", 1.0), ("committed_count", 2),
    ("previous_chain_hash", "0" * 64), ("previous_chain_hash", None),
    ("record", None), ("record", []),
])
def test_recovery_rejects_pending_extra_fields_types_and_intent_values(tmp_path, monkeypatch, field, value):
    _interrupted(tmp_path, monkeypatch)
    path = tmp_path / storage.PENDING_FILE
    pending = json.loads(path.read_bytes())
    pending[field] = value
    _write(path, pending)
    _assert_refused_read_only(tmp_path)


@pytest.mark.parametrize("payload", [
    b"{broken", b"[]", b"null", b'{"operation":"append","operation":"append"}',
    b'{"\\ud800":1,"\\ud800":2}',
])
def test_recovery_rejects_corrupt_pending_and_utf8_diagnostics_are_safe(tmp_path, monkeypatch, payload):
    _interrupted(tmp_path, monkeypatch)
    (tmp_path / storage.PENDING_FILE).write_bytes(payload)
    result = _assert_refused_read_only(tmp_path)
    json.dumps(result, ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize("mutation", ["extra", "missing", "sequence_bool", "sequence_wrong", "protocol_bool", "tail", "node_extra", "node_missing", "node_hash", "parent"])
def test_recovery_rejects_illegal_pending_record_in_case_a(tmp_path, monkeypatch, mutation):
    _interrupted(tmp_path, monkeypatch)
    path = tmp_path / storage.PENDING_FILE
    pending = json.loads(path.read_bytes())
    record = pending["record"]
    if mutation == "extra":
        record["extra"] = True
    elif mutation == "missing":
        del record["tail_node_ids"]
    elif mutation == "sequence_bool":
        record["sequence"] = True
    elif mutation == "sequence_wrong":
        record["sequence"] += 1
    elif mutation == "protocol_bool":
        record["storage_protocol_version"] = True
    elif mutation == "tail":
        record["tail_node_ids"] = ["unknown-tail"]
    elif mutation == "node_extra":
        record["node"]["extra"] = True
    elif mutation == "node_missing":
        del record["node"]["model_response_id"]
    elif mutation == "node_hash":
        record["node"]["node_hash"] = "0" * 64
    else:
        record["node"]["parent_ids"] = ["missing-parent"]
        record["node"]["parent_hashes"] = ["0" * 64]
        record["node"]["node_hash"] = compute_node_hash(record["node"])
    _write(path, pending)
    _assert_refused_read_only(tmp_path)


@pytest.mark.parametrize("mutation", ["halfline", "missing_newline", "middle_corrupt", "record_illegal", "snapshot_ahead", "diverged", "snapshot_corrupt", "intent_mismatch", "extra_log_record"])
def test_recovery_rejects_corrupt_advanced_divergent_and_mismatched_files(tmp_path, monkeypatch, mutation):
    _interrupted(tmp_path, monkeypatch, case="A" if mutation == "snapshot_ahead" else "B_behind")
    log_path = tmp_path / storage.LOG_FILE
    snapshot_path = tmp_path / storage.SNAPSHOT_FILE
    pending_path = tmp_path / storage.PENDING_FILE
    pending = json.loads(pending_path.read_bytes())
    lines = log_path.read_bytes().splitlines(keepends=True)
    if mutation == "halfline":
        log_path.write_bytes(log_path.read_bytes() + b'{"incomplete":')
    elif mutation == "missing_newline":
        log_path.write_bytes(log_path.read_bytes().rstrip(b"\n"))
    elif mutation == "middle_corrupt":
        log_path.write_bytes(b"{corrupt middle}\n" + b"".join(lines[1:]))
    elif mutation == "record_illegal":
        record = json.loads(lines[-1])
        record["sequence"] = True
        log_path.write_bytes(b"".join(lines[:-1]) + json.dumps(record).encode() + b"\n")
    elif mutation == "snapshot_ahead":
        snapshot = json.loads(snapshot_path.read_bytes())
        snapshot["nodes"].append(pending["record"]["node"])
        snapshot["chain_hash"] = compute_chain_hash(snapshot["nodes"])
        _write(snapshot_path, snapshot)
    elif mutation == "diverged":
        snapshot = json.loads(snapshot_path.read_bytes())
        snapshot["nodes"][0]["summary"] = "valid alternative fork"
        snapshot["nodes"][0]["node_hash"] = compute_node_hash(snapshot["nodes"][0])
        snapshot["chain_hash"] = compute_chain_hash(snapshot["nodes"])
        _write(snapshot_path, snapshot)
    elif mutation == "snapshot_corrupt":
        snapshot_path.write_bytes(b"{bad snapshot")
    elif mutation == "intent_mismatch":
        pending["record"]["node"]["summary"] = "different valid intended node"
        pending["record"]["node"]["node_hash"] = compute_node_hash(pending["record"]["node"])
        _write(pending_path, pending)
    else:
        extra = deepcopy(pending["record"])
        extra["sequence"] += 1
        extra["node"]["node_id"] = "unexpected-additional-node"
        extra["node"]["node_hash"] = compute_node_hash(extra["node"])
        extra["tail_node_ids"] = [extra["node"]["node_id"]]
        log_path.write_bytes(log_path.read_bytes() + json.dumps(extra).encode() + b"\n")
    _assert_refused_read_only(tmp_path)


@pytest.mark.parametrize("name", [storage.SNAPSHOT_FILE, storage.LOG_FILE, storage.PROTOCOL_FILE, storage.PENDING_FILE, storage.LOCK_FILE])
def test_recovery_refuses_required_missing_file_without_creating_it(tmp_path, monkeypatch, name):
    _interrupted(tmp_path, monkeypatch, case="B_behind")
    (tmp_path / name).unlink()
    _assert_refused_read_only(tmp_path)
    assert not (tmp_path / name).exists()


@pytest.mark.parametrize("case", ["unknown_protocol", "legacy", "partial_initialize", "anomaly_without_pending", "missing_run"])
def test_recovery_refuses_unknown_legacy_init_and_unmarked_anomalies(tmp_path, monkeypatch, case):
    run_dir = tmp_path / "run"
    if case == "missing_run":
        _assert_refused_read_only(run_dir)
        assert not run_dir.exists()
        return
    _interrupted(run_dir, monkeypatch, case="B_behind")
    if case == "unknown_protocol":
        _write(run_dir / storage.PROTOCOL_FILE, {**storage.PROTOCOL, "storage_protocol_version": 99})
    elif case == "legacy":
        for name in (storage.PROTOCOL_FILE, storage.LOG_FILE, storage.PENDING_FILE, storage.LOCK_FILE):
            (run_dir / name).unlink()
    elif case == "partial_initialize":
        _write(run_dir / storage.PENDING_FILE, {**storage.PROTOCOL, "operation": "initialize", "committed_count": 0})
        (run_dir / storage.SNAPSHOT_FILE).unlink()
    else:
        (run_dir / storage.PENDING_FILE).unlink()
    _assert_refused_read_only(run_dir)


@pytest.mark.parametrize("name", [storage.SNAPSHOT_FILE, storage.LOG_FILE, storage.PROTOCOL_FILE, storage.PENDING_FILE])
def test_recovery_plan_binds_raw_bytes_even_when_json_semantics_are_unchanged(tmp_path, monkeypatch, name):
    _interrupted(tmp_path, monkeypatch)
    plan = _plan(tmp_path)
    path = tmp_path / name
    original = path.read_bytes()
    if name == storage.LOG_FILE:
        lines = original.splitlines()
        path.write_bytes(b"".join(b" " + line + b"\n" for line in lines))
    else:
        path.write_bytes(b" \n" + original)
    current = _disk(tmp_path)
    outcome = _apply(tmp_path, plan)
    assert outcome["status"] in {"stale_plan", "refused"} and outcome["exit_code"] == 8, outcome
    assert _disk(tmp_path) == current
    next_plan = _plan(tmp_path)
    assert next_plan["status"] == "planned" and next_plan["plan_digest"] != plan["plan_digest"]


def test_recovery_plan_binds_permanent_lock_inode(tmp_path, monkeypatch):
    _interrupted(tmp_path, monkeypatch)
    plan = _plan(tmp_path)
    path = tmp_path / storage.LOCK_FILE
    replacement = tmp_path / "replacement-lock"
    replacement.write_bytes(path.read_bytes())
    replacement.replace(path)
    before = _disk(tmp_path)
    outcome = _apply(tmp_path, plan)
    assert outcome["status"] in {"stale_plan", "refused"}, outcome
    assert _disk(tmp_path) == before


def test_recovery_plan_is_bound_to_run_identity_even_for_exact_copies(tmp_path, monkeypatch):
    import shutil
    original = tmp_path / "original"
    clone = tmp_path / "clone"
    _interrupted(original, monkeypatch)
    plan = _plan(original)
    shutil.copytree(original, clone)
    before = _disk(clone)
    outcome = _apply(clone, plan)
    assert outcome["status"] in {"stale_plan", "refused"}, outcome
    assert _disk(clone) == before


def test_recovery_plan_and_apply_refuse_busy_exclusive_lock(tmp_path, monkeypatch):
    _interrupted(tmp_path, monkeypatch)
    plan = _plan(tmp_path)
    before = _disk(tmp_path)
    with (tmp_path / storage.LOCK_FILE).open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inspected = recovery.plan_evidence_recovery(tmp_path)
        applied = _apply(tmp_path, plan)
    assert inspected["status"] == applied["status"] == "busy"
    assert inspected["exit_code"] == applied["exit_code"] == 8
    assert _disk(tmp_path) == before
