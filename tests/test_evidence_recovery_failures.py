"""Crash and IO-fault recovery checks, exclusively against pytest temp runs."""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import pytest

from aircraft_agent.evidence import recovery as r, storage as s
from aircraft_agent.evidence.chain import EvidenceStore
from aircraft_agent.evidence.storage import EvidenceStorageError
from test_evidence_recovery import _interrupted, _disk, _add

STAGES = ["directory", "intent", *["backup:" + n for n in r.PRIMARY], "backups_verified",
          "active", "resynced", "snapshot", "pending_removed", "audit", "release_audit", "released"]


def _apply(path, plan):
    return r.apply_evidence_recovery(path, plan_digest=plan["plan_digest"],
                                    recovery_id=plan["recovery_id"], operator="fault injection operator")


def _assert_preserved(path, original):
    assert (path / s.LOG_FILE).read_bytes() == original[s.LOG_FILE]
    for name in (s.PROTOCOL_FILE, "manifest.json", "metadata.json", "events.jsonl", "report.html", "report.md"):
        assert (path / name).read_bytes() == original[name]


def _resume(path, rid, original):
    before = _disk(path)
    plan = r.plan_evidence_recovery(path, recovery_id=rid)
    assert _disk(path) == before
    assert plan["status"] in {"planned", "completed"}, plan
    assert plan["recovery_id"] == rid
    result = _apply(path, plan)
    assert result["status"] == "completed", result
    _assert_preserved(path, original)
    for name, raw in original.items():
        backup = path / r.RECOVERY_DIR / rid / (name + ".original")
        if name in r.PRIMARY:
            assert backup.read_bytes() == raw
    audit = (path / r.RECOVERY_DIR / rid / "final.json").read_bytes()
    marker = json.loads((path / r.RECOVERY_FILE).read_bytes())
    assert marker["phase"] == "released" and marker["audit_sha256"] == hashlib.sha256(audit).hexdigest()
    assert s.check_evidence_storage(path)["write_state"] == "ready"
    fresh = EvidenceStore(path)
    before_tail = list(fresh.tail_node_ids)
    count = len(fresh.nodes)
    node = _add(fresh, "ordinary append after resumed recovery")
    assert node.parent_ids == before_tail and len(fresh.nodes) == count + 1
    assert s.check_evidence_storage(path)["write_state"] == "ready"


@pytest.mark.parametrize("case", ["A", "B_behind"])
@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt, SystemExit])
def test_every_recovery_stage_failure_stays_blocked_and_resumes(tmp_path, monkeypatch, case, stage, error_type):
    _interrupted(tmp_path, monkeypatch, case=case)
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    plan = r.plan_evidence_recovery(tmp_path)
    with monkeypatch.context() as fault:
        def stop(at):
            if at == stage:
                raise error_type("stage interrupted: " + stage)
        fault.setattr(r, "_checkpoint", stop)
        if issubclass(error_type, Exception):
            outcome = _apply(tmp_path, plan)
            assert outcome["status"] == "failed", outcome
        else:
            with pytest.raises(error_type):
                _apply(tmp_path, plan)
    _assert_preserved(tmp_path, original)
    if STAGES.index(stage) <= STAGES.index("backups_verified"):
        assert (tmp_path / s.SNAPSHOT_FILE).read_bytes() == original[s.SNAPSHOT_FILE]
        assert (tmp_path / s.PENDING_FILE).read_bytes() == original[s.PENDING_FILE]
        assert not (tmp_path / r.RECOVERY_FILE).exists()
    assert s.check_evidence_storage(tmp_path)["write_blocked"]
    with pytest.raises(EvidenceStorageError):
        EvidenceStore(tmp_path)
    before_retry = _disk(tmp_path)
    stale = _apply(tmp_path, plan)
    assert stale["status"] == "stale_plan", stale
    assert _disk(tmp_path) == before_retry
    _resume(tmp_path, plan["recovery_id"], original)


@pytest.mark.parametrize("target", ["intent.json", s.LOG_FILE + ".original", s.SNAPSHOT_FILE, "final.json", r.RECOVERY_FILE])
@pytest.mark.parametrize("when", ["before", "after", "silent_short"])
def test_atomic_publication_faults_never_lose_originals(tmp_path, monkeypatch, target, when):
    _interrupted(tmp_path, monkeypatch, case="B_behind")
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    plan = r.plan_evidence_recovery(tmp_path)
    fired = False
    with monkeypatch.context() as fault:
        atomic = r.atomic_write_bytes
        def broken(path, payload):
            nonlocal fired
            if path.name == target and not fired:
                fired = True
                if when == "before":
                    raise OSError("before atomic write")
                atomic(path, payload if when == "after" else payload[:3])
                if when == "after":
                    raise OSError("after atomic replace")
                return
            return atomic(path, payload)
        fault.setattr(r, "atomic_write_bytes", broken)
        outcome = _apply(tmp_path, plan)
    assert fired and outcome["status"] == "failed", outcome
    _assert_preserved(tmp_path, original)
    assert s.check_evidence_storage(tmp_path)["write_blocked"]
    if when == "silent_short" and target in {"intent.json", s.LOG_FILE + ".original", s.SNAPSHOT_FILE, "final.json"}:
        before = _disk(tmp_path)
        refused = r.plan_evidence_recovery(tmp_path, recovery_id=plan["recovery_id"])
        assert refused["status"] == "refused", refused
        assert _disk(tmp_path) == before
    else:
        _resume(tmp_path, plan["recovery_id"], original)


@pytest.mark.parametrize("target", [s.LOG_FILE + ".original", s.LOG_FILE, "final.json"])
def test_file_sync_failure_stops_and_retry_resyncs(tmp_path, monkeypatch, target):
    _interrupted(tmp_path, monkeypatch, case="B_behind")
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    plan = r.plan_evidence_recovery(tmp_path)
    real = r._sync_file
    with monkeypatch.context() as fault:
        def fail(path):
            if path.name == target:
                raise OSError("file fsync failed")
            return real(path)
        fault.setattr(r, "_sync_file", fail)
        assert _apply(tmp_path, plan)["status"] == "failed"
    assert s.check_evidence_storage(tmp_path)["write_blocked"]
    _resume(tmp_path, plan["recovery_id"], original)


def test_pending_unlink_failure_then_retry(tmp_path, monkeypatch):
    _interrupted(tmp_path, monkeypatch, case="B_behind")
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    plan = r.plan_evidence_recovery(tmp_path)
    unlink = Path.unlink
    with monkeypatch.context() as fault:
        def fail(path, *args, **kwargs):
            if path.name == s.PENDING_FILE:
                raise OSError("pending unlink failed")
            return unlink(path, *args, **kwargs)
        fault.setattr(Path, "unlink", fail)
        assert _apply(tmp_path, plan)["status"] == "failed"
    assert s.check_evidence_storage(tmp_path)["write_blocked"]
    _resume(tmp_path, plan["recovery_id"], original)


@pytest.mark.parametrize("failure_audit_saved", [True, False])
def test_release_sync_and_stop_marker_persistence_failure_requires_manual_isolation(tmp_path, monkeypatch, failure_audit_saved):
    _interrupted(tmp_path, monkeypatch)
    plan = r.plan_evidence_recovery(tmp_path)
    real = r._publish
    released = False
    with monkeypatch.context() as fault:
        def fail(path, payload):
            nonlocal released
            if released and not failure_audit_saved:
                raise OSError("persistent medium failure prevents every further publication")
            if path.name == r.RECOVERY_FILE:
                if released:
                    raise OSError("persistent medium failure cannot restore active")
                if json.loads(payload)["phase"] == "released":
                    real(path, payload)
                    released = True
                    raise OSError("release directory fsync failed")
            return real(path, payload)
        fault.setattr(r, "_publish", fail)
        result = _apply(tmp_path, plan)
    assert result["status"] == "failed" and result["manual_isolation_required"]
    assert "人工隔离" in result["reason"]
    # Honest boundary: persistent failure may leave visible released marker.
    assert json.loads((tmp_path / r.RECOVERY_FILE).read_bytes())["phase"] == "released"
    # If the failure audit could still be saved, that explicit quarantine
    # decision itself prevents restart from overlooking the failed marker.
    assert s.check_evidence_storage(tmp_path)["write_blocked"] is failure_audit_saved
    status = r.plan_evidence_recovery(tmp_path, recovery_id=plan["recovery_id"])["status"]
    assert status == ("refused" if failure_audit_saved else "completed")


def _crash_apply(path, plan, stage):
    def die(at):
        if at == stage:
            os._exit(73)
    r._checkpoint = die
    _apply(Path(path), plan)
    os._exit(74)


@pytest.mark.parametrize("stage", ["directory", "intent", "active", "snapshot", "pending_removed", "audit", "released"])
def test_process_death_preserves_recognizable_resume_state(tmp_path, monkeypatch, stage):
    _interrupted(tmp_path, monkeypatch, case="B_behind")
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    plan = r.plan_evidence_recovery(tmp_path)
    context = multiprocessing.get_context("fork")
    process = context.Process(target=_crash_apply, args=(str(tmp_path), plan, stage))
    process.start()
    process.join(10)
    assert not process.is_alive() and process.exitcode == 73
    assert s.check_evidence_storage(tmp_path)["write_blocked"] == (stage != "released")
    _resume(tmp_path, plan["recovery_id"], original)


def test_every_strict_directory_sync_failure_can_be_rechecked(tmp_path, monkeypatch):
    probe = tmp_path / "probe"
    _interrupted(probe, monkeypatch, case="B_behind")
    original_sync = s._sync_directory
    calls = []
    with monkeypatch.context() as count_patch:
        def count(path):
            calls.append(path)
            return original_sync(path)
        count_patch.setattr(s, "_sync_directory", count)
        assert _apply(probe, r.plan_evidence_recovery(probe))["status"] == "completed"
    # Visit each actual strict sync call, including backup directories, pending
    # unlink, final audit and the last release publication. Fail once; retries
    # must explicitly re-sync every visible artifact instead of trusting labels.
    for failure_index in range(len(calls)):
        path = tmp_path / str(failure_index)
        _interrupted(path, monkeypatch, case="B_behind")
        original = {p.name: p.read_bytes() for p in path.iterdir() if p.is_file()}
        plan = r.plan_evidence_recovery(path)
        index = 0
        with monkeypatch.context() as fault:
            def fail(selected):
                nonlocal index
                current = index
                index += 1
                if current == failure_index:
                    raise OSError("strict directory fsync interrupted")
                return original_sync(selected)
            fault.setattr(s, "_sync_directory", fail)
            result = _apply(path, plan)
        assert result["status"] == "failed", (failure_index, result)
        assert s.check_evidence_storage(path)["write_blocked"]
        _resume(path, plan["recovery_id"], original)


def test_resume_after_final_audit_records_new_operator_separately(tmp_path, monkeypatch):
    _interrupted(tmp_path, monkeypatch, case="B_behind")
    first = r.plan_evidence_recovery(tmp_path)
    with monkeypatch.context() as fault:
        def stop(stage):
            if stage == "audit":
                raise OSError("after original operator final audit")
        fault.setattr(r, "_checkpoint", stop)
        assert _apply(tmp_path, first)["status"] == "failed"
    folder = tmp_path / r.RECOVERY_DIR / first["recovery_id"]
    final_bytes = (folder / "final.json").read_bytes()
    failures = list(folder.glob("failure-*.json"))
    assert len(failures) == 1
    failure = json.loads(failures[0].read_bytes())
    assert failure["result"] == "failed" and failure["after"]["log_record_count"] == 2
    second = r.plan_evidence_recovery(tmp_path, recovery_id=first["recovery_id"])
    result = r.apply_evidence_recovery(tmp_path, plan_digest=second["plan_digest"],
                                       recovery_id=second["recovery_id"], operator="different local operator")
    assert result["status"] == "completed"
    assert (folder / "final.json").read_bytes() == final_bytes
    attempt = result["execution_audit"]
    assert attempt["operator_declaration"] == "different local operator"
    assert attempt["execution_plan_digest"] == second["plan_digest"]
    assert attempt["result"] == "release_prepared" and attempt["identity_authenticated"] is False
    assert any(json.loads(p.read_bytes()) == attempt for p in folder.glob("release-*.json"))
