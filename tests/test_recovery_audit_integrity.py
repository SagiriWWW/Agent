"""Recovery archives remain part of the normal writer's fail-closed gate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from aircraft_agent.evidence import recovery, storage
from aircraft_agent.evidence.chain import EvidenceStore
from aircraft_agent.evidence.storage import EvidenceStorageError


def _add(store):
    return store.add(type="tool_call", tool_name="audit_integrity_test", arguments={},
                     output={}, summary="temporary recovery audit test")


def _interrupt(run: Path, monkeypatch, *, forward=False):
    store = EvidenceStore(run)
    with monkeypatch.context() as fault:
        if forward:
            original = storage.write_json
            def interrupted_snapshot(path, value):
                if path.name == storage.SNAPSHOT_FILE:
                    raise OSError("snapshot interruption")
                return original(path, value)
            fault.setattr(storage, "write_json", interrupted_snapshot)
        else:
            def interrupted_append(*args):
                raise OSError("append interruption")
            fault.setattr(storage, "_write_record", interrupted_append)
        with pytest.raises(EvidenceStorageError):
            _add(store)
    return recovery.plan_evidence_recovery(run)


def _apply(run: Path, plan):
    return recovery.apply_evidence_recovery(run, plan_digest=plan["plan_digest"],
                                            recovery_id=plan["recovery_id"], operator="local test")


def _recover(run: Path, monkeypatch, *, forward=False):
    plan = _interrupt(run, monkeypatch, forward=forward)
    assert plan["status"] == "planned", plan
    result = _apply(run, plan)
    assert result["status"] == "completed", result
    assert storage.check_evidence_storage(run)["write_state"] == "ready"
    return plan, run / recovery.RECOVERY_DIR / plan["recovery_id"]


@pytest.fixture
def recovered(tmp_path, monkeypatch):
    store = EvidenceStore.create(tmp_path)
    _add(store)
    (tmp_path / "manifest.json").write_bytes(b'{"run_id":"temporary-audit-test"}')
    plan, archive = _recover(tmp_path, monkeypatch)
    return tmp_path, plan, archive


def _disk(run):
    return {str(p.relative_to(run)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in run.rglob("*") if p.is_file()}


def _blocked_without_mutation(run):
    before = _disk(run)
    result = storage.check_evidence_storage(run)
    assert result["write_state"] == "recovery_required", result
    assert result["write_blocked"] is True
    with pytest.raises(EvidenceStorageError):
        EvidenceStore(run)
    assert _disk(run) == before


@pytest.mark.parametrize("name", ["intent.json", "final.json", *[
    name + ".original" for name in (storage.PROTOCOL_FILE, storage.LOG_FILE,
                                   storage.SNAPSHOT_FILE, storage.PENDING_FILE,
                                   storage.LOCK_FILE, "manifest.json")]])
@pytest.mark.parametrize("damage", ["delete", "corrupt"])
def test_missing_or_corrupt_recovery_material_blocks_normal_writers(recovered, name, damage):
    run, _, archive = recovered
    target = archive / name
    if damage == "delete":
        target.unlink()
    else:
        target.write_bytes(target.read_bytes() + b" altered")
    _blocked_without_mutation(run)


@pytest.mark.parametrize("mutation", ["extra", "version_bool", "operator", "naive_time", "authenticated",
                                      "trusted_time", "not_resynced", "historical_proven", "before_count",
                                      "after_tail", "intent_hash", "plan_digest", "execution_digest", "reason"])
def test_audit_semantics_are_validated_even_with_matching_release_hash(recovered, mutation):
    run, _, archive = recovered
    path = archive / "final.json"
    audit = json.loads(path.read_bytes())
    if mutation == "extra":
        audit["extra"] = True
    elif mutation == "version_bool":
        audit["recovery_protocol_version"] = True
    elif mutation == "operator":
        audit["operator_declaration"] = " "
    elif mutation == "naive_time":
        audit["local_time"] = "2026-09-05T10:20:30"
    elif mutation == "authenticated":
        audit["identity_authenticated"] = True
    elif mutation == "trusted_time":
        audit["time_trusted"] = True
    elif mutation == "not_resynced":
        audit["log_resynced_this_recovery"] = False
    elif mutation == "historical_proven":
        audit["historical_fsync_proven"] = True
    elif mutation == "before_count":
        audit["before"]["log_record_count"] = True
    elif mutation == "after_tail":
        audit["after"]["tail_node_ids"] = []
    elif mutation == "intent_hash":
        audit["intent_sha256"] = "0" * 64
    elif mutation == "plan_digest":
        audit["plan_digest"] = "0" * 64
    elif mutation == "execution_digest":
        audit["execution_plan_digest"] = "invalid"
    else:
        audit["reason"] = "unrelated decision"
    raw = json.dumps(audit).encode()
    path.write_bytes(raw)
    guard_path = run / recovery.RECOVERY_FILE
    guard = json.loads(guard_path.read_bytes())
    guard["audit_sha256"] = hashlib.sha256(raw).hexdigest()
    guard_path.write_text(json.dumps(guard))
    _blocked_without_mutation(run)


def test_backup_for_originally_absent_file_blocks_normal_writers(recovered):
    run, _, archive = recovered
    (archive / (recovery.RECOVERY_FILE + ".original")).write_bytes(b"invented original")
    _blocked_without_mutation(run)


@pytest.mark.parametrize("older_damage", ["intent", "backup", "final", "previous_guard"])
def test_all_completed_recoveries_are_linked_and_preserved(recovered, monkeypatch, older_damage):
    run, first, old_archive = recovered
    _add(EvidenceStore(run))
    second, new_archive = _recover(run, monkeypatch, forward=True)
    assert second["recovery_id"] != first["recovery_id"]
    _add(EvidenceStore(run))
    if older_damage == "intent":
        (old_archive / "intent.json").unlink()
    elif older_damage == "backup":
        (old_archive / (storage.LOG_FILE + ".original")).unlink()
    elif older_damage == "final":
        (old_archive / "final.json").write_bytes(b'{"result":"finalized"}')
    else:
        (new_archive / (recovery.RECOVERY_FILE + ".original")).unlink()
    _blocked_without_mutation(run)


def test_finalized_unreleased_archive_cannot_be_hidden_by_restoring_previous_guard(recovered, monkeypatch):
    run, _, _ = recovered
    previous_guard = (run / recovery.RECOVERY_FILE).read_bytes()
    plan = _interrupt(run, monkeypatch, forward=True)
    def fail_after_audit(stage):
        if stage == "audit":
            raise OSError("interruption before releasing second recovery")
    with monkeypatch.context() as fault:
        fault.setattr(recovery, "_checkpoint", fail_after_audit)
        result = _apply(run, plan)
    assert result["status"] == "failed", result
    assert (run / recovery.RECOVERY_DIR / plan["recovery_id"] / "final.json").is_file()
    (run / recovery.RECOVERY_FILE).write_bytes(previous_guard)
    _blocked_without_mutation(run)


@pytest.mark.parametrize("mutation", ["extra", "version_bool", "result", "operator", "naive_time", "authenticated",
                                      "trusted_time", "plan_digest", "binding_extra", "fingerprint_extra",
                                      "exists_integer", "size_bool"])
def test_intent_metadata_is_strict_before_partial_resume_or_completed_gate(recovered, mutation):
    run, plan, archive = recovered
    intent = json.loads((archive / "intent.json").read_bytes())
    if mutation == "extra":
        intent["extra"] = True
    elif mutation == "version_bool":
        intent["recovery_protocol_version"] = True
    elif mutation == "result":
        intent["result"] = "completed"
    elif mutation == "operator":
        intent["operator_declaration"] = " "
    elif mutation == "naive_time":
        intent["local_time"] = "2026-09-05T10:20:30"
    elif mutation == "authenticated":
        intent["identity_authenticated"] = True
    elif mutation == "trusted_time":
        intent["time_trusted"] = True
    elif mutation == "plan_digest":
        intent["plan_digest"] = "invalid"
    elif mutation == "binding_extra":
        intent["original_binding"]["extra"] = True
    else:
        fingerprint = intent["original_binding"]["files"][storage.LOCK_FILE]
        if mutation == "fingerprint_extra":
            fingerprint["extra"] = True
        elif mutation == "exists_integer":
            fingerprint["exists"] = 1
        else:
            fingerprint["size"] = False
    with pytest.raises(recovery.RecoveryRefused):
        recovery._validate_intent(intent, plan["recovery_id"], recovery._identity(run))


def test_old_completed_id_stays_inspectable_after_a_later_completed_recovery(recovered, monkeypatch):
    run, first, _ = recovered
    _recover(run, monkeypatch, forward=True)
    _add(EvidenceStore(run))
    before = _disk(run)
    historical = recovery.plan_evidence_recovery(run, recovery_id=first["recovery_id"])
    assert historical["status"] == "completed", historical
    result = _apply(run, historical)
    assert result["status"] == "completed", result
    assert _disk(run) == before
