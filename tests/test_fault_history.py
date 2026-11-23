"""Behavioral contracts for native-clock, source-bound experimental data."""
import hashlib
import json
import struct

import pytest


def metadata(**updates):
    return dict(dataset_id="rflymad", publisher_case="fixture/1", group_id="flight-1",
                data_domain="real", label="publisher_normal", label_evidence=["TestInfo: Fault ID=[]"],
                **updates)


def ingest(tmp_path, text="timestamp,x\n9007199254740993,1\n9007199254740995,3\n9007199254740994,nan\n", **kw):
    from aircraft_agent.fault_history import HistoryStore
    path = tmp_path / "input.csv"
    path.write_text(text)
    store = HistoryStore(tmp_path / "store")
    result = store.import_file(path, metadata(), hashlib.sha256(path.read_bytes()).hexdigest(), **kw)
    return store, result, path


def test_raw_preserved_idempotent_and_no_text_index(tmp_path):
    store, run, path = ingest(tmp_path)
    original = path.read_bytes()
    assert (store.root / run["raw"]["path"]).read_bytes() == original
    again = store.import_file(path, metadata(), hashlib.sha256(original).hexdigest())
    assert again["run_id"] == run["run_id"]
    assert len(store.search()["results"]) == 1
    assert not list(store.root.rglob("*.chunks.jsonl"))
    assert run["license"]["commercial_use"] == "requires_author_permission"
    assert run["case"]["root_cause"] == ""
    assert run["case"]["flight_controller"] == ""


def test_query_exact_time_order_missing_and_window_pagination(tmp_path):
    store, run, _ = ingest(tmp_path)
    stream = run["streams"][0]
    assert stream["time_quality"]["backward_steps"] == 1
    assert stream["channels"]["x"]["unit"] is None
    result = store.query(run["run_id"], stream["stream_id"], ["x"], start=9007199254740994, offset=1)
    assert result["rows"] == [{"source_row": 2, "timestamp": 9007199254740994, "values": {"x": None}}]
    assert result["total_rows"] == 2
    assert result["confidence"] is None
    assert result["evidence"]["raw_sha256"] == run["raw"]["sha256"]


@pytest.mark.parametrize("text", ["timestamp,x,x\n1,2,3\n", "timestamp,x\n1,2,3\n", "timestamp,x\n1.5,2\n", "timestamp,x\n,2\n", "timestamp,x\n1,hello\n", "timestamp,x\n"])
def test_invalid_csv_rejected_without_manifest(tmp_path, text):
    with pytest.raises(ValueError):
        ingest(tmp_path, text)
    assert not list((tmp_path / "store").glob("runs/*.json"))


def test_source_hash_and_metadata_validation(tmp_path):
    from aircraft_agent.fault_history import HistoryStore
    path = tmp_path / "a.csv"; path.write_text("timestamp,x\n1,2\n")
    store = HistoryStore(tmp_path / "store")
    with pytest.raises(ValueError, match="hash"):
        store.import_file(path, metadata(), "0" * 64)
    with pytest.raises(ValueError):
        store.import_file(path, {**metadata(), "label_evidence": []}, hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError):
        store.import_file(path, {**metadata(), "invented": True}, hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("artifact", ["raw", "stream"])
def test_tampered_artifact_rejected_on_query(tmp_path, artifact):
    store, run, _ = ingest(tmp_path)
    target = run["raw"] if artifact == "raw" else run["streams"][0]
    (store.root / target["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        store.query(run["run_id"], run["streams"][0]["stream_id"], ["x"])


def test_filter_and_input_validation(tmp_path):
    store, run, _ = ingest(tmp_path)
    assert not store.search(filters={"flight_controller": "PX4"})["results"]
    assert not store.search("unrelated") ["results"]
    with pytest.raises(ValueError, match="filter"):
        store.search(filters={"unknown": "x"})
    for kwargs in ({"limit": 0}, {"offset": -1}, {"start": 5, "end": 1}, {"start": 1.5}):
        with pytest.raises(ValueError):
            store.query(run["run_id"], run["streams"][0]["stream_id"], ["x"], **kwargs)
    with pytest.raises(ValueError):
        store.query("../../escape", "a", ["x"])


def ulog_fixture(path):
    def record(kind, payload):
        return struct.pack("<HB", len(payload), ord(kind)) + payload
    raw = b"ULog\x01\x12\x35\x01" + struct.pack("<Q", 9007199254740993)
    raw += record("B", bytes(40))
    raw += record("F", b"sensor_combined:uint64_t timestamp;float[3] gyro_rad;uint32_t gyro_integral_dt;")
    for instance in (0, 1):
        raw += record("A", struct.pack("<BH", instance, instance + 1) + b"sensor_combined")
        for t in (9007199254740993, 9007199254740992):
            raw += record("D", struct.pack("<HQ3fI", instance + 1, t, 1 + instance, 2, 3, 5000))
    path.write_bytes(raw)


def test_ulog_native_clock_multiple_instances_and_no_inferred_units(tmp_path):
    pytest.importorskip("pyulog")
    from aircraft_agent.fault_history import HistoryStore
    path = tmp_path / "a.ulg"; ulog_fixture(path)
    store = HistoryStore(tmp_path / "store")
    run = store.import_file(path, metadata(), hashlib.sha256(path.read_bytes()).hexdigest())
    assert len(run["streams"]) == 2
    for i, stream in enumerate(run["streams"]):
        result = store.query(run["run_id"], stream["stream_id"], ["gyro_rad[0]"])
        assert [r["timestamp"] for r in result["rows"]] == [9007199254740993, 9007199254740992]
        assert result["rows"][0]["values"]["gyro_rad[0]"] == 1 + i
        assert stream["channels"]["gyro_rad[0]"]["unit"] is None
    assert run["case"]["root_cause"] == ""


def test_truncated_ulog_is_not_indexed(tmp_path):
    pytest.importorskip("pyulog")
    from aircraft_agent.fault_history import HistoryStore
    path = tmp_path / "a.ulg"; ulog_fixture(path); path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncat|corrupt"):
        HistoryStore(tmp_path / "store").import_file(path, metadata(), hashlib.sha256(path.read_bytes()).hexdigest())


def test_comparison_requires_known_identical_units_and_returns_sample_stats(tmp_path):
    store, run, _ = ingest(tmp_path)
    selection = dict(run_id=run["run_id"], stream_id=run["streams"][0]["stream_id"])
    with pytest.raises(ValueError, match="unit"):
        store.compare(selection, selection, ["x"])
    store, run, _ = ingest(tmp_path, units={"table/x": {"unit": "m/s", "evidence": "fixture dictionary: x in m/s"}})
    selection = dict(run_id=run["run_id"], stream_id=run["streams"][0]["stream_id"])
    result = store.compare(selection, selection, ["x"])
    stats = result["fields"]["x"]["left"]
    assert stats == {"total": 3, "finite": 2, "nonfinite": 1, "mean": 2.0, "std": 1.0, "min": 1.0, "max": 3.0}
    assert result["causal_conclusion"] is None
    assert result["fields"]["x"]["mean_difference"] == 0


def test_unit_without_evidence_or_unknown_field_rejected(tmp_path):
    for units in ({"table/x": {"unit": "m/s", "evidence": ""}}, {"table/absent": {"unit": "m/s", "evidence": "test"}}):
        with pytest.raises(ValueError):
            ingest(tmp_path, units=units)


def test_cli_query_executes_real_store(tmp_path):
    import os
    import subprocess
    import sys
    store, run, _ = ingest(tmp_path)
    arguments = tmp_path / 'args.json'
    arguments.write_text(json.dumps(dict(run_id=run['run_id'], stream_id='s0', fields=['x'], limit=1)))
    env = {**os.environ, 'PYTHONPATH': 'src'}
    result = subprocess.run([sys.executable, '-m', 'aircraft_agent.fault_history.cli', '--root', str(store.root), 'query', str(arguments)], capture_output=True, text=True, env=env, check=True)
    assert json.loads(result.stdout)['rows'][0]['timestamp'] == 9007199254740993
