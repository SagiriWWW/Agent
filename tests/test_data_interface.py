import io

import pandas as pd
import pytest

from aircraft_agent.agent.runtime import RunStore
from aircraft_agent.telemetry import data_interface as di
from test_conversation import setup


@pytest.fixture
def context(tmp_path):
    return RunStore(tmp_path).create_run("intake")


def add(context, raw, name="data.csv"):
    return RunStore(context.run_dir.parent).save_bytes(context, data=raw, original_name=name, kind="dataset")


def test_duplicate_headers_keep_positions_and_unknowns(context):
    f = add(context, b"time,x,x,label\n1,2,3,0\n2,,4,1\n")
    result = di.execute(context, di.DataInput(action="inspect", file_ids=[f.file_id]))
    stream = result["streams"][0]
    assert [c["source_name"] for c in stream["fields"]] == ["time", "x", "x", "label"]
    assert len({c["field_id"] for c in stream["fields"]}) == 4
    assert stream["fields"][1]["quality"]["missing_count"] == 1
    assert stream["time"]["clock_domain"] is None
    assert stream["fields"][1]["unit"] is None
    query = di.execute(context, di.DataInput(action="query", file_ids=[f.file_id], stream_id=stream["stream_id"], field_ids=["c0002"]))
    assert query["statistics"]["c0002"]["mean"] == 3.5


def test_normalize_then_use_existing_tools_and_restore(context):
    f = add(context, b"x,x,label\n1,2,0\n3,4,1\n")
    stream = di.execute(context, di.DataInput(action="inspect", file_ids=[f.file_id]))["streams"][0]
    args = di.DataInput(action="normalize", file_ids=[f.file_id], stream_id=stream["stream_id"],
                        mappings=[di.FieldMapping(field_id="c0001", name="gyro_y")])
    out = di.execute(context, args)
    from aircraft_agent.agent import conversation_tools as tools
    profile = tools.execute(context, "profile_dataset", {"dataset_id": out["dataset_id"], "schema_version": 1})
    assert profile["profile"]["column_names"] == ["gyro_y"]
    assert profile["profile"]["rows"] == 2
    assert f.path.read_bytes() == b"x,x,label\n1,2,0\n3,4,1\n"
    assert out["lineage"]["source_sha256"] == f.sha256
    attachment_meta = {item["file_id"]: item for item in tools.attachments(context)}
    assert attachment_meta[f.file_id]["origin"] == "uploaded"
    assert attachment_meta[out["dataset_id"]]["origin"] == "derived"
    assert attachment_meta[out["dataset_id"]]["lineage"]["source_id"] == f.file_id
    assert di.execute(context, args)["dataset_id"] == out["dataset_id"]


def test_xlsx_multiple_sheets_and_delimited_csv(context):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame([[1, 2]], columns=["x", "x"]).to_excel(writer, index=False, sheet_name="imu")
        pd.DataFrame({"voltage": [12]}).to_excel(writer, index=False, sheet_name="battery")
    f = add(context, buffer.getvalue(), "sources.xlsx")
    g = add(context, "时间;温度\n1;23\n".encode("gb18030"), "chinese.csv")
    bundle = di.execute(context, di.DataInput(action="inspect", file_ids=[f.file_id, g.file_id]))
    assert len(bundle["streams"]) == 3
    assert bundle["alignment_status"] == "not_aligned"
    assert bundle["streams"][-1]["fields"][1]["source_name"] == "温度"


@pytest.mark.parametrize("raw", [b"x,y\n1,2,3\n", b"x,y\n1\n", b"", b"\xff\xff"])
def test_bad_csv_fails_closed(context, raw):
    f = add(context, raw)
    with pytest.raises(di.DataInterfaceError):
        di.execute(context, di.DataInput(action="inspect", file_ids=[f.file_id]))


def test_tamper_and_foreign_source_rejected(context):
    f = add(context, b"x\n1\n")
    f.path.write_bytes(b"x\n2\n")
    with pytest.raises(di.DataInterfaceError):
        di.execute(context, di.DataInput(action="inspect", file_ids=[f.file_id]))
    with pytest.raises(di.DataInterfaceError):
        di.execute(context, di.DataInput(action="inspect", file_ids=["foreign"]))


def test_labels_not_normalized_as_features(context):
    f = add(context, b"x,label\n1,0\n")
    stream = di.execute(context, di.DataInput(action="inspect", file_ids=[f.file_id]))["streams"][0]
    with pytest.raises(di.DataInterfaceError):
        di.execute(context, di.DataInput(action="normalize", file_ids=[f.file_id], stream_id=stream["stream_id"],
                                        mappings=[di.FieldMapping(field_id="c0001", name="label_feature")]))


def test_query_bounded_and_does_not_return_rows_by_default(context):
    f = add(context, b"x\n1\n2\n3\n")
    stream = di.execute(context, di.DataInput(action="inspect", file_ids=[f.file_id]))["streams"][0]
    out = di.execute(context, di.DataInput(action="query", file_ids=[f.file_id], stream_id=stream["stream_id"], field_ids=["c0000"]))
    assert "samples" not in out
    assert out["statistics"]["c0000"]["mean"] == 2


def test_large_integer_missing_and_pagination(context):
    f = add(context, b"stamp,value\n1685516962450395963,2\n,3\n")
    out = di.execute(context, di.DataInput(action="inspect", file_ids=[f.file_id], field_limit=1))
    assert out["streams"][0]["next_field_offset"] == 1
    query = di.execute(context, di.DataInput(action="query", file_ids=[f.file_id],
        stream_id=out["streams"][0]["stream_id"], field_ids=["c0000"], sample_rows=2))
    assert query["samples"][0]["c0000"] == 1685516962450395963
    assert query["samples"][1]["c0000"] is None


def test_resource_limits_and_formula_literal(context, monkeypatch):
    f = add(context, b"x,y\n1,2\n2,3\n")
    monkeypatch.setattr(di, "MAX_CELLS", 2)
    with pytest.raises(di.DataInterfaceError):
        di.execute(context, di.DataInput(action="inspect", file_ids=[f.file_id]))


def test_model_drives_intake_and_normalized_analysis(setup):
    import json
    from test_conversation import Response, call
    from aircraft_agent.interface import app as web
    client, cid, responses, requests, _ = setup
    record = client.post(f"/api/chats/{cid}/attachments", files={"file": ("data.csv", b"x,x\n1,2\n3,4\n")} ).json()
    context = web._rehydrate_run_context(cid)
    stream = di.execute(context, di.DataInput(action="inspect", file_ids=[record["file_id"]]))["streams"][0]["stream_id"]
    responses.extend([Response(calls=[call("data_interface", json.dumps({"action": "inspect", "file_ids": [record["file_id"]], "schema_version": 1}))]), Response("重复字段需确认")])
    client.post(f"/api/chats/{cid}/messages", json={"message": "探查数据"})
    state = client.get(f"/api/chats/{cid}").json()
    assert state["turns"][0]["tools"][0]["status"] == "complete"
    assert state["turns"][0]["tools"][0]["output"]["streams"][0]["stream_id"] == stream
    assert "sample_rows" not in requests[1]["messages"][-1]["content"]
    args = {"action": "normalize", "file_ids": [record["file_id"]], "stream_id": stream,
            "mappings": [{"field_id": "c0001", "name": "gyro_y"}]}
    responses.extend([Response(calls=[call("data_interface", json.dumps(args))]), Response("已规范化")])
    client.post(f"/api/chats/{cid}/messages", json={"message": "第二列作为gyro_y分析"})
    output = client.get(f"/api/chats/{cid}").json()["turns"][-1]["tools"][0]["output"]
    responses.extend([Response(calls=[call("profile_dataset", json.dumps({"dataset_id": output["dataset_id"]}))]), Response("两行均值3")])
    client.post(f"/api/chats/{cid}/messages", json={"message": "继续画像"})
    tool = client.get(f"/api/chats/{cid}").json()["turns"][-1]["tools"][0]
    assert tool["status"] == "complete"
    assert tool["output"]["profile"]["column_names"] == ["gyro_y"]
