import json

import pytest

from test_conversation import Response, call, setup
from aircraft_agent.agent import conversation as chat
from aircraft_agent.interface import app as web
from aircraft_agent.interface.chat_page import validate_attachment


def upload(client, cid, name="data.csv", data=b"temperature,rpm\n20,1000\n21,1010\n100,1020\n"):
    return client.post(f"/api/chats/{cid}/attachments", files={"file": (name, data)})


def test_upload_analysis_and_cross_turn_report(setup):
    client, cid, responses, requests, _ = setup
    dataset = upload(client, cid).json()["file_id"]
    responses.extend([Response(calls=[call("profile_dataset", json.dumps({"dataset_id": dataset}))]), Response("画像完成")])
    client.post(f"/api/chats/{cid}/messages", json={"message": "分析附件"})
    state = client.get(f"/api/chats/{cid}").json()
    assert state["turns"][0]["tools"][0]["status"] == "complete"
    assert dataset in requests[0]["messages"][-1]["content"]
    assert "20,1000" not in requests[0]["messages"][-1]["content"]
    responses.extend([Response(calls=[call("write_report")]), Response("报告完成")])
    client.post(f"/api/chats/{cid}/messages", json={"message": "用刚才结果生成报告"})
    state = client.get(f"/api/chats/{cid}").json()
    assert state["turns"][-1]["tools"][0]["status"] == "complete"
    assert state["metrics"]["tool_success_rate"] == 1
    assert state["metrics"]["task_success_rate"] is None
    assert any(a["name"] == "report.html" for a in state["artifacts"])
    result = client.get(next(a["url"] for a in state["artifacts"] if a["name"] == "report.html"))
    assert result.status_code == 200
    assert result.headers["content-security-policy"] == "sandbox allow-scripts"


def test_upload_rejects_during_turn(setup):
    client, cid, _, _, _ = setup
    lock = chat.acquire_turn(web.store, cid, "busy")
    try:
        assert upload(client, cid).status_code == 409
    finally:
        lock.close()


@pytest.mark.parametrize("name,data", [("file.exe", b"x"), ("file.csv", b""), ("file.xlsx", b"bad"), ("big.csv", b"a" * (50 * 1024 * 1024 + 1)), ("unknown.mat", b"unknown")])
def test_attachment_limits(name, data):
    with pytest.raises(ValueError):
        validate_attachment(name, data)


def test_attachment_accepts_50_mib():
    assert validate_attachment("limit.csv", b"a" * (50 * 1024 * 1024)) == "dataset"


def test_registered_mat_attachment(monkeypatch):
    import hashlib
    from aircraft_agent.interface import chat_page

    raw = b"registered sample"
    catalog = {hashlib.sha256(raw).hexdigest(): {"dataset": "uav_fd"}}
    monkeypatch.setattr(chat_page.flight_series, "inventory", lambda: (catalog, None))
    assert validate_attachment("renamed.mat", raw) == "flight_record"


def test_tampered_attachment_fails_tool_not_success(setup):
    client, cid, responses, _, _ = setup
    upload(client, cid)
    context = web._rehydrate_run_context(cid)
    next(iter(context.files.values())).path.write_bytes(b"changed")
    responses.extend([Response(calls=[call("profile_dataset")]), Response("文件变化，无法分析")])
    client.post(f"/api/chats/{cid}/messages", json={"message": "分析"})
    state = client.get(f"/api/chats/{cid}").json()
    assert state["turns"][0]["tools"][0]["status"] == "failed"
    assert state["metrics"]["tool_success_rate"] == 0


def test_workbench_assets_and_empty_metrics(setup):
    client, cid, _, _, _ = setup
    assert client.get("/").status_code == 200
    assert client.get("/legacy-console").status_code == 200
    for name in ("workbench.css", "workbench.js", "marked.umd.js", "lucide.min.js"):
        assert client.get("/workbench-assets/" + name).status_code == 200
    assert client.get("/workbench-assets/secret").status_code == 404
    assert client.get(f"/api/chats/{cid}").json()["metrics"]["tool_success_rate"] is None


def test_multiple_datasets_require_explicit_selection(setup):
    client, cid, responses, _, _ = setup
    upload(client, cid)
    upload(client, cid, "second.csv")
    responses.extend([Response(calls=[call("profile_dataset")]), Response("请选择数据集")])
    client.post(f"/api/chats/{cid}/messages", json={"message": "分析"})
    assert client.get(f"/api/chats/{cid}").json()["turns"][0]["tools"][0]["status"] == "failed"


@pytest.mark.parametrize("name", ["check_missing_values", "detect_outliers", "compute_correlations"])
@pytest.mark.parametrize("version", [None, 1])
def test_analysis_tools_accept_version_envelope(setup, name, version):
    client, cid, responses, _, _ = setup
    dataset = upload(client, cid).json()["file_id"]
    args = {"dataset_id": dataset}
    if version is not None:
        args["schema_version"] = version
    responses.extend([Response(calls=[call(name, json.dumps(args))]), Response("分析完成")])
    client.post(f"/api/chats/{cid}/messages", json={"message": "分析附件"})
    tool = client.get(f"/api/chats/{cid}").json()["turns"][0]["tools"][0]
    assert tool["status"] == "complete", tool["output"]
    assert tool["arguments"] == args


def test_version_error_is_actionable_without_echoing_input(setup):
    client, cid, responses, requests, _ = setup
    responses.extend([Response(calls=[call("detect_outliers", '{"schema_version":2}')]), Response("请修正版本")])
    client.post(f"/api/chats/{cid}/messages", json={"message": "分析"})
    output = client.get(f"/api/chats/{cid}").json()["turns"][0]["tools"][0]["output"]
    assert output["code"] == "INVALID_TOOL_ARGUMENTS"
    assert output["fields"][0]["path"] == "schema_version"
    assert "input" not in output["fields"][0]
