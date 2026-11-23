import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from aircraft_agent.agent import conversation as chat
from aircraft_agent.agent.runtime import RunStore
from aircraft_agent.evidence.storage import check_evidence_storage
from aircraft_agent.interface import app as web
from test_public_data_analysis import approved, settings


class Message:
    def __init__(self, text="", calls=None):
        self.value = {"role": "assistant", "content": text}
        if calls:
            self.value["tool_calls"] = calls

    def model_dump(self, **kwargs):
        return self.value


class Response:
    def __init__(self, text="", calls=None, finish=None):
        self.id = "response-" + str(id(self))
        self.model = "fixture-model"
        self.choices = [SimpleNamespace(message=Message(text, calls), finish_reason=finish or ("tool_calls" if calls else "stop"))]

    def model_dump(self, **kwargs):
        return {"id": self.id, "model": self.model, "usage": {"total_tokens": 10},
                "choices": [{"message": self.choices[0].message.value, "finish_reason": self.choices[0].finish_reason}]}


def call(name="list_public_cases", args="{}", id="call-1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": args}}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "store", RunStore(tmp_path / "runs"))
    monkeypatch.setattr(web, "settings", settings(tmp_path, protocol="chat_completions"))
    responses, requests, options = [], [], []

    class Client:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)

        def with_options(self, **kw):
            options.append(kw)
            return self

        def create(self, **kw):
            requests.append(json.loads(json.dumps(kw)))
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        def close(self):
            pass

    monkeypatch.setattr(chat, "build_llm_provider", lambda s: SimpleNamespace(client=Client()))
    client = TestClient(web.app)
    cid = client.post("/api/chats").json()["id"]
    return client, cid, responses, requests, options


def test_model_calls_and_followup_persist(setup):
    client, cid, responses, requests, options = setup
    responses.extend([Response(calls=[call()]), Response("可以选择这些案例"), Response("继续解答")])
    assert client.post(f"/api/chats/{cid}/messages", json={"message": "有哪些案例"}).status_code == 202
    state = client.get(f"/api/chats/{cid}").json()
    assert state["turns"][0]["status"] == "answered"
    tool = state["turns"][0]["tools"][0]
    assert tool["origin"] == "model" and tool["call_id"] == "call-1"
    assert requests[1]["messages"][-1]["role"] == "tool"
    assert client.post(f"/api/chats/{cid}/messages", json={"message": "继续"}).status_code == 202
    assert requests[-1]["messages"][-2]["content"] == "可以选择这些案例"
    assert requests[-1]["messages"][-1]["content"] == "继续"
    assert all(o["max_retries"] == 0 and o["timeout"] <= 60 for o in options)
    assert check_evidence_storage(web.store.get_run_dir(cid))["consistent"]
    assert client.get(f"/chat/{cid}").status_code == 200


def test_tool_error_can_be_corrected(setup):
    client, cid, responses, requests, _ = setup
    responses.extend([Response(calls=[call(args="not json")]), Response(calls=[call(id="call-2")]), Response("已找到")])
    client.post(f"/api/chats/{cid}/messages", json={"message": "列出案例"})
    turn = client.get(f"/api/chats/{cid}").json()["turns"][0]
    assert [t["status"] for t in turn["tools"]] == ["failed", "complete"]
    assert turn["status"] == "answered"
    assert json.loads(requests[1]["messages"][-1]["content"])["error"] == "JSONDecodeError"


def test_budget_does_not_send_extra_request(setup, monkeypatch):
    client, cid, responses, requests, _ = setup
    monkeypatch.setattr(chat, "MAX_REQUESTS", 2)
    responses.extend([Response(calls=[call()]), Response(calls=[call(id="call-2")])])
    client.post(f"/api/chats/{cid}/messages", json={"message": "列出案例"})
    turn = client.get(f"/api/chats/{cid}").json()["turns"][0]
    assert turn["status"] == "failed" and len(requests) == 2 and len(turn["tools"]) == 1


def test_general_question_needs_no_tool(setup):
    client, cid, responses, _, _ = setup
    responses.append(Response("你好"))
    client.post(f"/api/chats/{cid}/messages", json={"message": "你好"})
    turn = client.get(f"/api/chats/{cid}").json()["turns"][0]
    assert turn["status"] == "answered" and turn["tools"] == []
    assert turn["task_verdict"] == "not_independently_evaluated"


def test_parallel_turn_refused(setup):
    client, cid, _, _, _ = setup
    lock = chat.acquire_turn(web.store, cid, "首条")
    try:
        assert client.post(f"/api/chats/{cid}/messages", json={"message": "冲突"}).status_code == 409
    finally:
        lock.close()
    assert client.get(f"/api/chats/{cid}").json()["status"] == "interrupted"


@pytest.mark.parametrize("response", [Response("半句话", finish="length"), RuntimeError("fixture-key"), Response("")])
def test_failures_not_success_or_key_leak(setup, response):
    client, cid, responses, _, _ = setup
    responses.append(response)
    client.post(f"/api/chats/{cid}/messages", json={"message": "你好"})
    state = client.get(f"/api/chats/{cid}").json()
    assert state["turns"][0]["status"] == "failed"
    assert "fixture-key" not in json.dumps(state)
    assert json.loads((web.store.get_run_dir(cid) / "conversation.json").read_text())["messages"] == [{"role": "system", "content": chat.SYSTEM}]


def test_frozen_policy_blocks_before_network(setup, monkeypatch):
    client, cid, _, requests, _ = setup
    monkeypatch.setattr(web, "settings", replace(web.settings, model_input_policy="frozen"))
    client.post(f"/api/chats/{cid}/messages", json={"message": "分析"})
    assert requests == []
    assert client.get(f"/api/chats/{cid}").json()["turns"][0]["status"] == "failed"


def test_tools_compute_real_stats_and_preserve_frozen_identity(approved):
    stats = chat.execute_tool("profile_public_case", {"case_id": "fixture"})
    assert stats["rows"] == 2
    assert stats["numeric_statistics"]["gyro_rad[0]"]["mean"] == pytest.approx(.15)
    frozen = chat.execute_tool("read_frozen_analysis", {"case_id": "fixture"})
    assert frozen["mode"] == "frozen_result_reuse"
    with pytest.raises(ValueError):
        chat.execute_tool("profile_public_case", {"case_id": "../../private"})
    with pytest.raises(ValueError):
        chat.execute_tool("profile_public_case", {"case_id": "fixture", "path": "/tmp"})


def test_invalid_chat_and_message(setup):
    client, cid, _, _, _ = setup
    assert client.get("/api/chats/not-a-uuid").status_code == 404
    assert client.post(f"/api/chats/{cid}/messages", json={"message": " "}).status_code == 400


def test_context_cap_blocks_without_truncating(setup, monkeypatch):
    client, cid, _, requests, _ = setup
    monkeypatch.setattr(chat, "MAX_CONTEXT_BYTES", 10)
    client.post(f"/api/chats/{cid}/messages", json={"message": "分析"})
    assert not requests
    assert client.get(f"/api/chats/{cid}").json()["turns"][0]["status"] == "failed"


def test_poll_rereads_after_worker_releases_lock(setup, monkeypatch):
    from aircraft_agent.interface import chat_page
    client, cid, responses, _, _ = setup
    responses.append(Response("完成"))
    client.post(f"/api/chats/{cid}/messages", json={"message": "你好"})
    original = chat_page.read_json
    reads = []

    def stale_once(path):
        state = original(path)
        if not reads:
            state["status"] = "running"
            state["turns"][-1]["status"] = "running"
        reads.append(path)
        return state

    monkeypatch.setattr(chat_page, "read_json", stale_once)
    result = client.get(f"/api/chats/{cid}").json()
    assert result["status"] == "idle"
    assert result["turns"][0]["status"] == "answered"


def test_long_analysis_can_finish_within_expanded_budget(setup):
    client, cid, responses, requests, _ = setup
    # Six planning rounds with two tools each, then a final response.
    for round_number in range(6):
        responses.append(Response(calls=[call(id=f'round-{round_number}-a'), call(id=f'round-{round_number}-b')]))
    responses.append(Response('分析完成'))
    client.post(f'/api/chats/{cid}/messages', json={'message': '执行多步分析'})
    turn = client.get(f'/api/chats/{cid}').json()['turns'][0]
    assert turn['status'] == 'answered'
    assert len(requests) == 7 and len(turn['tools']) == 12
    assert turn['assistant'] == '分析完成'


def test_large_history_is_sent_without_truncation(setup):
    client, cid, responses, requests, _ = setup
    path = web.store.get_run_dir(cid) / 'conversation.json'
    state = json.loads(path.read_text())
    history = '历史分析记录。' * 10000
    state['messages'].append({'role': 'assistant', 'content': history})
    path.write_text(json.dumps(state, ensure_ascii=False))
    responses.append(Response('继续分析'))
    client.post(f'/api/chats/{cid}/messages', json={'message': '继续'})
    turn = client.get(f'/api/chats/{cid}').json()['turns'][0]
    assert turn['status'] == 'answered'
    assert requests[0]['messages'][1]['content'] == history
    assert len(json.dumps(requests[0], ensure_ascii=False).encode()) > 100000


def test_failed_turn_results_are_available_to_continuation(setup, monkeypatch):
    client, cid, responses, requests, _ = setup
    monkeypatch.setattr(chat, 'MAX_REQUESTS', 2)
    responses.extend([Response(calls=[call(id='first')]), RuntimeError('interrupted')])
    client.post(f'/api/chats/{cid}/messages', json={'message': '分析数据'})
    responses.append(Response('根据已完成结果继续'))
    client.post(f'/api/chats/{cid}/messages', json={'message': '继续'})
    request = requests[-1]
    assert '已完成步骤' in request['messages'][-1]['content']
    assert 'list_public_cases' in request['messages'][-1]['content']
    state = client.get(f'/api/chats/{cid}').json()
    assert state['turns'][-1]['status'] == 'answered'


def test_same_read_tool_is_reused_in_same_conversation(setup):
    client, cid, responses, requests, _ = setup
    responses.extend([Response(calls=[call(id='initial')]), Response('第一次完成')])
    client.post(f'/api/chats/{cid}/messages', json={'message': '列出案例'})
    responses.extend([Response(calls=[call(id='repeat')]), Response('复用完成')])
    client.post(f'/api/chats/{cid}/messages', json={'message': '继续'})
    state = client.get(f'/api/chats/{cid}').json()
    tool = state['turns'][-1]['tools'][0]
    assert tool['status'] == 'complete' and tool['reused_from']['turn'] == 1
    assert tool['output'] == state['turns'][0]['tools'][0]['output']


def test_explicit_recompute_does_not_use_saved_result(setup):
    client, cid, responses, _, _ = setup
    responses.extend([Response(calls=[call(id='initial')]), Response('完成')])
    client.post(f'/api/chats/{cid}/messages', json={'message': '列出案例'})
    responses.extend([Response(calls=[call(id='again')]), Response('重新完成')])
    client.post(f'/api/chats/{cid}/messages', json={'message': '重新执行'})
    tool = client.get(f'/api/chats/{cid}').json()['turns'][-1]['tools'][0]
    assert tool['status'] == 'complete' and 'reused_from' not in tool


def test_recovery_context_is_not_duplicated_in_followups(setup, monkeypatch):
    client, cid, responses, requests, _ = setup
    monkeypatch.setattr(chat, 'MAX_REQUESTS', 2)
    responses.extend([Response(calls=[call(id='first')]), RuntimeError('interrupted')])
    client.post(f'/api/chats/{cid}/messages', json={'message': '分析'})
    responses.extend([Response('已继续完成'), Response('后续回答')])
    client.post(f'/api/chats/{cid}/messages', json={'message': '继续'})
    client.post(f'/api/chats/{cid}/messages', json={'message': '解释一下'})
    assert sum('同一会话已完成步骤' in str(m.get('content', '')) for m in requests[-1]['messages']) == 1
