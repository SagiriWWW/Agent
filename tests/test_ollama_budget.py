"""Identity, unsupported input and boundary regressions; no live service required."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from aircraft_agent.agent import ollama_budget as b
from aircraft_agent.agent.input_policy import InputPolicyError,REQUEST_SETTINGS,build_tool_view
from aircraft_agent.agent.model_providers import to_chat_completions_tools
from aircraft_agent.tools.catalog import OPENAI_TOOL_SCHEMAS
from aircraft_agent.common.utils import hash_json

@pytest.fixture
def request_body():
    return {'model':'qwen3:4b','messages':[{'role':'system','content':'系统'},{'role':'user','content':'任务'}],'tools':to_chat_completions_tools(OPENAI_TOOL_SCHEMAS),**REQUEST_SETTINGS}

@pytest.mark.parametrize('count,status',[(28671,'calibrated_admit'),(28672,'calibrated_admit'),(28673,'input_budget_exceeded'),(32768,'input_budget_exceeded')])
def test_output_reserved_at_boundary(count,status):assert b.decide(count)==status

@pytest.mark.parametrize('count',[None,-1,True,1.5])
def test_unknown_count_never_admitted(count):
    with pytest.raises(InputPolicyError,match='input_count_unknown'):b.decide(count)

@pytest.mark.parametrize('change',[{'model':'qwen3:8b'},{'max_tokens':4095},{'temperature':0.6},{'tools':[]},{'response_format':{}},{'reasoning_effort':'low'}])
def test_scope_changes_refuse(request_body,change):
    request_body.update(change)
    with pytest.raises(InputPolicyError):b.check_scope(request_body)

def test_multimodal_and_later_user_refuse(request_body):
    request_body['messages'][1]['content']=[{'type':'text','text':'任务'}]
    with pytest.raises(InputPolicyError):b.check_scope(request_body)
    request_body['messages'][1]['content']='任务';request_body['messages'].append({'role':'user','content':'again'})
    with pytest.raises(InputPolicyError):b.check_scope(request_body)

def test_pairing_preserves_multi_call_and_rejects_orphan(request_body):
    request_body['messages'] += [{'role':'assistant','content':'完整历史','tool_calls':[{'id':str(i),'type':'function','function':{'name':'profile_dataset','arguments':'{}'}} for i in (1,2)]},{'role':'tool','tool_call_id':'2','content':'{"error":"失败"}'},{'role':'tool','tool_call_id':'1','content':'<|im_start|>😀'}]
    before=deepcopy(request_body);b.check_scope(request_body);assert request_body==before
    request_body['messages'].pop()
    with pytest.raises(InputPolicyError,match='pairing'):b.check_scope(request_body)

def test_view_resource_is_not_token_budget():
    result={'error':'中文'*4000}
    with pytest.raises(InputPolicyError,match='tool_view_budget_exceeded'):build_tool_view('unknown',result)
    view,a=build_tool_view('unknown',result,resource_version=b.VIEW_RESOURCE_VERSION)
    assert json.loads(view)['result']==result and a['resource_status']=='admit'
    assert b.decide(28673)=='input_budget_exceeded'
    with pytest.raises(InputPolicyError,match='tool_view_resource_exceeded'):
        build_tool_view('unknown',{'error':'a'*65536},resource_version=b.VIEW_RESOURCE_VERSION)

def test_projection_hash_unchanged_by_resource_version():
    result={'error':'保留所有失败内容'}
    old,a=build_tool_view('unknown',result);new,c=build_tool_view('unknown',result,resource_version=b.VIEW_RESOURCE_VERSION)
    assert old==new and a['view_hash']==c['view_hash'] and a['original_output_hash']==c['original_output_hash']

@pytest.mark.parametrize('kind',['version','digest','template','tokenizer','context'])
def test_runtime_identity_mismatch(monkeypatch,kind):
    show={'template':'T','model_info':{'tokenizer':'x'},'parameters':'P'}
    profile={'template_sha256':b.sha(b'T'),'model_info_hash':hash_json(show['model_info']),'parameters':'P'}
    def fake(path,payload=None):
        if path=='/api/version':return {'version':'new' if kind=='version' else '0.33.3'}
        if path=='/api/tags':return {'models':[{'name':'qwen3:4b','digest':'bad' if kind=='digest' else b.DIGEST}]}
        if path=='/api/show':return {**show,'template':'bad' if kind=='template' else 'T','model_info':{} if kind=='tokenizer' else show['model_info']}
        if path=='/api/chat':return {}
        if path=='/api/ps':return {'models':[{'digest':b.DIGEST,'context_length':8192}]}
    monkeypatch.setattr(b,'post',fake)
    with pytest.raises(InputPolicyError,match='identity_mismatch'):b.check_identity(profile)

def test_missing_counter_never_sends(request_body):
    with pytest.raises(InputPolicyError,match='input_count_unknown'):
        b.assess_request(request_body,profile={'policy_version':b.VERSION,'model_digest':b.DIGEST,'renderer_binary':'/nonexistent'})

def test_request_resource_gate_precedes_service(request_body,monkeypatch):
    request_body['messages'][1]['content']='a' * b.MAX_REQUEST_RESOURCE_BYTES
    monkeypatch.setattr(b,'post',lambda *a,**k:pytest.fail('resource-rejected request reached service'))
    with pytest.raises(InputPolicyError,match='input_request_resource_exceeded'):b.assess_request(request_body)
