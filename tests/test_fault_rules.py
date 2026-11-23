import copy
import json
import pytest


def rule(**updates):
    r=dict(rule_id='fixture',rule_name='Synthetic fixture only',system='power',component=None,fault_type=None,
           rule_category='research_diagnostic',source_type='dataset_experiment',
           applicable_flight_controller=['PX4'],applicable_firmware_version=['fixture-commit'],
           conditions={'kind':'comparison','condition_id':'c1','field':'x','operator':'gt','threshold_ref':'t'},
           threshold=[{'threshold_id':'t','value':5.0,'unit':'fixture_unit','evidence_refs':['s'],'applicability':'synthetic fixture only'}],duration=[],severity='unknown',
           evidence_sources=[{'source_id':'s','location':'synthetic_fixture:line1','version':'fixture'}],
           verification_status={'status':'draft','evidence_refs':[],'scope':'synthetic fixture only'},version='1',enabled=False)
    r.update(updates);return r


def request(values=(6.,7.), **changes):
    r=dict(controller='PX4',firmware_version='fixture-commit',time_unit='us',max_rows=10000,
           observations=[{'source_row':i,'timestamp':i*1000000,'values':{'x':v}} for i,v in enumerate(values)],
           units={'x':'fixture_unit'},evidence={'origin':'synthetic_fixture'})
    r.update(changes);return r


def engine(tmp_path,r=None):
    from aircraft_agent.fault_rules import RuleEngine
    e=RuleEngine(tmp_path/'rules');e.register_rule(r or rule());e.enable_rule('fixture','1',reason='synthetic test')
    return e


def test_single_condition_and_explanation_snapshot(tmp_path):
    e=engine(tmp_path);result=e.evaluate(request())
    a=result['results'][0]
    assert a['status']=='MATCHED' and a['trigger_time']==0
    assert a['conditions'][0]['observations'][0]['value']==6.
    assert a['conditions'][0]['threshold']['evidence_refs']==['s']
    e.disable_rule('fixture','1',reason='test')
    assert e.explain_result(result,'fixture','1')==a
    assert a['definition_sha256'] and a['version']=='1'


@pytest.mark.parametrize('kind,values,expected',[('all',(6.,),'NOT_MATCHED'),('any',(6.,),'MATCHED')])
def test_logic(tmp_path,kind,values,expected):
    c=rule()['conditions'];other={**c,'condition_id':'c2','operator':'lt'}
    e=engine(tmp_path,rule(conditions={'kind':kind,'condition_id':'root','children':[c,other]}))
    assert e.evaluate(request(values))['results'][0]['status']==expected


def test_duration_with_gaps_and_missing(tmp_path):
    c=rule()['conditions']
    r=rule(conditions={'kind':'sustained','condition_id':'hold','child':c,'duration_ref':'d'},
           duration=[{'duration_id':'d','value':1.,'unit':'s','max_gap':1.,'evidence_refs':['s']}])
    e=engine(tmp_path,r)
    result=e.evaluate(request())['results'][0]
    assert result['status']=='MATCHED' and result['trigger_time']==1000000
    assert e.evaluate(request((6.,None,7.)))['results'][0]['status']=='INDETERMINATE'
    q=request();q['observations'][1]['timestamp']=2000000
    assert e.evaluate(q)['results'][0]['status']=='INDETERMINATE'


@pytest.mark.parametrize('changes',[{'units':{'x':None}}, {'observations':[{'source_row':0,'timestamp':0,'values':{'x':None}}]}, {'firmware_version':None}])
def test_unknown_is_not_false(tmp_path,changes):
    assert engine(tmp_path).evaluate(request(**changes))['results'][0]['status']=='INDETERMINATE'


def test_controller_version_disabled_isolation(tmp_path):
    e=engine(tmp_path)
    for q in (request(controller='ArduPilot'),request(firmware_version='other')):
        assert e.evaluate(q)['results'][0]['status']=='INAPPLICABLE'
    e.disable_rule('fixture','1',reason='test')
    assert e.evaluate(request())['results'][0]['status']=='DISABLED'


def test_version_persistence_and_immutability(tmp_path):
    from aircraft_agent.fault_rules import RuleEngine
    e=engine(tmp_path);e.register_rule(rule(version='2'))
    assert e.evaluate(request())['results'][0]['version']=='1'
    e.enable_rule('fixture','2',reason='switch')
    assert RuleEngine(tmp_path/'rules').evaluate(request())['results'][0]['version']=='2'
    with pytest.raises(ValueError):e.register_rule(rule(version='2',rule_name='changed'))


def test_unknown_threshold_and_unsupported(tmp_path):
    r=rule();r['threshold'][0]['value']=None
    assert engine(tmp_path,r).evaluate(request())['results'][0]['status']=='INDETERMINATE'
    r=rule(rule_id='b',conditions={'kind':'baseline_deviation','condition_id':'b','field':'x','threshold_ref':'t','baseline_ref':'baseline'})
    from aircraft_agent.fault_rules import RuleEngine
    e=RuleEngine(tmp_path/'b');e.register_rule(r);e.enable_rule('b','1',reason='test')
    assert e.evaluate(request())['results'][0]['status']=='UNSUPPORTED'


def test_invalid_sources_and_missing_evidence(tmp_path):
    from aircraft_agent.fault_rules import RuleEngine
    e=RuleEngine(tmp_path)
    for r in [rule(rule_category='official_protection'),rule(evidence_sources=[]),rule(conditions={'kind':'all','condition_id':'c','children':[]})]:
        with pytest.raises(ValueError):e.register_rule(r)


def test_adapter_parameter_namespaces():
    from aircraft_agent.fault_rules.adapters import PX4Adapter,ArduPilotAdapter
    p=PX4Adapter();a=ArduPilotAdapter()
    p.register('fixture-commit','SAME',unit='fixture_unit',default_value=None,evidence='synthetic')
    assert a.get('fixture-commit','SAME') is None
    assert p.get('other','SAME') is None
    assert p.get('fixture-commit','SAME')['default_value'] is None


def test_history_bridge_pages_and_leaves_files_unchanged(tmp_path):
    import hashlib
    from aircraft_agent.fault_history import HistoryStore
    from aircraft_agent.fault_rules.history_reader import HistoryReader
    p=tmp_path/'a.csv';p.write_text('timestamp,x\n'+''.join(f'{i},{6}\n' for i in range(1100)))
    store=HistoryStore(tmp_path/'history')
    m=dict(dataset_id='rflymad',publisher_case='synthetic',group_id='g',data_domain='unknown')
    r=store.import_file(p,m,hashlib.sha256(p.read_bytes()).hexdigest(),units={'table/x':{'unit':'fixture_unit','evidence':'synthetic'}})
    before={str(p):p.read_bytes() for p in store.root.rglob('*') if p.is_file()}
    q=HistoryReader(store).read(r['run_id'],'s0',['x'],controller='PX4',firmware_version='fixture-commit')
    assert len(q['observations'])==1100 and q['observations'][-1]['source_row']==1099
    assert q['evidence']['topic']=='table' and q['evidence']['instance']==0
    assert q['evidence']['raw_sha256']==r['raw']['sha256']
    assert engine(tmp_path).evaluate(q)['results'][0]['status']=='MATCHED'
    assert before=={str(p):p.read_bytes() for p in store.root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('operator,value,expected',[('gt',5.,'NOT_MATCHED'),('lt',4.,'MATCHED'),('eq',5.,'MATCHED')])
def test_comparison_boundaries(tmp_path,operator,value,expected):
    c={**rule()['conditions'],'operator':operator}
    assert engine(tmp_path,rule(conditions=c)).evaluate(request((value,)))['results'][0]['status']==expected


def test_interval_inclusive_bounds(tmp_path):
    c={'kind':'interval','condition_id':'c','field':'x','threshold_ref':'t','lower_inclusive':False}
    t={'threshold_id':'t','lower':5.,'upper':7.,'unit':'fixture_unit','evidence_refs':['s'],'applicability':'synthetic'}
    e=engine(tmp_path,rule(conditions=c,threshold=[t]))
    assert e.evaluate(request((5.,)))['results'][0]['status']=='NOT_MATCHED'
    assert e.evaluate(request((7.,)))['results'][0]['status']=='MATCHED'


@pytest.mark.parametrize('kind,values,expected',[('all',(0.,),'NOT_MATCHED'),('any',(6.,),'MATCHED'),('all',(6.,),'INDETERMINATE'),('any',(0.,),'INDETERMINATE')])
def test_three_valued_unknown_child(tmp_path,kind,values,expected):
    c=rule()['conditions'];unknown={**c,'condition_id':'missing','field':'absent'}
    e=engine(tmp_path,rule(conditions={'kind':kind,'condition_id':'root','children':[c,unknown]}))
    assert e.evaluate(request(values))['results'][0]['status']==expected


def test_mutating_caller_definition_cannot_change_registered_revision(tmp_path):
    r=rule();e=engine(tmp_path,r);r['threshold'][0]['value']=99.
    assert e.evaluate(request())['results'][0]['status']=='MATCHED'


def test_invalid_threshold_bounds_and_nonfinite_rejected(tmp_path):
    from aircraft_agent.fault_rules import RuleEngine
    e=RuleEngine(tmp_path)
    for change in ({'value':float('nan')},{'lower':7.,'upper':5.}):
        r=rule();r['threshold'][0].update(change)
        with pytest.raises(ValueError):e.register_rule(r)


def test_sustained_duplicate_and_reverse_time_unknown(tmp_path):
    r=rule(conditions={'kind':'sustained','condition_id':'hold','child':rule()['conditions'],'duration_ref':'d'},duration=[{'duration_id':'d','value':1.,'max_gap':1.,'evidence_refs':['s']}])
    e=engine(tmp_path,r)
    for stamps in ([10,10],[10,9]):
        q=request()
        for row,t in zip(q['observations'],stamps):row['timestamp']=t
        assert e.evaluate(q)['results'][0]['status']=='INDETERMINATE'


def test_row_budget_never_returns_partial_match(tmp_path):
    assert engine(tmp_path).evaluate(request(max_rows=1))['results'][0]['status']=='ERROR'


def test_nonfinite_observation_is_unknown(tmp_path):
    for value in (float('nan'),float('inf')):
        assert engine(tmp_path).evaluate(request((value,)))['results'][0]['status']=='INDETERMINATE'


def test_gap_followed_by_false_preserves_unknown_support(tmp_path):
    r=rule(conditions={'kind':'sustained','condition_id':'hold','child':rule()['conditions'],'duration_ref':'d'},duration=[{'duration_id':'d','value':1.,'max_gap':1.,'evidence_refs':['s']}])
    q=request((6.,0.));q['observations'][1]['timestamp']=2000000
    assert engine(tmp_path,r).evaluate(q)['results'][0]['status']=='INDETERMINATE'


def test_nested_duration_keeps_interval_start_in_explanation(tmp_path):
    hold={'kind':'sustained','condition_id':'hold','child':rule()['conditions'],'duration_ref':'d'}
    r=rule(conditions={'kind':'all','condition_id':'root','children':[hold]},duration=[{'duration_id':'d','value':1.,'max_gap':1.,'evidence_refs':['s']}])
    result=engine(tmp_path,r).evaluate(request())['results'][0]
    assert result['trigger_time']==1000000 and result['trigger_interval_start']==0


def test_platform_independent_rule_does_not_require_firmware_identity(tmp_path):
    r=rule(applicable_flight_controller=['platform_independent'],applicable_firmware_version=None)
    assert engine(tmp_path,r).evaluate(request(controller=None,firmware_version=None))['results'][0]['status']=='MATCHED'


def test_reader_can_narrow_public_discovery_beyond_100_runs(tmp_path):
    import hashlib
    from aircraft_agent.fault_history import HistoryStore
    from aircraft_agent.fault_rules.history_reader import HistoryReader
    p=tmp_path/'a.csv';p.write_text('timestamp,x\n1,6\n')
    store=HistoryStore(tmp_path/'h');runs=[]
    for i in range(101):
        runs.append(store.import_file(p,dict(dataset_id='rflymad',publisher_case=f'synthetic/{i}',group_id=f'g{i}',data_domain='unknown'),hashlib.sha256(p.read_bytes()).hexdigest()))
    visible={r['run_id'] for r in store.search(limit=100)['results']}
    hidden=next(r for r in runs if r['run_id'] not in visible)
    q=HistoryReader(store).read(hidden['run_id'],'s0',['x'],metadata_filters={'group_id':hidden['metadata']['group_id']})
    assert q['observations'][0]['values']['x']==6.
