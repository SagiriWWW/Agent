import copy
import pytest


def approval(**changes):
    a=dict(approval_id='synthetic-v1',controller='PX4',firmware_version='fixture',raw_sha256='a'*64,topic='battery_status',instance=0,field='voltage_v',semantic_name='battery_voltage',unit='V',status='approved',reviewer='fixture-reviewer',source='synthetic_fixture:line1',validity_source='synthetic_fixture:line2',invalid_values=[0.],validity_field='connected',scale=1.,offset=0.)
    a.update(changes);return a


def query(values=(12.,),**changes):
    q=dict(controller='PX4',firmware_version='fixture',time_unit='us',observations=[dict(source_row=i,timestamp=i*1000000,values={'voltage_v':v,'connected':1.}) for i,v in enumerate(values)],units={'voltage_v':None},evidence={'raw_sha256':'a'*64,'array_sha256':'b'*64,'topic':'battery_status','instance':0})
    q.update(changes);return q


def adapt(tmp_path,q=None,a=None):
    from aircraft_agent.fault_rules.input_adapter import InputAdapter
    adapter=InputAdapter(tmp_path);adapter.register_approval(a or approval())
    return adapter.adapt(q or query(),topic='battery_status',instance=0,fields={'battery_voltage':'voltage_v'})


def test_approved_units_and_raw_trace_without_mutation(tmp_path):
    q=query();before=copy.deepcopy(q);r=adapt(tmp_path,q)
    assert r['observations'][0]['values']['battery_voltage']==12.
    assert r['units']['battery_voltage']=='V'
    assert r['evidence']['input_transform'][0]['raw_value']==12.
    assert q==before


@pytest.mark.parametrize('value',[None,0.,float('nan'),float('inf')])
def test_invalid_or_missing_values_remain_unknown(tmp_path,value):
    r=adapt(tmp_path,query((value,)))
    assert r['observations'][0]['values']['battery_voltage'] is None
    assert r['evidence']['input_transform'][0]['reason']!='valid'


@pytest.mark.parametrize('changes',[{'status':'pending'},{'firmware_version':'other'},{'raw_sha256':'c'*64},{'controller':'ArduPilot'},{'unit':None},{'validity_source':None}])
def test_unapproved_incompatible_or_unknown_units_are_unknown(tmp_path,changes):
    r=adapt(tmp_path,a=approval(**changes))
    assert r['observations'][0]['values']['battery_voltage'] is None


def test_unknown_validity_is_not_normal(tmp_path):
    q=query();q['observations'][0]['values'].pop('connected')
    assert adapt(tmp_path,q)['observations'][0]['values']['battery_voltage'] is None


def test_immutable_approval_and_no_duplicate_semantic_mapping(tmp_path):
    from aircraft_agent.fault_rules.input_adapter import InputAdapter
    a=InputAdapter(tmp_path);a.register_approval(approval())
    with pytest.raises(ValueError):a.register_approval(approval(unit='mV'))
    with pytest.raises(ValueError):a.register_approval(approval(approval_id='another'))


def test_firmware_alias_requires_explicit_versioned_source(tmp_path):
    from aircraft_agent.fault_rules.input_adapter import InputAdapter
    a=InputAdapter(tmp_path)
    a.register_firmware('PX4','commit','release',source='synthetic tag evidence')
    assert a.resolve_firmware('PX4','commit')=='release'
    assert a.resolve_firmware('ArduPilot','commit')=='commit'
    with pytest.raises(ValueError):a.register_firmware('PX4','other','release',source='')


def test_nontrivial_conversion_needs_separate_unit_evidence(tmp_path):
    from aircraft_agent.fault_rules.input_adapter import InputAdapter
    with pytest.raises(ValueError):InputAdapter(tmp_path).register_approval(approval(scale=1000.))
    a=approval(scale=1000.,output_unit='mV',conversion_source='synthetic_fixture V to mV')
    r=adapt(tmp_path, a=a)
    assert r['units']['battery_voltage']=='mV' and r['observations'][0]['values']['battery_voltage']==12000.


def test_unit_relabel_without_conversion_evidence_is_rejected(tmp_path):
    from aircraft_agent.fault_rules.input_adapter import InputAdapter
    with pytest.raises(ValueError):InputAdapter(tmp_path).register_approval(approval(output_unit='A'))


def test_topic_identity_conflict_cannot_borrow_approval(tmp_path):
    q=query();q['evidence'].update(topic='different_topic',instance=1)
    assert adapt(tmp_path,q)['observations'][0]['values']['battery_voltage'] is None


def test_firmware_alias_does_not_replace_exact_commit(tmp_path):
    from aircraft_agent.fault_rules.input_adapter import InputAdapter
    adapter=InputAdapter(tmp_path);adapter.register_firmware('PX4','commit','release',source='synthetic')
    adapter.register_approval(approval(firmware_version='release'))
    q=query(firmware_version='commit')
    r=adapter.adapt(q,topic='battery_status',instance=0,fields={'battery_voltage':'voltage_v'})
    assert r['firmware_version']=='commit'


@pytest.mark.parametrize('change',[{'unit':'UNKNOWN'},{'validity_source':' '}])
def test_literal_unknown_or_blank_validity_is_not_approved(tmp_path,change):
    assert adapt(tmp_path,a=approval(**change))['observations'][0]['values']['battery_voltage'] is None


def test_missing_source_stream_identity_cannot_be_approved(tmp_path):
    q=query();q['evidence'].pop('topic')
    assert adapt(tmp_path,q)['observations'][0]['values']['battery_voltage'] is None
