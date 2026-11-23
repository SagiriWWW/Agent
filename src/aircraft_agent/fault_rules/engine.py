"""Deterministic sample-based evaluation with explicit unknowns."""
import copy
import math
from decimal import Decimal
from aircraft_agent.knowledge.ingestion import canonical,digest
from .models import EvaluationRequest
from .repository import Repository


class Unsupported(Exception):pass


def combine(kind,values):
    if kind=='all':return False if False in values else None if None in values else True
    return True if True in values else None if None in values else False


class RuleEngine:
    def __init__(self,root):self.repository=Repository(root)
    def register_rule(self,rule):return self.repository.register(rule)
    def enable_rule(self,rule_id,version,*,reason):return self.repository.activate(rule_id,version,True,reason)
    def disable_rule(self,rule_id,version,*,reason):return self.repository.activate(rule_id,version,False,reason)

    def evaluate(self,request):
        req=EvaluationRequest.model_validate(request).model_dump()
        active=self.repository.active()
        refs=req['rule_refs'] if req['rule_refs'] is not None else [(k,v['version']) for k,v in active.items()]
        # Include disabled revisions when no active revision of that identity exists.
        if req['rule_refs'] is None:
            refs += [(r,v) for r,v in self.repository.refs() if r not in active]
        snapshot=[self.repository.get(*ref) for ref in refs]
        results=[]
        for rule in snapshot:
            event=active.get(rule['rule_id'])
            enabled=bool(event and event['version']==rule['version'])
            result=dict(rule_id=rule['rule_id'],version=rule['version'],definition_sha256=digest(canonical(rule)),rule_snapshot=copy.deepcopy(rule),effective_enabled=enabled,activation_event=event,
                        conditions=[],trigger_time=None,trigger_interval_start=None,time_unit=req['time_unit'],evidence=copy.deepcopy(req['evidence']),confidence=None,engine_version='fault-rules-v1')
            status='INDETERMINATE';reason='required controller/version unknown'
            if not enabled:status,reason='DISABLED','revision not active'
            elif len(req['observations'])>req['max_rows']:status,reason='ERROR','row budget exceeded'
            elif req['controller'] is None and 'platform_independent' not in rule['applicable_flight_controller']:pass
            elif 'platform_independent' not in rule['applicable_flight_controller'] and req['controller'] not in rule['applicable_flight_controller']:status,reason='INAPPLICABLE','controller mismatch'
            elif rule['applicable_firmware_version'] is not None and req['firmware_version'] is not None and req['firmware_version'] not in rule['applicable_firmware_version']:status,reason='INAPPLICABLE','firmware mismatch'
            elif 'platform_independent' not in rule['applicable_flight_controller'] and (not rule['applicable_firmware_version'] or req['firmware_version'] is None):pass
            else:
                try:
                    values,starts=self._condition(rule['conditions'],rule,req,result['conditions'])
                    # A matched sample/interval remains evidence despite other unknown rows.
                    if True in values:
                        i=values.index(True);status,reason='MATCHED','observed support found'
                        result['trigger_time']=req['observations'][i]['timestamp'];result['trigger_interval_start']=starts[i]
                    elif not values or None in values:status,reason='INDETERMINATE','missing or invalid observation/threshold/unit/time support'
                    else:status,reason='NOT_MATCHED','all evaluated observations false'
                except Unsupported as e:status,reason='UNSUPPORTED',str(e)
            result.update(status=status,reason=reason,coverage=dict(rows=len(req['observations']),complete=status not in ('ERROR','UNSUPPORTED')))
            results.append(result)
        return dict(results=results,engine_version='fault-rules-v1',confidence=None)

    def _condition(self,c,rule,req,trace):
        rows=req['observations'];n=len(rows);starts=[r['timestamp'] for r in rows];kind=c['kind']
        if kind in ('baseline_deviation','relation'):raise Unsupported(kind+' is modeled but not implemented')
        detail=dict(condition_id=c['condition_id'],kind=kind)
        if kind in ('all','any'):
            children=[self._condition(x,rule,req,trace) for x in c['children']]
            values=[combine(kind,[x[0][i] for x in children]) for i in range(n)]
            for i,v in enumerate(values):
                if v is True:
                    supports=[x[1][i] for x in children if x[0][i] is True]
                    starts[i]=min(supports)  # earliest evidence used by this logical result
        elif kind=='sustained':
            child,_=self._condition(c['child'],rule,req,trace)
            duration=next(d for d in rule['duration'] if d['duration_id']==c['duration_ref'])
            detail['duration']=duration
            if duration['value'] is None or duration['max_gap'] is None or not duration['evidence_refs']:
                values=[None]*n
            else:
                factor={'s':1,'ms':1000,'us':1000000,'ns':1000000000}[req['time_unit']]
                required=Decimal(str(duration['value']))*factor;gap=Decimal(str(duration['max_gap']))*factor
                values=[];begin=None
                for i,v in enumerate(child):
                    t=rows[i]['timestamp'];dt=t-rows[i-1]['timestamp'] if i else None
                    bad=dt is not None and (dt<=0 or dt>gap)
                    if bad:begin=None
                    if v is None:begin=None;values.append(None);continue
                    if not v:begin=None;values.append(None if bad else False);continue
                    if begin is None:begin=t
                    starts[i]=begin
                    # A time anomaly itself remains unknown even when a new interval starts here.
                    values.append(None if bad else t-begin>=required)
        else:
            threshold=next(t for t in rule['threshold'] if t['threshold_id']==c['threshold_ref'])
            detail['threshold']=copy.deepcopy(threshold);detail['observations']=[]
            values=[]
            for row in rows:
                v=row['values'].get(c['field']);outcome=None
                compatible=threshold['unit'] is not None and req['units'].get(c['field'])==threshold['unit'] and bool(threshold['evidence_refs'])
                if compatible and v is not None and math.isfinite(v):
                    if kind=='comparison':
                        t=threshold['value']
                        if t is not None and math.isfinite(t):
                            outcome={'gt':lambda:v>t,'lt':lambda:v<t,'eq':lambda:v==t}[c['operator']]()
                    else:
                        lo,hi=threshold['lower'],threshold['upper']
                        if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi):
                            outcome=(v>=lo if c['lower_inclusive'] else v>lo) and (v<=hi if c['upper_inclusive'] else v<hi)
                values.append(outcome)
                detail['observations'].append(dict(source_row=row['source_row'],timestamp=row['timestamp'],value=v if v is None or math.isfinite(v) else None,unit=req['units'].get(c['field']),result=outcome))
        detail['results']=values;trace.append(detail)
        return values,starts

    def explain_result(self,report,rule_id,version):
        return copy.deepcopy(next(r for r in report['results'] if r['rule_id']==rule_id and r['version']==version))
