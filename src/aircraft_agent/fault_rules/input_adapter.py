"""Explicit reviewed input overlays. Never mutates HistoryStore or approves by name."""
import copy
import json
import math
from pathlib import Path
from typing import Literal
from pydantic import Field, model_validator
from aircraft_agent.knowledge.ingestion import canonical,digest,write_once
from .models import Strict,EvaluationRequest


class FieldApproval(Strict):
    approval_id:str=Field(pattern=r'^[A-Za-z0-9_.-]+$')
    controller:Literal['PX4','ArduPilot']
    firmware_version:str=Field(min_length=1)
    raw_sha256:str=Field(pattern='^[a-f0-9]{64}$')
    topic:str=Field(min_length=1)
    instance:int=Field(ge=0)
    field:str=Field(min_length=1)
    semantic_name:str=Field(min_length=1)
    unit:str|None=None
    status:Literal['pending','approved','rejected']='pending'
    reviewer:str=Field(min_length=1)
    source:str=Field(min_length=1)
    validity_source:str|None=None
    invalid_values:list[float]=Field(default_factory=list)
    validity_field:str|None=None
    scale:float=1.
    offset:float=0.
    output_unit:str|None=None
    conversion_source:str|None=None

    @model_validator(mode='after')
    def conversion_evidence(self):
        if (self.scale!=1. or self.offset!=0. or (self.output_unit is not None and self.output_unit!=self.unit)) and (not self.output_unit or not self.conversion_source):
            raise ValueError('conversion unit/evidence required')
        if self.output_unit and self.output_unit!=self.unit:
            allowed={('V','mV'):1000.,('mV','V'):0.001}
            if (self.unit,self.output_unit) not in allowed or self.scale!=allowed[(self.unit,self.output_unit)] or self.offset!=0.:
                raise ValueError('unsupported unit conversion')
        return self


class InputAdapter:
    def __init__(self,root):self.root=Path(root)
    def approvals(self):
        return [FieldApproval.model_validate(json.loads(p.read_text())).model_dump() for p in sorted((self.root/'approvals').glob('*.json'))]
    def register_approval(self,approval):
        a=FieldApproval.model_validate(approval).model_dump()
        keys=('controller','firmware_version','raw_sha256','topic','instance','field','semantic_name')
        for old in self.approvals():
            if all(old[k]==a[k] for k in keys) and old['approval_id']!=a['approval_id']:raise ValueError('conflicting approval binding; use separate reviewed registry')
        write_once(self.root/'approvals'/(a['approval_id']+'.json'),canonical(a))
        return digest(canonical(a))
    def register_firmware(self,controller,commit,version,*,source):
        if controller not in ('PX4','ArduPilot') or not commit or not version or not source.strip():raise ValueError('explicit firmware evidence required')
        key=digest(canonical([controller,commit]))
        write_once(self.root/'firmware'/(key+'.json'),canonical(dict(controller=controller,commit=commit,version=version,source=source)))
    def resolve_firmware(self,controller,commit):
        p=self.root/'firmware'/(digest(canonical([controller,commit]))+'.json')
        return json.loads(p.read_text())['version'] if p.exists() else commit
    def adapt(self,request,*,topic,instance,fields):
        q=EvaluationRequest.model_validate(request).model_dump()
        out=copy.deepcopy(q);out['observations']=[];out['units']={};trace=[]
        approvals=self.approvals()
        version=self.resolve_firmware(q['controller'],q['firmware_version'])
        mapping=self.root/'firmware'/(digest(canonical([q['controller'],q['firmware_version']]))+'.json')
        out['evidence']['firmware_binding']=dict(original=q['firmware_version'],resolved=version,controller=q['controller'],mapping=json.loads(mapping.read_text()) if mapping.exists() else None)
        for semantic,field in fields.items():
            matches=[a for a in approvals if a['controller']==q['controller'] and a['firmware_version']==version and a['raw_sha256']==q['evidence'].get('raw_sha256') and a['topic']==topic and a['instance']==instance and a['field']==field and a['semantic_name']==semantic]
            if len(matches)>1:raise ValueError('ambiguous approval')
            a=matches[0] if matches else None
            approved=bool(a and a['status']=='approved' and a['unit'] and a['unit'].strip().lower() not in ('unknown','') and a['validity_source'] and a['validity_source'].strip() and q['evidence'].get('topic')==topic and q['evidence'].get('instance')==instance)
            if approved and q['units'].get(field) not in (None,a['unit']):raise ValueError('input unit conflicts with approved native unit')
            out['units'][semantic]=(a['output_unit'] or a['unit']) if approved else None
            for i,row in enumerate(q['observations']):
                if len(out['observations'])<=i:out['observations'].append(dict(source_row=row['source_row'],timestamp=row['timestamp'],values={}))
                value=row['values'].get(field);reason='unapproved_or_unknown_validity';converted=None
                if approved:
                    valid=row['values'].get(a['validity_field']) if a['validity_field'] else 1
                    if value is None:reason='missing'
                    elif not math.isfinite(value):reason='nonfinite'
                    elif valid!=1:reason='invalid_or_unknown_flag'
                    elif value in a['invalid_values']:reason='official_invalid_sentinel'
                    else:
                        converted=value*a['scale']+a['offset'];reason='valid'
                        if not math.isfinite(converted):converted=None;reason='conversion_nonfinite'
                out['observations'][i]['values'][semantic]=converted
                trace.append(dict(source_row=row['source_row'],field=field,semantic_name=semantic,raw_value=value if value is None or math.isfinite(value) else str(value),converted_value=converted,reason=reason,approval=copy.deepcopy(a),approval_sha256=digest(canonical(a)) if a else None))
        out['evidence']['input_transform']=trace
        out['evidence']['quality']=dict(rows=len(q['observations']),backward_steps=sum(b['timestamp']<a['timestamp'] for a,b in zip(q['observations'],q['observations'][1:])),duplicate_adjacent=sum(b['timestamp']==a['timestamp'] for a,b in zip(q['observations'],q['observations'][1:])))
        return out
