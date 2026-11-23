"""Strict, source-bound rule definitions. No executable expressions."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',allow_inf_nan=False)


class Evidence(Strict):
    source_id:str=Field(min_length=1)
    location:str=Field(min_length=1)
    version:str=Field(min_length=1)
    sha256:str|None=None
    license:str|None=None


class Verification(Strict):
    status:Literal['draft','pending_calibration','source_checked','software_tested','experiment_validated','deprecated']='draft'
    evidence_refs:list[str]=Field(default_factory=list)
    scope:str=Field(min_length=1)
    reviewer:str|None=None
    reviewed_at:str|None=None
    limitations:list[str]=Field(default_factory=list)


class Threshold(Strict):
    threshold_id:str=Field(min_length=1)
    value:float|None=None
    lower:float|None=None
    upper:float|None=None
    unit:str|None=None
    evidence_refs:list[str]=Field(default_factory=list)
    applicability:str=Field(min_length=1)


    @model_validator(mode='after')
    def bounds(self):
        if self.lower is not None and self.upper is not None and self.lower>self.upper:
            raise ValueError('reversed threshold bounds')
        return self


class Duration(Strict):
    duration_id:str=Field(min_length=1)
    value:float|None=Field(default=None,ge=0,allow_inf_nan=False)
    unit:Literal['s']='s'
    max_gap:float|None=Field(default=None,gt=0,allow_inf_nan=False)
    evidence_refs:list[str]=Field(default_factory=list)


class Condition(Strict):
    kind:Literal['comparison','interval','all','any','sustained','baseline_deviation','relation']
    condition_id:str=Field(min_length=1)
    field:str|None=None
    operator:Literal['gt','lt','eq']|None=None
    threshold_ref:str|None=None
    children:list['Condition']=Field(default_factory=list)
    child:'Condition | None'=None
    duration_ref:str|None=None
    lower_inclusive:bool=True
    upper_inclusive:bool=True
    baseline_ref:str|None=None

    @model_validator(mode='after')
    def shape(self):
        if self.kind in ('all','any') and not self.children:raise ValueError('empty logic')
        if self.kind=='sustained' and (self.child is None or not self.duration_ref):raise ValueError('duration child/ref required')
        if self.kind in ('comparison','interval','baseline_deviation') and (not self.field or not self.threshold_ref):raise ValueError('field/threshold required')
        if self.kind=='comparison' and not self.operator:raise ValueError('operator required')
        if self.kind not in ('all','any') and self.children:raise ValueError('unexpected children')
        if self.kind!='sustained' and self.child:raise ValueError('unexpected child')
        return self


class RuleDefinition(Strict):
    rule_id:str=Field(pattern=r'^[A-Za-z0-9_-]{1,80}$')
    rule_name:str=Field(min_length=1)
    system:Literal['power','propeller','electrical','flight_control','navigation','communication','structure']|None=None
    component:str|None=None
    fault_type:str|None=None
    rule_category:Literal['official_protection','research_diagnostic','experiential']
    source_type:Literal['px4_official','ardupilot_official','dataset_experiment','research_paper','technical_document','maintenance_case','mechanism_analysis']
    applicable_flight_controller:list[Literal['PX4','ArduPilot','platform_independent']]=Field(min_length=1)
    applicable_firmware_version:list[str]|None=None
    conditions:Condition
    threshold:list[Threshold]=Field(default_factory=list)
    duration:list[Duration]=Field(default_factory=list)
    severity:Literal['unknown','info','low','medium','high','critical']='unknown'
    evidence_sources:list[Evidence]=Field(min_length=1)
    verification_status:Verification
    version:str=Field(pattern=r'^[A-Za-z0-9_.-]{1,80}$')
    enabled:bool=False

    @model_validator(mode='after')
    def references(self):
        allowed={'official_protection':{'px4_official','ardupilot_official'},'research_diagnostic':{'dataset_experiment','research_paper'},'experiential':{'technical_document','maintenance_case','mechanism_analysis'}}
        if self.source_type not in allowed[self.rule_category]:raise ValueError('source/category mismatch')
        controller={'px4_official':'PX4','ardupilot_official':'ArduPilot'}.get(self.source_type)
        if controller and self.applicable_flight_controller!=[controller]:raise ValueError('official controller mismatch')
        ids=[e.source_id for e in self.evidence_sources]
        if len(set(ids))!=len(ids):raise ValueError('duplicate evidence')
        for values,key in ((self.threshold,'threshold_id'),(self.duration,'duration_id')):
            names=[getattr(v,key) for v in values]
            if len(set(names))!=len(names):raise ValueError('duplicate binding')
            for v in values:
                if set(v.evidence_refs)-set(ids):raise ValueError('unknown evidence reference')
        v=self.verification_status
        if set(v.evidence_refs)-set(ids):raise ValueError('unknown verification evidence')
        if v.status not in ('draft','pending_calibration') and not v.evidence_refs:raise ValueError('verification evidence required')
        seen=set()
        def walk(c,depth=0):
            if depth>12 or len(seen)>=128 or c.condition_id in seen:raise ValueError('tree limit/duplicate condition id')
            seen.add(c.condition_id)
            if c.threshold_ref and c.threshold_ref not in {t.threshold_id for t in self.threshold}:raise ValueError('unknown threshold')
            if c.duration_ref and c.duration_ref not in {d.duration_id for d in self.duration}:raise ValueError('unknown duration')
            for node in c.children:walk(node,depth+1)
            if c.child:walk(c.child,depth+1)
        walk(self.conditions)
        return self


class Observation(Strict):
    model_config=ConfigDict(strict=True,extra="forbid",allow_inf_nan=True)
    source_row:int=Field(ge=0)
    timestamp:int=Field(ge=0)
    values:dict[str,float|int|None]


class EvaluationRequest(Strict):
    controller:Literal['PX4','ArduPilot']|None=None
    firmware_version:str|None=None
    time_unit:Literal['s','ms','us','ns']
    observations:list[Observation]
    units:dict[str,str|None]
    evidence:dict
    max_rows:int=Field(default=10000,ge=1,le=100000)
    rule_refs:list[tuple[str,str]]|None=None
