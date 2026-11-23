"""MAT provenance extension around the existing FieldApproval/InputAdapter.

No approval is created by parsing a label. This is a local reviewed registry,
not identity authentication or a cryptographic signature service.
"""
from pathlib import Path
import json
import math
from typing import Literal
from pydantic import Field,model_validator
from aircraft_agent.fault_rules.input_adapter import FieldApproval,InputAdapter
from aircraft_agent.knowledge.ingestion import canonical,write_once,digest


class MATFieldApproval(FieldApproval):
    dataset_id: Literal['uav_fd']
    original_sha256: str=Field(pattern='^[a-f0-9]{64}$')
    variable_id: str
    directory_index: int=Field(ge=0)
    field_index: int=Field(ge=0)
    field_name: str=Field(min_length=1)
    approval_status: Literal['UNKNOWN','PENDING','APPROVED','REJECTED']
    evidence: list[str]=Field(min_length=1)

    @model_validator(mode='after')
    def mat_identity(self):
        if (self.raw_sha256!=self.original_sha256 or self.variable_id!=f'{self.original_sha256}:{self.directory_index}'
            or self.topic!=self.variable_id or self.instance!=0 or self.field!=f'column_{self.field_index}'):
            raise ValueError('MAT source/column binding mismatch')
        if self.status!={'UNKNOWN':'pending','PENDING':'pending','APPROVED':'approved','REJECTED':'rejected'}[self.approval_status]:
            raise ValueError('approval status mismatch')
        if not self.reviewer.strip() or not self.source.strip() or not all(x.strip() for x in self.evidence):raise ValueError('explicit review evidence required')
        if self.status=='approved' and (not self.unit or self.unit.strip().upper()=='UNKNOWN'):
            raise ValueError('unknown unit cannot be approved')
        return self


class _BoundInputAdapter(InputAdapter):
    def __init__(self,root,approvals):
        super().__init__(root)
        self._bound=approvals

    def approvals(self):
        return [FieldApproval.model_validate({k:a[k] for k in FieldApproval.model_fields}).model_dump() for a in self._bound]


class MATApprovalRegistry:
    def __init__(self,root):self.root=Path(root)

    def register(self,record):
        a=MATFieldApproval.model_validate(record).model_dump()
        for path in (self.root/'mat_approvals').glob('*.json'):
            old=self.get(path.stem)
            keys=('dataset_id','original_sha256','variable_id','directory_index','field_index','semantic_name','controller','firmware_version')
            if all(old[k]==a[k] for k in keys) and old['approval_id']!=a['approval_id']:raise ValueError('conflicting approval binding')
        write_once(self.root/'mat_approvals'/(a['approval_id']+'.json'),canonical(dict(record=a,content_hash=digest(canonical(a)))))
        return a

    def get(self,approval_id):
        import re
        if not re.fullmatch('[A-Za-z0-9_.-]+',approval_id) or approval_id in ('.','..'):raise ValueError('unsafe approval id')
        value=json.loads((self.root/'mat_approvals'/(approval_id+'.json')).read_text())
        a=MATFieldApproval.model_validate(value['record']).model_dump()
        if a['approval_id']!=approval_id or digest(canonical(a))!=value['content_hash']:raise ValueError('approval integrity mismatch')
        return a

    def adapt(self,record,bindings,*,controller,firmware_version):
        stream=record.stream
        if stream.time_config is not None and (stream.time_config.variable_id!=stream.variable_id or stream.time_config.field_index!=stream.timestamp_field):
            return dict(status='UNSUPPORTED',reason='unbound time configuration',request=None)
        if stream.time_config is None or any(r.timestamp_raw is None or not math.isfinite(r.timestamp_raw) or not 0<=r.timestamp_raw<=2**53 or int(r.timestamp_raw)!=r.timestamp_raw for r in record.rows):
            return dict(status='UNSUPPORTED',reason='explicit safe time axis required; original rows remain available',request=None)
        approvals=[];mat_bindings={};fields={};units={}
        for semantic,(index,approval_id) in bindings.items():
            if type(index) is not int or not 0<=index<len(stream.fields):raise ValueError('missing field')
            field=stream.fields[index];key=f'column_{index}';fields[semantic]=key
            a=self.get(approval_id) if approval_id else None
            if a:
                if (a['variable_id']!=stream.variable_id or a['directory_index']!=stream.directory_index
                    or a['original_sha256']!=stream.variable_id.split(':')[0] or a['field_index']!=index
                    or a['field_name']!=field.field_name or a['semantic_name']!=semantic
                    or a['controller']!=controller or a['firmware_version']!=firmware_version):raise ValueError('approval does not bind this source/field/firmware')
                approvals.append(a)
            units[key]=a['unit'] if a else None
            mat_bindings[semantic]=a
        request=dict(controller=controller,firmware_version=firmware_version,time_unit=stream.time_config.unit,
            observations=[dict(source_row=r.source_row,timestamp=int(r.timestamp_raw),values={f'column_{i}':float(v) for i,v in enumerate(r.raw_values)}) for r in record.rows],
            units=units,evidence=dict(raw_sha256=stream.variable_id.split(':')[0],topic=stream.variable_id,instance=0,mat_bindings=mat_bindings))
        # No new unit or validity semantics: the original adapter performs gating.
        out=_BoundInputAdapter(self.root/'legacy_firmware',approvals).adapt(request,topic=stream.variable_id,instance=0,fields=fields)
        allowed=bool(bindings) and all(out['units'].get(semantic) for semantic in bindings)
        return dict(status='READY' if allowed else 'BLOCKED',request=out)
