"""Independent MAT reference snapshots, not legacy CaseRepository Evidence.

No arrays persisted; every verification reconstructs the locator against the
original and revalidates the registered dataset source and optional extraction.
"""
from typing import Literal
from pydantic import BaseModel,ConfigDict
from aircraft_agent.fault_knowledge.case_models import LicenseReference
from aircraft_agent.knowledge.ingestion import digest
from .derived import encode
from .schema import FieldDescriptor,TimeConfig


class MATReference(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',frozen=True,allow_inf_nan=False)
    evidence_type: Literal['dataset_file','mat_variable','timeseries_segment']
    source_id: str
    source_revision: str
    file_sha256: str
    variable_id: str | None
    directory_index: int | None
    field_names: list[str]
    time_range: tuple[float,float] | None
    source_row_range: tuple[int,int] | None
    license_reference: LicenseReference
    locator: dict
    derived: dict | None
    content_hash: str


class EvidenceBuilder:
    def __init__(self,bridge,derived_store=None):self.bridge=bridge;self.derived_store=derived_store

    def _make(self,kind,*,index=None,page=None,field_indices=(),derived_revision=None):
        file=self.bridge.file_descriptor();p=self.bridge.parser
        d=None if index is None else p.get_variable(p.file_id,index).descriptor
        locator=dict(file=file,variable_content_hash=d.content_hash if d else None)
        names=[];time_range=None;row_range=None
        if page is not None:
            stream=page['record'].stream;rows=page['record'].rows
            if not rows or stream.timestamp_field is None or stream.time_config is None:raise ValueError('nonempty explicitly timed segment required')
            if any(type(i) is not int or not 0<=i<len(stream.fields) for i in field_indices) or not field_indices or len(set(field_indices))!=len(field_indices):raise ValueError('invalid field locator')
            names=[stream.fields[i].field_name for i in field_indices]
            row_range=(rows[0].source_row,rows[-1].source_row+1)
            if any(r.timestamp_raw is not None and __import__('math').isfinite(r.timestamp_raw) and abs(r.timestamp_raw)>2**53 for r in rows):raise ValueError('unsafe evidence time precision')
            times=[float(r.timestamp_raw) for r in rows if r.timestamp_raw is not None and __import__('math').isfinite(r.timestamp_raw)]
            time_range=(min(times),max(times)) if times else None
            locator.update(query=page['query'],field_indices=list(field_indices),source_rows=[r.source_row for r in rows],
                time_range_unit=stream.time_config.unit,row_range_convention='zero-based half-open envelope; exact rows in source_rows')
        derived=None
        if derived_revision:
            if self.derived_store is None:raise ValueError('derived store required')
            _,m=self.derived_store.read(p,derived_revision)
            if index is not None and m['identity']['variable_id']!=d.variable_id:raise ValueError('derived variable binding mismatch')
            derived=dict(revision=derived_revision,array_sha256=m['array_sha256'],manifest_content_hash=m['content_hash'])
        locator=__import__('json').loads(encode(locator))
        payload=dict(evidence_type=kind,source_id=file['source_id'],source_revision=file['source_revision'],file_sha256=p.file_id,
            variable_id=d.variable_id if d else None,directory_index=index,field_names=names,time_range=time_range,
            source_row_range=row_range,license_reference=file['license_reference'],locator=locator,derived=derived)
        return MATReference(**payload,content_hash=digest(encode(payload)))

    def file(self,*,derived_revision=None):return self._make('dataset_file',derived_revision=derived_revision)

    def variable(self,directory_index,*,derived_revision=None):return self._make('mat_variable',index=directory_index,derived_revision=derived_revision)

    def _page(self,spec):
        return self.bridge.replay(spec)

    def segment(self,page,field_indices,*,derived_revision=None):
        # Never trust caller-supplied row values or source identities.
        actual=self._page(page['query'])
        if page['record'].stream!=actual['record'].stream:raise ValueError('segment stream binding mismatch')
        return self._make('timeseries_segment',index=actual['record'].stream.directory_index,page=actual,field_indices=field_indices,derived_revision=derived_revision)

    def verify(self,reference):
        if not isinstance(reference,MATReference):raise ValueError('MATReference required')
        revision=reference.derived['revision'] if reference.derived else None
        if reference.evidence_type=='dataset_file':actual=self.file(derived_revision=revision)
        elif reference.evidence_type=='mat_variable':actual=self.variable(reference.directory_index,derived_revision=revision)
        else:
            page=self._page(reference.locator['query'])
            actual=self.segment(page,reference.locator['field_indices'],derived_revision=revision)
        if actual.model_dump()!=reference.model_dump():raise ValueError('evidence hash/locator/source mismatch')
        return True
