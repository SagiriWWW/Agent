"""Version-two contracts. The 3A FaultCase and its serialization stay untouched."""
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field


class Strict(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',allow_inf_nan=False)


class FaultCaseV2(Strict):
    title:str|None=None
    source_document_ids:list[str]|None=None
    source_dataset:str|None=None
    publisher_case_id:str|None=None
    publisher_label:str|None=None
    system:str|None=None
    component:str|None=None
    fault_type:str|None=None
    normalized_fault_type:str|None=None
    proposed_normalized_fault_type:str|None=None
    fault_injection_method:str|None=None
    flight_phase:str|None=None
    flight_conditions:dict|None=None
    platform:str|None=None
    flight_controller:str|None=None
    firmware_version:str|None=None
    sensor_configuration:dict|None=None
    observed_symptoms:list[str]|None=None
    observed_parameters:dict|None=None
    abnormal_patterns:list[str]|None=None
    diagnostic_method:list[str]|None=None
    reported_causes:list[str]|None=None
    verified_causes:list[str]|None=None
    corrective_actions:list[str]|None=None
    evidence_ids:list[str]|None=None
    source_record_ids:list[str]|None=None
    history_run_ids:list[str]|None=None
    license_reference:list[str]|None=None
    claim_evidence:dict[str,list[str]]|None=None


class Locator(Strict):
    page_number:int|None=Field(default=None,ge=1)
    section:str|None=None
    line_start:int|None=None
    column_start:int|None=None
    char_start:int|None=None
    char_end:int|None=None
    source_unit:int|None=None
    start:int|None=Field(default=None,ge=0)
    end:int|None=Field(default=None,ge=0)
    fields:list[str]|None=None


class RecordReference(Strict):
    url:str|None=None
    legacy_case_id:str|None=None
    legacy_record_sha256:str|None=None
    raw_sha256:str|None=None
    array_sha256:str|None=None
    time_unit:str|None=None
    publisher_label:str|None=None
    publisher_case_id:str|None=None
    snapshot_path:str|None=None
    snapshot_sha256:str|None=None
    rule_id:str|None=None
    rule_version:str|None=None


class LicenseReference(Strict):
    source_id:str
    source_revision:str
    license:str
    commercial_use:Literal['UNKNOWN','noncommercial_only','allowed','restricted']
    redistribution:str
    official_url:str|None=None


class ExperimentalResult(Strict):
    method:str=Field(min_length=1)
    scope:str=Field(min_length=1)
    result:Literal['supported','not_supported','inconclusive']
    supported_causes:list[str]


class Evidence(Strict):
    evidence_id:str|None=None
    evidence_type:Literal['document_excerpt','dataset_record','flight_log','official_source','rule_execution','experimental_result']
    source_id:str
    source_revision:str
    document_id:str|None=None
    document_revision:str|None=None
    chunk_id:str|None=None
    history_run_id:str|None=None
    history_stream_id:str|None=None
    source_record_id:str|None=None
    locator:Locator
    quoted_content:str|None=None
    record_reference:RecordReference|None=None
    content_hash:str
    license_reference:LicenseReference
    external_source:bool=False
    created_at:str


class ReviewEvent(Strict):
    review_event_id:str|None=None
    case_id:str
    revision:str
    reviewer:str=Field(min_length=1)
    action:Literal['approve','reject']
    timestamp:str
    reason:str=Field(min_length=1)
    evidence_ids:list[str]
    previous_status:Literal['candidate']
    new_status:Literal['approved','rejected']
    previous_event_id:str|None=None


class ScientificAssessment(Strict):
    assessment_id:str|None=None
    case_id:str
    revision:str
    assessor:str=Field(min_length=1)
    status:Literal['partially_verified','experimentally_verified']
    causes:list[str]
    evidence_ids:list[str]
    timestamp:str
    reason:str=Field(min_length=1)
