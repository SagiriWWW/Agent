"""Nullable source facts, separate from generated storage identities."""
from typing import Literal
from pydantic import BaseModel,ConfigDict


class Model(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',allow_inf_nan=False)


class Document(Model):
    document_id:str|None=None
    title:str|None=None
    document_type:str|None=None
    source:str|None=None
    source_url:str|None=None
    version:str|None=None
    publication_date:str|None=None
    retrieval_date:str|None=None
    language:str|None=None
    license:str|None=None
    content_hash:str|None=None
    original_file_path:str|None=None
    ingestion_status:str|None=None


class KnowledgeChunk(Model):
    chunk_id:str|None=None
    document_id:str|None=None
    chunk_index:int|None=None
    section:str|None=None
    page_number:int|None=None
    content:str|None=None
    metadata:dict|None=None
    content_hash:str|None=None


class FaultCase(Model):
    case_id:str|None=None
    source_document_id:str|None=None
    source_record_id:str|None=None
    system:str|None=None
    component:str|None=None
    fault_type:str|None=None
    symptoms:list[str]|None=None
    flight_phase:str|None=None
    observed_parameters:dict|None=None
    diagnostic_method:list[str]|None=None
    reported_causes:list[str]|None=None
    corrective_actions:list[str]|None=None
    verification_status:str|None=None
    evidence:list[dict]|None=None


class Source(Model):
    source_id:str
    source_type:Literal['official_document','research_paper','experimental_dataset','maintenance_case','technical_manual']
    official_url:str|None=None
    version:str|None=None
    retrieval_date:str|None=None
    license:str='UNKNOWN'
    commercial_use:Literal['UNKNOWN','noncommercial_only','allowed','restricted']='UNKNOWN'
    redistribution:str='UNKNOWN'
