"""Source facts stay separate from retrieval annotations and generated text."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

SourceType = Literal[
    "fault_cases",
    "maintenance_reports",
    "accident_reports",
    "regulatory_documents",
    "time_series",
]


class FaultCase(BaseModel):
    case_id: str = ""
    source: str = ""
    source_url: str = ""
    source_id: str = ""
    publish_date: str = ""
    aircraft_type: str = ""
    engine_type: str = ""
    system: str = ""
    component: str = ""
    fault_type: str = ""
    symptoms: list[str] = Field(default_factory=list)
    failure_description: str = ""
    reported_causes: list[str] = Field(default_factory=list)
    investigation_findings: list[str] = Field(default_factory=list)
    diagnostic_methods: list[str] = Field(default_factory=list)
    corrective_actions: list[str] = Field(default_factory=list)
    original_text: str = ""
    document_id: str = ""
    page_number: int | None = None


class SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, max_length=2000)
    aircraft_type: str | None = None
    system: str | None = None
    component: str | None = None
    source_type: SourceType | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    engine_type: str | None = None
    fault_type: str | None = None
    source: str | None = None

    @field_validator("query")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


TOOL_DESCRIPTION = (
    "检索本地飞行器故障案例、维修报告、事故调查与适航资料。返回原文、URL、页码或记录ID、"
    "文档类型和检索分数。必须引用返回的citation；相似案例不是当前试验的故障结论，"
    "ASRS是未核实的报告者陈述；无结果时说明本库未找到，不能编造。"
)
