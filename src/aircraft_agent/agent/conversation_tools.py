"""Conversation adapters for the existing local dataset and report tools."""
import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aircraft_agent.agent import flight_analysis, flight_diagnosis, flight_series, rotor_documents
from aircraft_agent.common.models import RuleCard
from aircraft_agent.common.tool_contracts import CORE_TOOL_CONTRACTS, ProfileDatasetInput
from aircraft_agent.common.utils import read_json, write_json
from aircraft_agent.tools.executor import ToolExecutor
from aircraft_agent.telemetry import data_interface
from aircraft_agent.knowledge.models import SearchInput, TOOL_DESCRIPTION


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class OutlierInput(ProfileDatasetInput):
    method: Literal["iqr", "zscore"] = "iqr"
    columns: list[str] | None = None


class CorrelationInput(ProfileDatasetInput):
    top_n: int = Field(default=20, ge=1, le=50)


class VisualizationInput(StrictInput):
    max_items: int = Field(default=8, ge=1, le=12)


UPLOAD_MODELS = {name: pair[0] for name, pair in CORE_TOOL_CONTRACTS.items()}
UPLOAD_MODELS.update(list_attachments=StrictInput, check_missing_values=ProfileDatasetInput,
                     detect_outliers=OutlierInput, compute_correlations=CorrelationInput,
                     build_visualizations=VisualizationInput)
UPLOAD_MODELS["data_interface"] = data_interface.DataInput
UPLOAD_MODELS["search_fault_knowledge"] = SearchInput
UPLOAD_MODELS[flight_diagnosis.NAME] = flight_diagnosis.Request
UPLOAD_MODELS[flight_analysis.NAME] = flight_analysis.Request
UPLOAD_MODELS[rotor_documents.NAME] = rotor_documents.Search
UPLOAD_MODELS.update({flight_series.CATALOG: flight_series.Catalog, flight_series.QUERY: flight_series.Query})
DESCRIPTIONS = {
    **flight_series.DESCRIPTIONS,
    flight_diagnosis.NAME: flight_diagnosis.DESCRIPTION,
    flight_analysis.NAME: flight_analysis.DESCRIPTION,
    rotor_documents.NAME: rotor_documents.DESCRIPTION,
    "search_fault_knowledge": TOOL_DESCRIPTION,
    "data_interface": "统一数据接入工具。inspect(file_ids)保留列位置并返回CSV或XLSX各工作表的数据流、field_id及未确认语义；可用stream_id、field_offset、field_limit分页。query需stream_id和field_ids，返回有限统计、默认不传原始行；normalize需stream_id及mappings[{field_id,name}]，仅投影重命名数值特征并保存可供其他工具使用的dataset_id。禁止自动填充、猜单位、同步、拼表；映射歧义先问用户。",
    "list_attachments": "列出本会话附件的file_id、类型、名称和哈希。使用用户指定的数据集ID，多个附件不明确时询问用户。",
    "profile_dataset": "对上传数据执行真实数据画像，返回行列数、字段、缺失和统计摘要。",
    "parse_rule_library": "解析本会话上传的规则文件，不改写规则。",
    "apply_rules": "用上传的规则库对指定数据集执行现有确定性规则。需要规则附件，不可编造阈值。",
    "check_missing_values": "检查上传数据的缺失值。",
    "detect_outliers": "对上传数据执行IQR或zscore离群检测；统计异常不等于物理故障。",
    "compute_correlations": "计算上传数据数值列的Pearson相关性。",
    "build_visualizations": "基于本会话已执行的分析生成图表；应先执行画像或分析工具。",
    "validate_analysis": "校验已执行分析的证据和规则结果；按当前任务指定required_tools，strict=true。不代表诊断真值验证。",
    "write_report": "基于已经实际完成的工具结果生成HTML/Markdown报告；无结果时不能生成，不能代替分析。",
}


def restore(context):
    path = context.artifacts_dir / "chat_tool_context.json"
    if path.exists():
        value = read_json(path)
        context.dataset_profiles = value.get("dataset_profiles", {})
        context.tool_results = value.get("tool_results", [])
        context.rules = [RuleCard(**rule) for rule in value.get("rules", [])]


def persist(context):
    write_json(context.artifacts_dir / "chat_tool_context.json", {
        "dataset_profiles": context.dataset_profiles, "tool_results": context.tool_results,
        "rules": [rule.to_dict() for rule in context.rules],
    })


def attachments(context):
    derived = {}
    for path in context.artifacts_dir.glob("normalized-*.json"):
        receipt = read_json(path)
        if isinstance(receipt, dict) and receipt.get("dataset_id") and receipt.get("lineage"):
            derived[receipt["dataset_id"]] = receipt["lineage"]
    return [{"file_id": f.file_id, "name": f.original_name, "kind": f.kind,
             "bytes": f.size_bytes, "sha256": f.sha256,
             "origin": "derived" if f.file_id in derived else "uploaded",
             "lineage": derived.get(f.file_id)} for f in context.files.values()]


def execute(context, name, arguments):
    args = UPLOAD_MODELS[name].model_validate(arguments).model_dump(exclude_unset=True)
    # Version belongs to the validated envelope, not legacy function kwargs.
    args.pop("schema_version", None)
    if name == flight_diagnosis.NAME:
        return flight_diagnosis.execute(flight_diagnosis.Request.model_validate(arguments))
    if name == flight_analysis.NAME:
        return flight_analysis.execute(flight_analysis.Request.model_validate(arguments))
    if name in flight_series.DESCRIPTIONS:
        return flight_series.execute(UPLOAD_MODELS[name].model_validate(arguments))
    if name == rotor_documents.NAME:
        return rotor_documents.search(**args)
    if name == "search_fault_knowledge":
        return ToolExecutor(context).execute(name, args, record=False)
    if name == "data_interface":
        return data_interface.execute(context, data_interface.DataInput.model_validate(arguments))
    if name == "list_attachments":
        return {"attachments": attachments(context)}
    for record in context.files.values():
        if record.path.is_symlink() or not record.path.resolve().is_relative_to(context.uploads_dir.resolve()):
            raise ValueError("附件路径不允许")
        if hashlib.sha256(record.path.read_bytes()).hexdigest() != record.sha256:
            raise ValueError("附件哈希已变化，拒绝使用")
    if "dataset_id" in UPLOAD_MODELS[name].model_fields and not args.get("dataset_id") and len(context.dataset_file_ids) > 1:
        raise ValueError("多个数据集时必须指定dataset_id")
    if args.get("dataset_id") and args["dataset_id"] not in context.dataset_file_ids:
        raise ValueError("dataset_id不属于本会话，拒绝回退到其他附件")
    if name in {"parse_rule_library", "apply_rules"}:
        if not args.get("rule_file_id") and len(context.rule_file_ids) > 1:
            raise ValueError("多个规则库时必须指定rule_file_id")
        if args.get("rule_file_id") and args["rule_file_id"] not in context.rule_file_ids:
            raise ValueError("rule_file_id不属于本会话")
        if name == "apply_rules":
            # The legacy executor caches rules; explicitly bind this invocation to its rule file.
            context.rules = []
    if name == "write_report" and not any(r.get("tool") in {"profile_dataset", "apply_rules", "detect_outliers"} for r in context.tool_results):
        raise ValueError("尚无可用于报告的数据分析结果")
    return ToolExecutor(context).execute(name, args, record=False)


def model_view(name, output, artifact_url):
    if name == flight_diagnosis.NAME and "status" in output:
        return flight_diagnosis.view(output)
    if name == flight_analysis.NAME:
        return flight_analysis.model_view(output)
    if name in flight_series.DESCRIPTIONS:
        return flight_series.compact(output)
    if name == rotor_documents.NAME and "hits" in output:
        return rotor_documents.model_view(output)
    value = json.loads(json.dumps(output, ensure_ascii=False, default=str))
    omissions = []
    if name == "profile_dataset":
        profile = value.get("profile", {})
        for key in ("sample_rows",):
            if key in profile:
                profile.pop(key)
                omissions.append("profile." + key)
        for column in profile.get("column_profiles", []):
            for key in ("sample_values", "top_values"):
                if key in column:
                    column.pop(key)
                    omissions.append("column_profiles." + key)
    envelope = {"result": value, "full_result": artifact_url, "omitted_fields": sorted(set(omissions))}
    if len(json.dumps(envelope, ensure_ascii=False).encode()) > 24000:
        if name == "data_interface" and "streams" in value:
            return {"bundle_id": value["bundle_id"], "schema_version": value["schema_version"],
                    "streams": [{k: s[k] for k in ("stream_id", "source_id", "sheet", "rows", "field_count")} for s in value["streams"]],
                    "full_result": artifact_url, "details_omitted": True,
                    "instruction": "字段已省略；用inspect指定单个stream_id及field_limit<=10分页读取，不能猜测字段。"}
        return {"summary": value.get("summary", "结果超出单次反馈大小，完整结果已保存"),
                "full_result": artifact_url, "details_omitted": True,
                "instruction": "不能假装已读取省略内容，请要求用户缩小字段或任务范围。"}
    return envelope
