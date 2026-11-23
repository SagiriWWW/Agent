"""Read-only workbench views over HistoryStore and previously validated MAT streams."""
import hashlib
import json
import math
import re
import statistics

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aircraft_agent.common.config import PROJECT_ROOT
from aircraft_agent.fault_history.store import HistoryStore

CATALOG = "list_flight_series"
QUERY = "query_flight_series"
DESCRIPTIONS = {
    CATALOG: "发现本地真实飞行记录。无参数列记录，run 列流，run+stream 列原字段。run 用返回的名称；stream 用返回的流标识。",
    QUERY: "读取一条飞行记录一个流一个字段的原始行和有限数统计。window 控制行页或原生时间闭区间；second_window 对同字段做双窗描述性比较。没有已核实的故障时刻。",
}
INSTRUCTIONS = """
真实飞行时序、字段、两窗口比较用 list_flight_series / query_flight_series。不要把数据集标签当作故障时刻。
需要文档解释同时调用 search_rotor_documents；此时最终 JSON claims 只写文档结论，系统另附本轮真实数据。
纯数据回复由系统按工具记录展示。明确给出记录名、流名、字段时可直接 query，不必逐级列目录；
即使目录中未找到指定字段，也用 query 对原字段名做一次精确查询，以便向用户返回 unknown_field，不能代换。
只描述窗口内原始有限值；没有物理有效性审核或单位时禁止物理量推断。
"""
MAT_REPORT_SHA = "ca5605fccf439c3e92836656384482d3fdb43743c53a2342320d9da21f033ffb"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Catalog(Strict):
    run: str | None = None
    stream: str | None = None


class Window(Strict):
    start: int | None = Field(None, ge=0, description="原始时间戳下界（含）。按行查询请省略。")
    end: int | None = Field(None, ge=0, description="原始时间戳上界（含）。按行查询请省略。")
    offset: int = Field(0, ge=0, description="时间筛选后跳过几行，无时间筛选时等于起始 source_row。")
    limit: int = Field(100, ge=1, le=1000)

    @model_validator(mode="after")
    def ordered(self):
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError("reversed time range")
        return self


class Query(Strict):
    run: str
    stream: str
    field: str
    window: Window = Field(default_factory=Window)
    second_window: Window | None = None


def inventory():
    store = HistoryStore(PROJECT_ROOT / "data/fault_history")
    result = {}
    for r in store.search(limit=100)["results"]:
        result[r["run_id"]] = dict(dataset="rflymad", run=r["run_id"], name=r["metadata"]["group_id"],
                                   label=r["metadata"]["label"], sha256=r["raw"]["sha256"], record=r)
    inventory_path = PROJECT_ROOT / "docs/fault_knowledge_3b4/REAL_VALIDATION.json"
    if not inventory_path.is_file():
        # Core releases intentionally omit private/local dataset acceptance inputs.
        return result, store
    raw = inventory_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MAT_REPORT_SHA:
        raise ValueError("MAT inventory snapshot mismatch")
    for entry in json.loads(raw)["files"]:
        f = entry["file"]
        result[f["file_id"]] = dict(dataset="uav_fd", run=f["file_id"], name=f["original_filename"],
                                     label=f["publisher_label"], sha256=f["original_sha256"], record=entry)
    return result, store


def public(run):
    return {k: v for k, v in run.items() if k != "record"}


def streams(run):
    r = run["record"]
    if run["dataset"] == "rflymad":
        return {s["stream_id"]: (f"{s['topic']}/{s['instance']}", s) for s in r["streams"]}
    timed = {s["variable_id"] for s in r["streams"]}
    return {str(d["directory_index"]): (d["variable_name"], d) for d in r["variables"] if d["variable_id"] in timed}


def choose(entries, key):
    matches = [s for i, s in entries.items() if i == key or s["name"] == key]
    return matches[0] if len(matches) == 1 else None


def mat_schema(run, variable):
    import numpy as np
    from aircraft_agent.fault_history.uav_fd_adapter import MATParser, FieldDescriptor, TimeConfig, UAVFDHistoryBridge
    from aircraft_agent.fault_knowledge.store import FaultKnowledgeStore
    base = PROJECT_ROOT / "data/external_datasets/uav_fd"
    parser = MATParser(base / "downloads/verified" / run["name"], run["sha256"])
    bridge = UAVFDHistoryBridge(parser, FaultKnowledgeStore(PROJECT_ROOT / "data/fault_knowledge"),
                                run["record"]["file"]["source_revision"], provenance_root=base)
    label_name = re.sub(r"_\d+$", "", variable["variable_name"]) + "_label"
    match = parser.find_variables(parser.file_id, label_name)
    if match["status"] != "FOUND":
        raise ValueError("unresolved MAT labels")
    index = match["variables"][0].directory_index
    labels = parser.get_variable(parser.file_id, index).value
    if any(not isinstance(x, np.ndarray) or x.size != 1 or x.dtype.kind not in "US" for x in labels.flat):
        raise ValueError("unsupported MAT labels")
    names = [str(x.flat[0]) for x in labels.flat]
    if len(names) != variable["shape"][1] or len(set(names)) != len(names):
        raise ValueError("invalid or ambiguous field schema")
    fields = tuple(FieldDescriptor(n, i, variable["dtype"]) for i, n in enumerate(names))
    config = TimeConfig("us", "us", ("3B-3 TimeUS and 3B-4 validated directory",),
                        variable["variable_id"], names.index("TimeUS"), index)
    return bridge, fields, config


def describe(rows, total, window):
    values = [r["value"] for r in rows if r["value"] is not None]
    return dict(window=window.model_dump(), matched_before_pagination=total, rows=rows,
                more=window.offset + len(rows) < total,
                statistics=dict(count=len(rows), finite=len(values), missing_or_nonfinite=len(rows)-len(values),
                                mean=statistics.fmean(values) if values else None,
                                std=statistics.pstdev(values) if values else None,
                                min=min(values, default=None), max=max(values, default=None)))


def execute(request):
    entries, store = inventory()
    if isinstance(request, Catalog) and request.run is None and request.stream is None:
        return dict(status="ok", runs=[public(r) for r in entries.values()])
    run = choose(entries, request.run)
    if not run:
        return dict(status="unknown_run", requested=request.run)
    head = public(run)
    available = streams(run)
    if isinstance(request, Catalog) and request.stream is None:
        return dict(**head, status="ok", streams={i:n for i,(n,_) in available.items()})
    selected = [(i,n,s) for i,(n,s) in available.items() if request.stream in (i,n)]
    if len(selected) != 1:
        return dict(**head, status="unknown_stream", requested=request.stream)
    sid, name, s = selected[0]
    head.update(stream=sid, stream_name=name)
    if run["dataset"] == "rflymad":
        fields = list(s["channels"])
        head.update(raw_path=run["record"]["raw"]["path"], array_sha256=s["sha256"], time_unit=s["time_unit"],
                    license=run["record"]["license"])
    else:
        bridge, descriptors, config = mat_schema(run, s)
        fields = [f.field_name for f in descriptors]
        head.update(directory_index=s["directory_index"], element_sha256=s["content_hash"], time_unit=config.unit,
                    label_directory_index=config.label_directory_index, license=run["record"]["file"]["license_reference"])
    if isinstance(request, Catalog):
        return dict(**head, status="ok", fields=fields)
    field = request.field
    if field not in fields:
        return dict(**head, status="unknown_field", requested=field, fields=fields)
    head.update(field=field, unit=(s.get("channels", {}).get(field, {}).get("unit") or "UNKNOWN"),
                unit_approval="NOT VERIFIED", physical_validity="UNKNOWN")
    windows = []
    for w in [request.window, request.second_window]:
        if w is None:
            continue
        if run["dataset"] == "rflymad":
            page = store.query(run["run"], sid, [field], **w.model_dump())
            rows = [dict(source_row=r["source_row"], timestamp=r["timestamp"], value=r["values"][field]) for r in page["rows"]]
            total = page["total_rows"]
        else:
            col = fields.index(field)
            page = bridge.query(s["directory_index"], descriptors, timestamp_index=config.field_index,
                                time_config=config, raw_start=w.start, raw_end=w.end, offset=w.offset, limit=w.limit)
            rows = [dict(source_row=r.source_row, timestamp=r.timestamp_raw,
                         value=r.raw_values[col] if math.isfinite(r.raw_values[col]) else None) for r in page["record"].rows]
            total = page["matched_rows"]
            head["column_index"] = col
        windows.append(describe(rows, total, w))
    result = dict(**head, status="ok", windows=windows)
    if len(windows) == 2:
        a,b = (v["statistics"]["mean"] for v in windows)
        result["raw_mean_delta"] = b-a if a is not None and b is not None else None
    return result


def compact(output):
    if "windows" not in output:
        return output
    return {**output, "windows":[{**w, "rows":w["rows"][:5]} for w in output["windows"]]}


def render(calls):
    lines, citations = [], []
    for pos, c in enumerate(calls):
        output = c["output"]
        citation = dict(call_id=c["call_id"], evidence_node_id=c["evidence_node_id"], arguments=c["arguments"],
                        **{k:v for k,v in output.items() if k not in {"windows","streams","runs","fields"}})
        citations.append(citation)
        citation["artifact_url"] = c["artifact_url"]
        tag = f"[D{len(citations)}]({c['artifact_url']})"
        # Leave navigation calls in the trace while showing the requested leaf results.
        if c is not calls[-1] and "windows" not in output and output.get("status") == "ok":
            if "runs" in output or any(other["output"].get("run") == output.get("run")
                                      and "stream" in other["output"] for other in calls[pos+1:]):
                continue
        if c["status"] != "complete" or output.get("status") != "ok":
            reason = {"unknown_field":"字段不存在", "unknown_stream":"未找到唯一的时序流",
                      "unknown_run":"未找到唯一的飞行记录"}.get(output.get("status"), "工具执行失败")
            lines.append(f"{tag} {reason}：{output.get('requested') or ''}。")
        elif "windows" in output:
            lines.append(f"{tag} {output['name']} · {output['stream_name']} · {output['field']}（原始值，单位 {output['unit']}）")
            for w in output["windows"]:
                rows, stats = w["rows"], w["statistics"]
                samples = '、'.join(f"行{r['source_row']}@{r['timestamp']}={r['value']}" for r in rows[:5])
                lines.append(f"时间闭区间 {w['window']['start']} 至 {w['window']['end']}（空边界表示不限），跳过 {w['window']['offset']} 行，最多 {w['window']['limit']} 行。匹配 {w['matched_before_pagination']} 行，本页 {stats['count']} 行，"
                             f"有限值 {stats['finite']}，均值 {stats['mean']}，总体标准差 {stats['std']}，"
                             f"范围 {stats['min']} 至 {stats['max']}。原生时间（{output['time_unit']}）与原值示例：{samples or '空'}")
            if "raw_mean_delta" in output:
                lines.append(f"第二窗口减第一窗口的原值均值差为 {output['raw_mean_delta']}。")
        elif "runs" in output:
            lines.append(tag+" 本地记录："+ "、".join(r["dataset"]+"/"+r["name"] for r in output["runs"])+"。这些记录的物理故障起点尚未核实。")
        elif "fields" in output:
            lines.append(tag+f" {output['name']} · {output['stream_name']} 字段："+", ".join(output["fields"]))
        elif "streams" in output:
            lines.append(tag+f" {output['name']} 时序流："+", ".join(f"{i}={n}" for i,n in output["streams"].items()))
    if any("windows" in c["output"] for c in calls):
        lines.append("统计只覆盖返回行中的有限原值。物理有效性和故障起点尚未核实。")
    return "\n".join(lines), citations

def document_payload(content):
    """A mixed reply may wrap its document JSON in prose. Publish only validated claims."""
    blocks = re.findall(r"^```json[ \t]*\n(.*?)\n```[ \t]*$", content, flags=re.MULTILINE | re.DOTALL)
    return blocks[0] if len(blocks) == 1 else content
