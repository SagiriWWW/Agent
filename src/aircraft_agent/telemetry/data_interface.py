"""Bounded, source-position-aware tabular intake for conversation tools."""
import csv
import io
import re
import zipfile
from hashlib import sha256
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aircraft_agent.agent.runtime import RunStore
from aircraft_agent.common.tool_contracts import ToolInput
from aircraft_agent.common.utils import hash_json, sha256_file, write_json, read_json, to_jsonable
from aircraft_agent.telemetry.schema import infer_field_metadata

MAX_SOURCE_BYTES = 50 * 1024 * 1024
MAX_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_ROWS = 200_000
MAX_COLUMNS = 512
MAX_CELLS = 2_000_000
VERSION = "dataset_bundle_v1"


class DataInterfaceError(ValueError):
    """Safe, model-facing intake error; messages never include raw values or paths."""


class FieldMapping(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    field_id: str = Field(pattern=r"^c[0-9]{4}$")
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_.]{0,79}$")


class DataInput(ToolInput):
    action: Literal["inspect", "query", "normalize"]
    file_ids: list[str] = Field(min_length=1, max_length=8)
    stream_id: str | None = None
    field_ids: list[str] = Field(default_factory=list, max_length=20)
    mappings: list[FieldMapping] = Field(default_factory=list, max_length=100)
    sample_rows: int = Field(default=0, ge=0, le=10)
    field_offset: int = Field(default=0, ge=0, le=512)
    field_limit: int = Field(default=20, ge=1, le=40)


def _frame(rows, headers):
    if not headers or len(headers) > MAX_COLUMNS:
        raise DataInterfaceError("EMPTY_OR_TOO_WIDE: 需要表头且最多512列。")
    values = []
    for row in rows:
        if len(row) != len(headers):
            raise DataInterfaceError("RAGGED_ROWS: 行宽与表头不一致，请检查分隔符或导出格式。")
        values.append(row)
        if len(values) > MAX_ROWS or len(values) * len(headers) > MAX_CELLS:
            raise DataInterfaceError("TABLE_LIMIT: 超过20万行或200万单元格。")
    df = pd.DataFrame(values, columns=[f"c{i:04d}" for i in range(len(headers))])
    for column in df:
        series = df[column].replace("", None)
        try:
            df[column] = pd.to_numeric(series, errors="raise", dtype_backend="numpy_nullable") if series.notna().any() else series
        except (ValueError, TypeError):
            df[column] = series
    return ["" if h is None else str(h) for h in headers], df


def _tables(record):
    if record.path.stat().st_size > MAX_SOURCE_BYTES:
        raise DataInterfaceError("FILE_LIMIT: 单个源文件超过50MiB。")
    with record.path.open("rb") as handle:
        raw = handle.read(MAX_SOURCE_BYTES + 1)
    if len(raw) > MAX_SOURCE_BYTES or sha256(raw).hexdigest() != record.sha256:
        raise DataInterfaceError("SOURCE_CHANGED: 读取时源文件大小或哈希改变。")
    suffix = record.path.suffix.lower()
    if suffix == ".csv":
        text, encoding = None, None
        for candidate in ("utf-8-sig", "gb18030"):
            try:
                text, encoding = raw.decode(candidate), candidate
                break
            except UnicodeDecodeError:
                pass
        if text is None or "\x00" in text:
            raise DataInterfaceError("ENCODING: 只支持UTF-8或GB18030文本CSV。")
        try:
            delimiter = csv.Sniffer().sniff(text[:65536], delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
        try:
            reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
            headers = next(reader, [])
            headers, frame = _frame(reader, headers)
        except csv.Error:
            raise DataInterfaceError("CSV_PARSE: CSV引号或结构不合法。") from None
        yield "table", headers, frame, {"encoding": encoding, "delimiter": delimiter}
    elif suffix == ".xlsx":
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                if len(archive.infolist()) > 1000 or sum(i.file_size for i in archive.infolist()) > 32 * 1024 * 1024:
                    raise DataInterfaceError("XLSX_LIMIT: 展开量超过32MiB或1000成员。")
            from openpyxl import load_workbook
            book = load_workbook(io.BytesIO(raw), read_only=True, data_only=False)
            try:
                if len(book.worksheets) > 16:
                    raise DataInterfaceError("SHEET_LIMIT: 最多16个工作表。")
                for sheet in book.worksheets:
                    if (sheet.max_column or 0) > MAX_COLUMNS or (sheet.max_row or 0) > MAX_ROWS + 1 or (sheet.max_row or 0) * (sheet.max_column or 0) > MAX_CELLS + MAX_COLUMNS:
                        raise DataInterfaceError("TABLE_LIMIT: 工作表维度超出读取预算。")
                    rows = sheet.iter_rows(values_only=True)
                    headers = next(rows, ())
                    if not headers:
                        continue
                    headers, frame = _frame(rows, headers)
                    yield sheet.title, headers, frame, {"formula_policy": "literal_not_evaluated"}
            finally:
                book.close()
        except DataInterfaceError:
            raise
        except Exception:
            raise DataInterfaceError("XLSX_PARSE: 无法安全读取工作簿。") from None
    else:
        raise DataInterfaceError("UNSUPPORTED_FORMAT: 当前接口支持CSV/XLSX，不支持压缩包或ULog。")


def _sources(context, ids):
    if len(set(ids)) != len(ids):
        raise DataInterfaceError("DUPLICATE_SOURCE: 文件ID重复。")
    for file_id in ids:
        if file_id not in context.dataset_file_ids:
            raise DataInterfaceError("UNKNOWN_SOURCE: 只能访问当前会话的数据附件。")
        record = context.files[file_id]
        if record.path.is_symlink() or not record.path.resolve().is_relative_to(context.uploads_dir.resolve()):
            raise DataInterfaceError("SOURCE_PATH: 非法源路径。")
        if sha256_file(record.path) != record.sha256:
            raise DataInterfaceError("SOURCE_CHANGED: 附件哈希改变，拒绝读取。")
        yield record


def execute(context, args: DataInput):
    sources = list(_sources(context, args.file_ids))
    bundle_id = "bundle-" + hash_json({"version": VERSION, "sources": [(s.file_id, s.sha256) for s in sources]})[:24]
    streams, tables, cells = [], {}, 0
    for source in sources:
        for sheet, headers, frame, parsing in _tables(source):
            cells += frame.size
            if cells > MAX_CELLS or len(streams) >= 32:
                raise DataInterfaceError("BUNDLE_LIMIT: 数据包最多200万单元格、32个数据流，请缩小范围。")
            stream_id = "stream-" + hash_json([source.file_id, source.sha256, sheet])[:24]
            fields = []
            for i, (header, column) in enumerate(zip(headers, frame.columns)):
                suggestion = infer_field_metadata(header)
                series = frame[column]
                fields.append({"field_id": column, "source_column_index": i, "source_name": header,
                               "dtype": str(series.dtype), "unit": None, "semantic_status": "unconfirmed",
                               "suggestion": suggestion, "quality": {"missing_count": int(series.isna().sum())}})
            streams.append({"stream_id": stream_id, "source_id": source.file_id, "source_sha256": source.sha256,
                            "source_name": source.original_name, "sheet": sheet, "rows": len(frame), "fields": fields,
                            "time": {"column": None, "unit": None, "clock_domain": None, "alignment_status": "unverified"},
                            "parse_policy": {**parsing, "missing": "empty_cell_only", "row_order": "preserved",
                                             "numeric_conversion": "entire_column_if_parseable", "fill": "none"}})
            tables[stream_id] = (source, frame, fields)
    if not streams:
        raise DataInterfaceError("NO_STREAMS: 未找到有表头的数据流。")
    bundle = {"schema_version": VERSION, "bundle_id": bundle_id, "status": "structurally_ready_semantics_unconfirmed",
              "alignment_status": "not_aligned", "streams": streams,
              "unresolved": ["单位、时间域、标签语义尚未确认；不进行自动同步、插值、填充或因果归因。"]}
    manifest_name = bundle_id + ".json"
    write_json(context.artifacts_dir / manifest_name, bundle)
    bundle["provenance_ref"] = manifest_name
    if args.action == "inspect":
        selected = [s for s in streams if not args.stream_id or s["stream_id"] == args.stream_id]
        if not selected:
            raise DataInterfaceError("UNKNOWN_STREAM: 当前数据包无此数据流。")
        return {**bundle, "streams": [{**s, "field_count": len(s["fields"]),
                 "fields": s["fields"][args.field_offset:args.field_offset + args.field_limit],
                 "next_field_offset": args.field_offset + args.field_limit if args.field_offset + args.field_limit < len(s["fields"]) else None}
                for s in selected]}
    if args.stream_id not in tables:
        raise DataInterfaceError("UNKNOWN_STREAM: 请先inspect并使用返回的stream_id。")
    source, frame, fields = tables[args.stream_id]
    if args.action == "query":
        selected = args.field_ids
        if not selected or len(set(selected)) != len(selected) or any(f not in frame for f in selected):
            raise DataInterfaceError("INVALID_FIELDS: query需指定1至20个有效且不重复的field_id。")
        stats = {}
        for key in selected:
            series = frame[key]
            stats[key] = {"count": int(series.count()), "missing_count": int(series.isna().sum()), "dtype": str(series.dtype)}
            if pd.api.types.is_numeric_dtype(series) and series.count():
                stats[key].update(to_jsonable(series.describe().to_dict()))
        result = {"schema_version": VERSION, "bundle_id": bundle_id, "stream_id": args.stream_id,
                  "statistics": stats, "provenance_ref": manifest_name}
        if args.sample_rows:
            result["samples"] = to_jsonable(frame[selected].head(args.sample_rows).to_dict(orient="records"))
        return result
    mappings = args.mappings
    if not mappings or len({m.field_id for m in mappings}) != len(mappings) or len({m.name for m in mappings}) != len(mappings):
        raise DataInterfaceError("INVALID_MAPPING: normalize需显式提供不重复的字段ID和输出名。")
    for mapping in mappings:
        field = next((f for f in fields if f["field_id"] == mapping.field_id), None)
        if field is None or field["suggestion"].get("ignore"):
            raise DataInterfaceError("UNSAFE_FEATURE: 未知字段或疑似时间/标签字段不可作为规范化分析特征。")
        if not pd.api.types.is_numeric_dtype(frame[mapping.field_id]):
            raise DataInterfaceError("NUMERIC_FEATURES_ONLY: v1规范化仅支持数值特征；文本可query，不强制转数值。")
    output = frame[[m.field_id for m in mappings]].copy()
    output.columns = [m.name for m in mappings]
    # Round-trip literals and formula-like cells are data, never executable code.
    data = output.to_csv(index=False, lineterminator="\n").encode("utf-8")
    if len(data) > MAX_OUTPUT_BYTES:
        raise DataInterfaceError("OUTPUT_LIMIT: 规范化输出超过8MiB。")
    lineage = {"schema_version": VERSION, "bundle_id": bundle_id, "stream_id": args.stream_id,
               "source_id": source.file_id, "source_sha256": source.sha256,
               "mappings": [m.model_dump() for m in mappings], "semantics": "proposed_unverified",
               "operations": ["column_projection", "column_rename", "csv_serialization"],
               "rows_preserved": len(output), "row_mapping": "output row i maps to source data row i (zero-based)",
               "provenance_ref": manifest_name}
    lineage["output_sha256"] = sha256(data).hexdigest()
    receipt = context.artifacts_dir / ("normalized-" + hash_json(lineage)[:24] + ".json")
    if receipt.exists():
        result = read_json(receipt)
        record = context.files.get(result["dataset_id"])
        if record and record.path.is_file() and not record.path.is_symlink() and record.path.resolve().is_relative_to(context.uploads_dir.resolve()) and sha256_file(record.path) == lineage["output_sha256"]:
            return result
        raise DataInterfaceError("DERIVED_CHANGED: 已有规范化产物缺失或改变，拒绝复用。")
    record = RunStore(context.run_dir.parent).save_bytes(context, data=data,
        original_name=receipt.stem + ".csv", kind="dataset", media_type="text/csv")
    result = {"schema_version": VERSION, "dataset_id": record.file_id, "lineage": lineage,
              "summary": "规范化数据集已保存；后续分析工具必须显式使用此dataset_id。别名不是已确认物理语义。"}
    write_json(receipt, result)
    return result
