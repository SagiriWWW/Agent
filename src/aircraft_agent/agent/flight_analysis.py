"""Whole-window descriptive analysis on one verified native stream."""

import hashlib
import itertools

import numpy as np
from pydantic import Field, model_validator

from aircraft_agent.agent import flight_series as fs

NAME = "analyze_flight_stream"
DESCRIPTION = (
    "分析一个完整飞行流或指定原生时间闭区间，自动检查时间质量、分析原始值突变区间、"
    "计算同流字段的成对相关。不给 offset/limit，不用循环调用分页工具。"
)
INSTRUCTIONS = """
用户要求完整飞行分析、异常区间、联合分析或飞行分析报告时，按目标发现记录和字段，然后用 analyze_flight_stream。
可在同流一起选2至4个确切字段；只有一个相关字段时可只选一个。未指定时间时省略时间边界。
用户要求文档时另用 search_rotor_documents，最终 JSON 仅写有引用的文档结论。系统自动生成飞行分析报告。
analyze_flight_stream 已包含报告生成；完成分析和所需文档检索后直接结束，不要再调用上传文件专用的 write_report。
若指定字段缺失仍用 analyze_flight_stream 精确核查以记录证据。未知故障时刻不能切出真实故障前后；统计异常不是物理故障。仅在确实需要关联时检索知识库。
"""
MAX_ROWS = 250_000


class Request(fs.Strict):
    run: str
    stream: str
    fields: list[str] = Field(min_length=1, max_length=4)
    start: int | None = Field(None, ge=0)
    end: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def validate_selection(self):
        if (
            len(set(self.fields)) != len(self.fields)
            or self.start is not None
            and self.end is not None
            and self.start > self.end
        ):
            raise ValueError("require distinct fields and ordered bounds")
        return self


def intervals(edge, rows, times, delta):
    """Group consecutive flagged edges; end points include both observations."""
    indices = np.flatnonzero(edge)
    groups = (
        np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
        if len(indices)
        else []
    )

    def item(group):
        first, last = int(group[0]), int(group[-1]) + 1
        peak = int(group[np.argmax(np.abs(delta[group]))])
        return dict(
            first_row=int(rows[first]),
            last_row=int(rows[last]),
            start=times[first].item(),
            end=times[last].item(),
            peak_delta=float(delta[peak]),
            peak_end_row=int(rows[peak + 1]),
        )

    ranked = sorted((item(g) for g in groups), key=lambda e: -abs(e["peak_delta"]))
    return dict(
        flagged_edges=len(indices), interval_count=len(groups), strongest=ranked[:5]
    )


def summarize(rows, time, columns):
    # Native comparisons preserve timestamp ordering. Signed differences avoid uint wrap.
    valid_time = np.isfinite(time)
    dt = np.array([float(b.item() - a.item()) for a, b in zip(time[:-1], time[1:])])
    adjacent = (np.diff(rows) == 1) & valid_time[1:] & valid_time[:-1]
    positive = dt[adjacent & (dt > 0)]
    median_dt = float(np.median(positive)) if len(positive) else None
    long_gap = adjacent & (dt > 3 * median_dt) if median_dt else np.zeros(len(dt), bool)
    eligible = adjacent & (dt > 0) & ~long_gap
    quality = dict(
        nonfinite_times=int((~valid_time).sum()),
        duplicate_steps=int((adjacent & (dt == 0)).sum()),
        backward_steps=int((adjacent & (dt < 0)).sum()),
        median_positive_dt=median_dt,
        large_gap_steps=int(long_gap.sum()),
        eligible_time_edges=int(eligible.sum()),
    )
    results = {}
    for field, native in columns.items():
        if (
            native.dtype.kind in "ui"
            and len(native)
            and (int(native.max()) > 2**53 or int(native.min()) < -(2**53))
        ):
            raise ValueError(
                "integer series exceeds exact floating-point analysis range"
            )
        x = native.astype(float)
        finite = np.isfinite(x)
        values = x[finite]
        with np.errstate(invalid="ignore"):
            delta = np.diff(x)
        use = eligible & finite[1:] & finite[:-1] & np.isfinite(delta)
        d = delta[use]
        stats = dict(
            finite=len(values),
            missing_or_nonfinite=int((~finite).sum()),
            mean=float(values.mean()) if len(values) else None,
            min=float(values.min()) if len(values) else None,
            max=float(values.max()) if len(values) else None,
        )
        detection = dict(eligible_deltas=len(d), status="insufficient_pairs")
        if len(d) >= 20:
            q1, q3 = np.percentile(d, [25, 75])
            width = q3 - q1
            if width > 0:
                low, high = q1 - 3 * width, q3 + 3 * width
                detection.update(
                    status="evaluated",
                    lower=float(low),
                    upper=float(high),
                    **intervals(
                        use & ((delta < low) | (delta > high)), rows, time, delta
                    ),
                )
            else:
                detection.update(status="zero_iqr")
        results[field] = dict(statistics=stats, change_screen=detection)
    pairs = []
    for a, b in itertools.combinations(columns, 2):
        good = np.isfinite(columns[a]) & np.isfinite(columns[b])
        x, y = columns[a][good], columns[b][good]
        corr = (
            float(np.corrcoef(x, y)[0, 1])
            if len(x) >= 3 and np.ptp(x.astype(float)) and np.ptp(y.astype(float))
            else None
        )
        pairs.append(dict(fields=[a, b], paired_rows=len(x), pearson=corr))
    return quality, results, pairs


def execute(req):
    entries, store = fs.inventory()
    run = fs.choose(entries, req.run)
    if not run:
        return dict(status="unknown_run", requested=req.run)
    matches = [
        (i, n, s) for i, (n, s) in fs.streams(run).items() if req.stream in (i, n)
    ]
    if len(matches) != 1:
        return dict(status="unknown_stream", requested=req.stream)
    sid, name, s = matches[0]
    evidence = dict(**fs.public(run), stream=sid, stream_name=name)
    legacy = run["dataset"] == "rflymad"
    size = s["rows"] if legacy else s["shape"][0]
    if size > MAX_ROWS:
        return dict(
            **evidence, status="budget_exceeded", stream_rows=size, max_rows=MAX_ROWS
        )
    if legacy:
        available = list(s["channels"])
    else:
        bridge, descriptors, config = fs.mat_schema(run, s)
        available = [d.field_name for d in descriptors]
    absent = [f for f in req.fields if f not in available]
    if absent:
        return dict(
            **evidence, status="unknown_field", requested=absent, available=available
        )
    if legacy:
        with np.load(store._verify(s), allow_pickle=False) as z:
            time = z["timestamp"]
            columns = {f: z[s["channels"][f]["array"]] for f in req.fields}
        evidence.update(
            raw_path=run["record"]["raw"]["path"],
            array_sha256=s["sha256"],
            time_unit=s["time_unit"],
            license=run["record"]["license"],
            field_keys={f: s["channels"][f]["array"] for f in req.fields},
        )
    else:
        # Verify source-bound TimeUS and column labels via the established bridge.
        bridge.query(
            s["directory_index"],
            descriptors,
            timestamp_index=config.field_index,
            time_config=config,
            limit=1,
        )
        variable = bridge.parser.get_variable(
            bridge.parser.file_id, s["directory_index"]
        )
        if variable.descriptor.content_hash != s["content_hash"]:
            raise ValueError("MAT element identity mismatch")
        a = variable.value
        time = a[:, config.field_index]
        columns = {f: a[:, available.index(f)] for f in req.fields}
        evidence.update(
            directory_index=s["directory_index"],
            element_sha256=s["content_hash"],
            time_unit=config.unit,
            license=run["record"]["file"]["license_reference"],
            label_directory_index=config.label_directory_index,
            field_keys={f: available.index(f) for f in req.fields},
        )
    if len(time) != size or any(x.shape != (size,) for x in columns.values()):
        raise ValueError("stream length mismatch")
    mask = np.ones(size, bool)
    if req.start is not None:
        mask &= time >= req.start
    if req.end is not None:
        mask &= time <= req.end
    rows = np.flatnonzero(mask)
    quality, fields, pairs = summarize(
        rows, time[rows], {f: x[rows] for f, x in columns.items()}
    )
    return dict(
        **evidence,
        status="ok" if len(rows) else "empty_window",
        method="raw-adjacent-iqr-v1",
        scope="complete_selected_stream_window",
        bounds=[req.start, req.end],
        stream_rows=size,
        selected_rows=len(rows),
        source_row_range=[int(rows[0]), int(rows[-1])] if len(rows) else [],
        source_rows_sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
        time_quality=quality,
        raw_fields=fields,
        same_row_pairs=pairs,
        physical_validity="NOT VERIFIED",
    )


def report(calls):
    lines, refs = [], []
    for call in calls:
        o = call["output"]
        ref = dict(
            call_id=call["call_id"],
            evidence_node_id=call["evidence_node_id"],
            arguments=call["arguments"],
            artifact_url=call["artifact_url"],
            **{k: v for k, v in o.items() if k not in {"raw_fields", "same_row_pairs"}},
        )
        refs.append(ref)
        lines.append(f"[分析证据 A{len(refs)}]({call['artifact_url']})")
        if o.get("status") != "ok":
            lines.append(
                f"无法完成所选分析：{o.get('status','工具失败')}，请求项 {o.get('requested',call['arguments'])}。"
            )
            continue
        lines.append(
            f"原件 SHA256 `{o['sha256']}`，流 {o['stream']}，完整行选择摘要 `{o['source_rows_sha256']}`。"
        )
        q = o["time_quality"]
        lines.append(
            f"**{o['name']} · {o['stream_name']}**　完整窗口 {o['bounds']}，参与 {o['selected_rows']}/{o['stream_rows']} 行。"
            f"相邻重复时间 {q['duplicate_steps']}，倒序 {q['backward_steps']}，大间隔 {q['large_gap_steps']}，"
            f"正间隔中位数 {q['median_positive_dt']} {o['time_unit']}。"
        )
        for f, entry in o["raw_fields"].items():
            s = entry["statistics"]
            d = entry["change_screen"]
            lines.append(
                f"- {f}：有限值 {s['finite']}，缺失或非有限 {s['missing_or_nonfinite']}，原值范围 {s['min']} 至 {s['max']}，均值 {s['mean']}。"
            )
            if d["status"] == "evaluated":
                lines.append(
                    f"  相邻差分筛查：{d['eligible_deltas']} 个可用差分中 {d['flagged_edges']} 个越界，共 {d['interval_count']} 段。"
                )
                if d["strongest"]:
                    e = d["strongest"][0]
                    lines.append(
                        f"  最大绝对突变所在段为原始行 {e['first_row']}–{e['last_row']}，时间 {e['start']}–{e['end']} {o['time_unit']}，峰值差分 {e['peak_delta']}。"
                    )
            else:
                lines.append(f"  差分筛查证据不足（{d['status']}）。")
        for p in o["same_row_pairs"]:
            lines.append(
                f"- {' / '.join(p['fields'])}：同一原始行的有限值对 {p['paired_rows']} 个，Pearson r = {p['pearson']}。"
            )
    lines.append(
        "筛查阈值来自所选窗口的原始差分分布。字段单位与物理有效性未审批，候选区间及相关性不能确认故障原因。"
    )
    return "\n".join(lines), refs


def model_view(output):
    """The full receipt is persisted. Send only the strongest example per field."""
    if "raw_fields" not in output:
        return output
    fields = {}
    for name, field in output["raw_fields"].items():
        detector = dict(field["change_screen"])
        if "strongest" in detector:
            detector["strongest"] = detector["strongest"][:1]
        fields[name] = dict(statistics=field["statistics"], change_screen=detector)
    return dict(
        raw_fields=fields,
        same_row_pairs=output["same_row_pairs"],
        time_quality=output["time_quality"],
        selected_rows=output["selected_rows"],
        scope=output["scope"],
        status=output["status"],
        instruction="完整报告会自动保存；如已取得用户要求的资料，请直接给最终回答，无需 write_report。",
    )
