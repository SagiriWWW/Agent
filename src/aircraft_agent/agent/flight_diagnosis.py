"""Read-only evidence review of propulsion telemetry and battery protection hypotheses."""

import re
from typing import Literal

import numpy as np

from pydantic import Field
from aircraft_agent.agent import (
    flight_analysis as analysis,
    flight_series as fs,
    rotor_documents as docs,
)

NAME = "review_flight_hypotheses"
DESCRIPTION = "针对具体飞行做差异诊断报告，复核转速突变的同行电流/电压、备选工况解释和电池保护条件。自动检索飞控资料并生成报告。"
INSTRUCTIONS = """
用户问电机异常是否足以确诊、故障假设、反证、是否触发低电量保护或需要故障诊断报告时使用 review_flight_hypotheses。
用户要求检查指定电调通道的运行情况时，用同一工具核查该通道。单纯取数或询问统计量仍使用数据查询工具。
run 从飞行目录选择，记录不明确时先澄清。slot 是日志 ESC 通道号，机上电机编号 M1–M6 必须传 physical_motor，不得换算为 slot。
此工具已完成检索、行级核查和报告生成，调用后直接结束，无需 write_report。
"""


class Request(fs.Strict):
    run: str
    focus: Literal["propulsion", "battery"] = Field(
        description="propulsion 同时检查动力与供电备选解释；battery 单独检查电池保护。给出 ESC slot 时核查该 ESC 及供电。"
    )
    slot: int | None = Field(
        None, ge=0, le=7, description="日志通道；未指定则核查该记录中登记的全部转速通道"
    )
    physical_motor: str | None = Field(None, max_length=64)


# Only these reviewed 3A chunks can supply predicates. A re-ingested revision
# must be reviewed again before it can contribute a mechanism.
PX4_CAPACITY = "f35dc4b53d06167e798f0efc22bbec6b1acb28f55c7cfb012b954e5c5afeec1b"
PX4_SETTING = "bbac9af792c654c6a2d84b096470f78cc02a33121d76f2449afaffbb2ee6021f"
AP_THRESHOLD = "74ec350518ae43c3130639346041bd531c82dbe8dcf38bef204aee4b2c5a6602"
AP_TIMER = "7370ea5d7d6c6073b2d7e0c9d70150ae906bb39d498f7be9c1f46043274b6bd1"
AP_VOLTAGE = "946be662c9a70f93f6fe4bb2b0c81bd88bbf9d9aa683503c4a77c18b878222b6"


def channels(run):
    result = {}
    for _, (name, entry) in fs.streams(run).items():
        if run["dataset"] == "uav_fd":
            match = re.fullmatch(r"ESC_(\d+)", name)
            if match:
                result[int(match[1])] = (name, ["RPM", "Curr", "Volt"])
        elif name == "esc_status/0":
            for field in entry["channels"]:
                match = re.fullmatch(r"esc\[(\d+)\]\.esc_rpm", field)
                if match:
                    prefix = field.rsplit(".", 1)[0]
                    result[int(match[1])] = (
                        name,
                        [
                            f"{prefix}.{f}"
                            for f in ("esc_rpm", "esc_current", "esc_voltage")
                            if f"{prefix}.{f}" in entry["channels"]
                        ],
                    )
    return result


def edge_check(receipt):
    """Re-read each field at the same two original rows as the strongest target edge."""
    fields = list(receipt["raw_fields"])
    screen = receipt["raw_fields"][fields[0]]["change_screen"]
    groups = screen.get("strongest") or []
    if not groups:
        return dict(status="no_testable_edge", detector_status=screen["status"])
    peak = groups[0]["peak_end_row"]
    observations = {}
    times = None
    for field in fields:
        page = fs.execute(
            fs.Query(
                run=receipt["run"],
                stream=receipt["stream"],
                field=field,
                window=fs.Window(offset=peak - 1, limit=2),
            )
        )
        rows = page["windows"][0]["rows"]
        if (
            page["sha256"] != receipt["sha256"]
            or page.get("array_sha256", page.get("element_sha256"))
            != receipt.get("array_sha256", receipt.get("element_sha256"))
            or [r["source_row"] for r in rows] != [peak - 1, peak]
        ):
            raise ValueError("edge identity mismatch")
        timestamps = [r["timestamp"] for r in rows]
        if times is not None and timestamps != times:
            raise ValueError("unaligned source rows")
        times = timestamps
        before, after = (r["value"] for r in rows)
        delta = after - before if before is not None and after is not None else None
        detector = receipt["raw_fields"][field]["change_screen"]
        outside = None
        if delta is not None and detector["status"] == "evaluated":
            outside = delta < detector["lower"] or delta > detector["upper"]
        observations[field] = dict(
            before=before, after=after, delta=delta, outside_own_fence=outside
        )
    if observations[fields[0]]["delta"] != groups[0]["peak_delta"]:
        raise ValueError("peak replay mismatch")
    return dict(
        status="observed",
        source_rows=[peak - 1, peak],
        timestamps=times,
        fields=observations,
    )


def assess_edge(edge, current):
    """A falsifiable narrow hypothesis, distinct from a physical diagnosis."""
    if edge["status"] != "observed":
        return "INDETERMINATE", "没有可供复核的主字段候选边。"
    obs = edge["fields"].get(current, {})
    flag = obs.get("outside_own_fence")
    if flag is True:
        return (
            "CONTRADICTED",
            "同一对原始行的电流差分也越过其自身围栏，反驳“该边仅转速越界”。",
        )
    if flag is False:
        return (
            "CONSISTENT",
            "该边电流差分位于其自身围栏内；只在这两个字段和这一对行上符合孤立转速越界。",
        )
    return "INDETERMINATE", "缺少可评估的同行电流差分或基线。"


AP_HUD = "d3dd637730588120052c9a07634380028b4d483055a7b7a81abbfb1166d00038"


def battery_messages(run):
    """Check MSG1 cells; record native times without assuming cross-stream synchronization."""
    from aircraft_agent.fault_history.uav_fd_adapter import (
        MATParser,
        UAVFDHistoryBridge,
    )
    from aircraft_agent.fault_knowledge.store import FaultKnowledgeStore

    root = fs.PROJECT_ROOT / "data/external_datasets/uav_fd"
    parser = MATParser(root / "downloads/verified" / run["name"], run["sha256"])
    bridge = UAVFDHistoryBridge(
        parser,
        FaultKnowledgeStore(fs.PROJECT_ROOT / "data/fault_knowledge"),
        run["record"]["file"]["source_revision"],
        provenance_root=root,
    )
    file = bridge.file_descriptor()
    match = parser.find_variables(parser.file_id, "MSG1")
    if match["status"] != "FOUND":
        return dict(status="unavailable", entries_checked=0, matches=[])
    d = match["variables"][0]
    cells = parser.get_variable(parser.file_id, d.directory_index).value
    checked = 0
    matches = []
    for index in np.ndindex(cells.shape):
        cell = cells[index]
        if (
            not isinstance(cell, np.ndarray)
            or not cell.dtype.hasobject
            or cell.size != 3
        ):
            continue
        kind, time, message = cell.flat
        if not all(
            isinstance(x, np.ndarray) and x.size == 1 for x in (kind, time, message)
        ):
            continue
        if (
            kind.item() != "MSG"
            or message.dtype.kind not in "US"
            or time.dtype.kind not in "uif"
        ):
            continue
        checked += 1
        text = str(message.item())
        if re.search(r"battery.*(?:low|failsafe)|low battery", text, re.I):
            matches.append(dict(cell=list(index), timestamp_raw=time.item(), text=text))
    return dict(
        status="complete" if checked == cells.size else "partial",
        entries_checked=checked,
        entries_total=cells.size,
        matches=matches,
        raw_sha256=file["original_sha256"],
        variable_id=d.variable_id,
        element_sha256=d.content_hash,
    )


def mechanism(run, focus, observations):
    record = run["record"]
    px4 = record.get("firmware", {}).get("sys_name") == "PX4"
    identities = (
        record.get("file", {})
        .get("firmware_identity", {})
        .get("reported_identities", [])
    )
    arducopter = any(name.startswith("ArduCopter ") for name in identities)
    term = (
        "ESC motor RPM change"
        if focus == "propulsion"
        and any(x["edge"]["status"] == "observed" for x in observations)
        else "battery monitoring"
    )
    if px4:
        queries = [f"PX4 {term} battery capacity drops warning BAT_LOW_THR"]
        predicates = {PX4_CAPACITY: "remaining", PX4_SETTING: "BAT_LOW_THR"}
    elif arducopter:
        queries = [
            f"ArduPilot {term} BATT_LOW_VOLT voltage drops below BATT_LOW_TIMER",
            "ArduPilot BATT_FS_VOLTSRC sag corrected voltage",
            "ArduPilot battery failsafe ground stations HUD Low Battery message",
        ]
        predicates = {
            AP_THRESHOLD: "BATT_LOW_VOLT",
            AP_TIMER: "BATT_LOW_TIMER",
            AP_VOLTAGE: "BATT_FS_VOLTSRC",
            AP_HUD: "ground_station_HUD",
        }
    else:
        queries, predicates = [], {}
    candidates = []
    evidence = {}
    for q in queries:
        hits = docs.search(q)["hits"]
        candidates.append(dict(query=q, ranked_chunks=[h["chunk_id"] for h in hits]))
        for h in hits:
            cid = h["chunk_id"]
            if cid in predicates and cid not in evidence:
                evidence[cid] = {
                    k: v for k, v in h.items() if k not in {"content", "spans", "ref"}
                } | dict(quote=h["content"], requirement=predicates[cid])
    observed_fields = sorted(
        {f for item in observations for f in item["analysis"].get("raw_fields", {})}
    )
    checks = []
    messages = battery_messages(run) if AP_HUD in evidence else None
    for cid, c in evidence.items():
        key = c["requirement"]
        if key == "remaining" and key in observed_fields:
            reason = "有 remaining 原值，容量语义、有效性及与阈值同尺度的换算尚未审批。"
        elif key == "ground_station_HUD":
            reason = "按文档提示检索板载 MSG1。地面站 HUD 显示和遥测链路状态仍须地面端日志核实。"
        elif key == "BATT_FS_VOLTSRC":
            reason = "ESC 端 Volt 不能直接代替电池监测器选择的原始或压降修正电压；尚缺来源绑定。"
        elif key == "remaining":
            reason = "当前 ESC 观测没有电池剩余容量输入。"
        else:
            reason = f"本次分析证据未绑定该飞行的 {key} 有效配置值。"
        checks.append(dict(chunk_id=cid, input=key, status="UNKNOWN", reason=reason))
    return dict(
        onboard_messages=messages,
        queries=candidates,
        citations=list(evidence.values()),
        checks=checks,
        observed_fields=observed_fields,
        verdict="INDETERMINATE" if evidence else "NO_REVIEWED_SOURCE",
        firmware_applicability="NOT VERIFIED",
        hypothesis="电池保护动作是所述现象的解释",
        missing="需匹配固件的参数快照、获批电池输入与同步的保护/模式事件。",
    )


def execute(req):
    run = fs.choose(fs.inventory()[0], req.run)
    if not run:
        return dict(status="unknown_run", requested=req.run)
    focus = "propulsion" if req.slot is not None else req.focus
    o = dict(
        **fs.public(run),
        focus=focus,
        physical_cause=None,
        firmware=run["record"].get("firmware")
        or run["record"].get("file", {}).get("firmware_identity"),
    )
    if req.physical_motor is not None:
        return dict(
            **o,
            status="unverified_wiring",
            requested=req.physical_motor,
            missing="需要该机接线表和通道验证；不能由发布者文件名确定物理电机。",
        )
    if focus == "propulsion":
        mapping = channels(run)
        chosen = (
            mapping
            if req.slot is None
            else {req.slot: mapping[req.slot]} if req.slot in mapping else {}
        )
        selections = list(chosen.values())
    else:
        selections = (
            [("battery_status/0", ["remaining", "warning", "voltage_filtered_v"])]
            if run["dataset"] == "rflymad"
            else []
        )
    if not selections and not (focus == "battery" and run["dataset"] == "uav_fd"):
        return dict(
            **o, status="missing_bound_stream", missing="没有满足该请求的已绑定时序流。"
        )
    observations = []
    for stream, fields in selections:
        receipt = analysis.execute(
            analysis.Request(run=run["run"], stream=stream, fields=fields)
        )
        if receipt["status"] != "ok":
            return dict(**o, status=receipt["status"], detail=receipt)
        edge = edge_check(receipt)
        hypotheses = []
        if focus == "propulsion":
            current = next(
                (f for f in fields if f.endswith("esc_current") or f == "Curr"), None
            )
            status, explanation = assess_edge(edge, current)
            hypotheses = [
                dict(
                    name="在 RPM 与电流两列中，最强转速边仅 RPM 越界",
                    status=status,
                    basis=explanation,
                ),
                dict(
                    name="操纵指令或负载工况改变",
                    status="UNRESOLVED",
                    basis="缺少与这对原始行对齐并经标定的指令、负载与工况记录。",
                ),
                dict(
                    name="电机或桨叶机械异常",
                    status="UNRESOLVED",
                    basis="转速和电流的联合变化缺乏原因特异性；需独立检验、接线映射与受控对照。",
                ),
            ]
        else:
            warning = receipt["raw_fields"]["warning"]["statistics"]
            changed = (
                None
                if warning["finite"] != receipt["selected_rows"]
                else warning["min"] != warning["max"]
            )
            hypotheses = [
                dict(
                    name="窗口内 warning 原始编码发生切换",
                    status={
                        True: "SUPPORTED",
                        False: "CONTRADICTED",
                        None: "INDETERMINATE",
                    }[changed],
                    basis=f"warning 有限行 {warning['finite']}，范围 {warning['min']} 至 {warning['max']}；枚举含义未经本次核验。",
                ),
                dict(
                    name="负载或容量估计更新",
                    status="UNRESOLVED",
                    basis="需要同期功率、估计器状态和电池标定记录区分解释。",
                ),
            ]
        observations.append(dict(analysis=receipt, edge=edge, hypotheses=hypotheses))
    return dict(
        **o,
        status="reviewed",
        observations=observations,
        mechanism=mechanism(run, focus, observations),
    )


def view(o):
    return dict(
        status=o["status"],
        physical_cause=None,
        missing=o.get("missing"),
        checked=[
            dict(
                stream=x["analysis"]["stream_name"],
                rows=x["analysis"]["selected_rows"],
                edge=x["edge"],
                hypotheses=x["hypotheses"],
            )
            for x in o.get("observations", [])
        ],
        mechanism=o.get("mechanism", {}).get("verdict"),
        report_ready=True,
        instruction="已复读原始行、核对文档条件，诊断报告将在本轮结束时自动展示。",
    )


def field_label(field):
    labels = {"RPM": "转速", "Curr": "电流", "Volt": "电压",
              "esc_rpm": "转速", "esc_current": "电流", "esc_voltage": "电压",
              "remaining": "剩余电量", "warning": "告警编码", "voltage_filtered_v": "滤波电压"}
    return labels.get(field.rsplit(".", 1)[-1], field)


def reading(value):
    return "缺失" if value is None else format(value, ".8g")


def observation_summary(ob):
    a, edge = ob["analysis"], ob["edge"]
    field = next(iter(a["raw_fields"]))
    label = field_label(field)
    screen = a["raw_fields"][field]["change_screen"]
    lines = [f"### {a['stream_name']} · {a['selected_rows']} 行"]
    if edge["status"] == "observed":
        first, last = edge["source_rows"]
        v = edge["fields"][field]
        direction = "上升" if v["delta"] > 0 else "下降"
        lines.append(f"**值得关注**：{label}共出现 {screen['interval_count']} 个候选变化区间。"
                     f"最明显的一次在原始行 {first} → {last}，"
                     f"从 {reading(v['before'])} {direction}至 {reading(v['after'])}。")
        table = ["| 字段 | 变化前 | 变化后 | 与本字段平时的相邻变化相比 |",
                 "|---|---:|---:|---|"]
        for f, val in edge["fields"].items():
            verdict = {True: "变化突出", False: "在筛查范围内", None: "无法比较"}[val["outside_own_fence"]]
            table.append(f"| {field_label(f)}（`{f}`） | {reading(val['before'])} | {reading(val['after'])} | {verdict} |")
        lines.append("\n".join(table))
        start, end = edge["timestamps"]
        lines.append(f"日志时间：{start} → {end} {a['time_unit']}。表中使用日志原值，比较基准取自本次记录。")
    elif screen["status"] == "evaluated":
        lines.append(f"**筛查结果**：在可用的相邻采样点中，{label}没有出现超过本次统计范围的变化。")
    elif screen["status"] == "zero_iqr":
        stats = a["raw_fields"][field]["statistics"]
        lines.append(f"**数据不足**：{label}的相邻变化过于集中（四分位距为零），无法建立筛查范围。")
        if label == "转速" and stats["finite"] and stats["min"] == stats["max"] == 0:
            lines.append("转速字段的有限原始读数全部为零。请核对通道启用状态和遥测有效性，无法据此判断电机停转或运行正常。")
    else:
        lines.append(f"**数据不足**：可用的连续采样点太少，无法判断{label}变化是否突出。")
    if "warning" in a["raw_fields"]:
        h = next((h for h in ob["hypotheses"] if h["name"] == "窗口内 warning 原始编码发生切换"), None)
        if h:
            message = {"CONTRADICTED": "整段记录的告警编码保持不变。",
                       "SUPPORTED": "整段记录出现过不同的告警编码。",
                       "INDETERMINATE": "无法确认整段记录的告警编码是否变化。"}
            lines.append(message[h["status"]])
    q = a["time_quality"]
    issues = [f"{q[key]} 处{text}" for key,text in (
        ("nonfinite_times","无效时间"), ("duplicate_steps","重复时间"), ("backward_steps","时间倒序"),
        ("large_gap_steps","较大采样间隔")) if q.get(key)]
    if issues:
        lines.append("时间质量：" + "、".join(issues) + "。筛查只比较时间连续的有效相邻行。")
    return lines


def report(calls):
    lines = ["# 飞行数据异常筛查"]
    limits, sources, refs = [], [], []
    for number, call in enumerate(calls, 1):
        o = call["output"]
        refs.append({k: call[k] for k in ("call_id", "arguments", "artifact_url", "evidence_node_id")})
        ref = f"[证据 {number}]({call['artifact_url']})"
        if o.get("status") != "reviewed":
            if o.get("status") == "unverified_wiring":
                limits.append(f"{o.get('name', '该记录')}：尚缺接线表和通道验证，无法把日志通道对应到指定物理电机。{ref}")
            else:
                limits.append(f"{o.get('name', '本次请求')}：{o.get('missing') or '未取得可分析的数据，请核对记录、通道和字段。'} {ref}")
            continue
        lines.append(f"## {o['name']}")
        for ob in o["observations"]:
            lines.extend(observation_summary(ob))
        if o["observations"] and o.get("focus") == "propulsion":
            limits.append(f"{o['name']}：判断电机或桨叶损伤，还需要同期控制指令、负载或独立检查结果。{ref}")
        m = o["mechanism"]
        docs = ", ".join(f"[{c['requirement']} · 片段 {c['chunk_index']}]({c['url']})" for c in m["citations"])
        if docs:
            sources.append("电池保护的文档条件：" + docs + "。本次飞行是否触发保护仍待核实。")
        elif not o["observations"]:
            limits.append(f"缺少可核对的飞控文档与电池监测数据，无法判断保护是否触发。{ref}")
        messages = m["onboard_messages"]
        if messages is not None:
            n = len(messages["matches"])
            sources.append(f"板载消息：检查 {messages['entries_checked']} 条，匹配到 {n} 条低电量相关文本。"
                           + ("仍需核对消息与数据变化的时间关系。" if n else "仅覆盖已解析的板载消息。"))
        sources.append(f"{ref} · {o['name']} 的完整统计、原始行和引用原文")
    if limits:
        lines.extend(["## 判断边界", "\n".join(f"- {item}" for item in limits)])
    if sources:
        lines.extend(["## 复核依据", "\n".join(f"- {item}" for item in sources)])
    return "\n\n".join(lines), refs
