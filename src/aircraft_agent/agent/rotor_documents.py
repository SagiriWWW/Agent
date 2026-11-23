"""Conversation tool and deterministic citation resolver for the verified 3A corpus."""
import json

from pydantic import BaseModel, ConfigDict, Field

from aircraft_agent.common.config import PROJECT_ROOT
from aircraft_agent.fault_knowledge.rag import FaultRAG, evidence_spans

NAME = "search_rotor_documents"
DESCRIPTION = ("检索本项目旋翼文档，包括 PX4 v1.14 保护机制、ArduPilot 电池参数和 RflyMAD 发布者标签。"
               "输入面向文档的中英关键词或问题；用英语技术术语可改善召回。返回候选原文和引用编号。")
INSTRUCTIONS = """
询问旋翼故障知识、PX4/ArduPilot 参数或 RflyMAD 标签时，包括追问及可能缺资料的问题，优先调用 search_rotor_documents。
不需查资料的一般交流直接回答。通用航空事故/维修历史库继续用 search_fault_knowledge。
结合历史问题消解“它”等指代；每轮文档问答重新检索。遇到复合问题可拆成多个查询。
一旦本轮使用 search_rotor_documents，最终消息只输出 JSON {"claims":[{"text":"中文忠实转述","ref":"候选编号","span":1}],"partial":false}。
ref 必须取自本轮候选，span 是候选原文句段的编号（从1起）。每条转述只能包含该句段支持的事实。
只选最少的直接答案，一项子问题通常只需一条。text 只翻译该编号对应的一句，不要带入同一 Chunk 的其他句子、背景、编号或参数。
如果问的是一个数值、概率或寿命，候选只介绍同主题的机制而没有所问数值，整个问题无法回答，必须 claims=[]。
只有明确提出多个子问题、且证据直接回答其中一项，才可 partial=true。不要用转述声称整份文档从未记载某事。
检索两次仍无依据即可结束。资料不能证明实际物理根因。不要自行给出网址。
"""


class Search(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, max_length=1500)


def citation_spans(content):
    # A small structured record is one semantic unit. Splitting its lines separates
    # the publisher label from the run identity and makes ordinal selection brittle.
    if len(content) <= 1200 and content.lstrip().startswith("{"):
        try:
            if isinstance(json.loads(content), dict):
                return [content]
        except ValueError:
            pass
    return evidence_spans(content)


def search(query):
    root = PROJECT_ROOT / "data/fault_knowledge"
    if not (root / "documents").is_dir():
        raise FileNotFoundError("3A corpus unavailable")
    rag = FaultRAG(root)
    try:
        hits = rag.search(query)
    finally:
        rag.db.close()
    return {"query": query, "hits": [dict(row, ref=row["chunk_id"][:16],
                                           spans=citation_spans(row["content"])) for row in hits]}


def model_view(output):
    return {"hits": [{k: row[k] for k in ("ref", "source", "version", "section", "spans")}
                     for row in output["hits"]], "format": 'claims=[{text,ref,span}],partial=boolean'}


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=600)
    ref: str
    span: int = Field(ge=1)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    claims: list[Claim] = Field(max_length=12)
    partial: bool


def resolve(content, calls):
    """Only resolve references from successful tool calls in this turn."""
    successful = [c for c in calls if c["status"] == "complete"]
    if not successful:
        return "文档检索失败，本轮无法核实。", [], "retrieval_failed"
    rows = {}
    for call in successful:
        for row in call["output"]["hits"]:
            if row["ref"] in rows and rows[row["ref"]][0]["chunk_id"] != row["chunk_id"]:
                raise ValueError("文档引用编号冲突")
            rows[row["ref"]] = row, call
    if not rows:
        return "当前文档库未检索到相关资料。", [], "no_hits"
    try:
        answer = Answer.model_validate(json.loads(content.strip().removeprefix("```json").removesuffix("```").strip()))
        citations, lines = [], []
        for claim in answer.claims:
            row, call = rows[claim.ref]
            quote = row["spans"][claim.span - 1]
            citations.append({k: v for k, v in row.items() if k not in {"content", "spans"}} |
                             dict(quote=quote, claim=claim.text, call_id=call["call_id"],
                                  evidence_node_id=call["evidence_node_id"]))
            lines.append(f"{claim.text} [{len(lines)+1}]")
    except (ValueError, KeyError, IndexError, TypeError):
        return "模型回答的引用未通过校验，本轮无法核实。", [], "invalid_citation"
    if not lines:
        return "已检索相关段落，当前文档不足以可靠回答该问题。", [], "insufficient_evidence"
    if answer.partial:
        lines.append("问题的其余部分缺少文档依据。")
    for i, citation in enumerate(citations, 1):
        lines.append(f"[{i}] {citation['title']} · {citation['section'] or ''} · Chunk "
                     f"{citation['chunk_index']}（{citation['ref']}） {citation['url'] or ''}\n原文：{citation['quote']}")
    return "\n".join(lines), citations, "partial" if answer.partial else "supported"
