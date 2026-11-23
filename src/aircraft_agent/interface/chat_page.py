"""Unified conversation workbench, attachments and inspectable execution state."""
import hashlib
import io
from pathlib import Path
import zipfile

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from aircraft_agent.agent import conversation, conversation_tools
from aircraft_agent.common.utils import read_json
from aircraft_agent.agent import flight_series
from aircraft_agent.telemetry.data_interface import MAX_SOURCE_BYTES as MAX_FILE_BYTES

ASSETS = Path(__file__).parent / "workbench"
WORKBENCH_JS_VERSION = hashlib.sha256((ASSETS / "workbench.js").read_bytes()).hexdigest()[:16]
PAGE = (ASSETS / "index.html").read_text(encoding="utf-8").replace(
    "/workbench-assets/workbench.js", f"/workbench-assets/workbench.js?v={WORKBENCH_JS_VERSION}"
)


class ChatMessage(BaseModel):
    message: str = Field(min_length=1, max_length=8000)


def validate_attachment(filename, raw):
    ext = Path(filename).suffix.lower()
    if ext not in {".csv", ".xlsx", ".mat", ".yaml", ".yml", ".md"}:
        raise ValueError("支持CSV、XLSX、已登记的UAV-FD MAT数据和YAML、Markdown规则文件")
    if not raw or len(raw) > MAX_FILE_BYTES:
        raise ValueError("单个附件应为1字节至50MiB")
    if ext == ".mat":
        run = flight_series.inventory()[0].get(hashlib.sha256(raw).hexdigest())
        if not run or run["dataset"] != "uav_fd":
            raise ValueError("此 MAT 的内容与已登记的 UAV-FD 记录不匹配")
        return "flight_record"
    if ext == ".xlsx":
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                if sum(i.file_size for i in archive.infolist()) > 32 * 1024 * 1024 or len(archive.infolist()) > 1000:
                    raise ValueError("表格展开量超过32MiB或成员数量超限")
                if "xl/workbook.xml" not in archive.namelist():
                    raise ValueError("不是有效的XLSX文件")
        except zipfile.BadZipFile:
            raise ValueError("XLSX文件损坏") from None
    elif ext == ".csv" and raw.count(b"\n") > 200001:
        raise ValueError("CSV超过当前20万行读取上限")
    return "dataset" if ext in {".csv", ".xlsx"} else "rule_library"


def summarize_state(state):
    turns = state["turns"]
    tools = [tool for turn in turns for tool in turn["tools"]]
    done = [tool for tool in tools if tool["status"] in {"complete", "failed"}]
    success = sum(tool["status"] == "complete" for tool in done)
    calls = [call for turn in turns for call in turn["model_calls"]]
    usages = [call.get("usage") for call in calls if call.get("usage") is not None]
    return {"turns": len(turns), "answered": sum(t["status"] == "answered" for t in turns),
            "failed": sum(t["status"] in {"failed", "interrupted"} for t in turns),
            "tool_success": success, "tool_finished": len(done), "tool_attempts": len(tools),
            "tool_success_rate": success / len(done) if done else None,
            "model_requests": len(calls), "observed_tokens": sum(u.get("total_tokens", 0) for u in usages),
            "usage_known_requests": len(usages), "seconds": sum(t.get("elapsed_seconds", 0) for t in turns),
            "task_success_rate": None, "independent_evaluation": "not_evaluated"}


def chat_router(get_store, get_settings, rehydrate):
    router = APIRouter()

    def directory(chat_id):
        try:
            return conversation.chat_path(get_store(), chat_id)
        except (ValueError, FileNotFoundError):
            raise HTTPException(404, "对话不存在") from None

    @router.get("/chat", response_class=HTMLResponse)
    def home():
        return HTMLResponse(PAGE, headers={"Cache-Control": "no-cache"})

    @router.get("/chat/{chat_id}", response_class=HTMLResponse)
    def page(chat_id: str):
        directory(chat_id)
        return HTMLResponse(PAGE, headers={"Cache-Control": "no-cache"})

    @router.get("/workbench-assets/{name}")
    def asset(name: str):
        if name not in {"workbench.css", "workbench.js", "marked.umd.js", "lucide.min.js"}:
            raise HTTPException(404)
        return FileResponse(ASSETS / name)

    @router.get("/api/chats")
    def listing():
        items = []
        for path in sorted(get_store().storage_dir.glob("*/conversation.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
            if path.is_symlink() or path.parent.is_symlink():
                continue
            state = read_json(path)
            items.append({"id": state["id"], "title": state["turns"][0]["user"][:60] if state["turns"] else "新对话",
                          "status": state["status"]})
        return items

    @router.post("/api/chats")
    def create():
        return {"id": conversation.create_conversation(get_store())}

    @router.get("/api/chats/{chat_id}")
    def detail(chat_id: str):
        path = directory(chat_id)
        state = read_json(path / "conversation.json")
        if state["status"] == "running":
            with (path / "conversation.lock").open("a") as lock:
                try:
                    conversation.fcntl.flock(lock, conversation.fcntl.LOCK_EX | conversation.fcntl.LOCK_NB)
                    state = read_json(path / "conversation.json")
                    if state["status"] == "running":
                        state["status"] = "interrupted"
                        state["turns"][-1].update(status="interrupted", error="上次执行已中断，可以重新发送请求")
                except BlockingIOError:
                    pass
        manifest = read_json(path / "manifest.json")
        value = {key: state[key] for key in ("id", "status", "turns", "error")}
        value["metrics"] = summarize_state(state)
        value["attachments"] = [{"file_id": f["file_id"], "name": f["original_name"],
                                  "kind": f["kind"], "bytes": f["size_bytes"]} for f in manifest.get("files", {}).values()]
        value["artifacts"] = [{"name": p.name, "url": f"/api/chats/{chat_id}/artifacts/{p.name}"}
                              for p in sorted((path / "artifacts").iterdir())
                              if p.is_file() and not p.is_symlink() and p.suffix in {".html", ".md", ".png", ".svg"}]
        return JSONResponse(value, headers={"Cache-Control": "no-store"})

    @router.get("/api/chats/{chat_id}/artifacts/{name}")
    def artifact(chat_id: str, name: str):
        root = directory(chat_id) / "artifacts"
        path = root / name
        if path.is_symlink() or not path.is_file() or path.parent != root or not path.resolve().is_relative_to(root.resolve()):
            raise HTTPException(404)
        return FileResponse(path, headers={"Content-Security-Policy": "sandbox allow-scripts", "X-Content-Type-Options": "nosniff"})

    @router.post("/api/chats/{chat_id}/attachments")
    async def upload(chat_id: str, file: UploadFile = File(...)):
        path = directory(chat_id)
        raw = await file.read(MAX_FILE_BYTES + 1)
        try:
            filename = Path((file.filename or "file").replace("\\", "/")).name
            kind = validate_attachment(filename, raw)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        with (path / "conversation.lock").open("a") as lock:
            try:
                conversation.fcntl.flock(lock, conversation.fcntl.LOCK_EX | conversation.fcntl.LOCK_NB)
            except BlockingIOError:
                raise HTTPException(409, "请等待当前分析结束再上传附件") from None
            context = rehydrate(chat_id)
            if len(context.files) >= 12:
                raise HTTPException(400, "每个会话最多12个附件")
            record = get_store().save_bytes(context, data=raw, original_name=filename, kind=kind, media_type=file.content_type)
        return {"file_id": record.file_id, "name": record.original_name, "kind": record.kind, "bytes": record.size_bytes}

    @router.post("/api/chats/{chat_id}/messages", status_code=202)
    def message(chat_id: str, body: ChatMessage, background: BackgroundTasks):
        directory(chat_id)
        try:
            lock = conversation.acquire_turn(get_store(), chat_id, body.message)
        except BlockingIOError:
            raise HTTPException(409, "上一条消息仍在处理中") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        try:
            context = rehydrate(chat_id)
            background.add_task(conversation.run_turn, context, get_settings(), lock)
        except Exception:
            lock.close()
            raise
        return {"id": chat_id, "status": "running"}

    return router
