"""Local model configuration for the conversation workbench."""

from dataclasses import replace
from html import escape
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from aircraft_agent.common import file_locks
from aircraft_agent.common.config import LLM_API_PROTOCOL_CHAT_COMPLETIONS, Settings
from aircraft_agent.common.utils import read_json, write_json

MODEL_SETTINGS_PATH = Path("model-settings.json")
DEFAULT_BASE_URL = "https://api.openai.com/v1"
# Browser form POSTs need a same-origin Origin header for the local save check.
HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "same-origin",
           "X-Frame-Options": "DENY"}


def conversation_settings(base: Settings) -> Settings:
    try:
        saved = read_json(MODEL_SETTINGS_PATH)
    except FileNotFoundError:
        return base
    return replace(base, provider="openai", openai_model=saved["model"],
                   base_url=saved["base_url"], openai_api_key=saved["api_key"],
                   api_protocol=LLM_API_PROTOCOL_CHAT_COMPLETIONS)


def _loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _require_local(request: Request) -> None:
    if request.client is None or not _loopback(request.client.host) or not _loopback(request.url.hostname):
        raise HTTPException(403, "请在本机打开模型设置。")
    if request.method == "POST" and request.headers.get("origin") != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(403, "请从工作台的模型设置页面保存。")


def _validate_base_url(value: str) -> str:
    value = value.strip().rstrip("/")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise ValueError("请输入有效的 API 基础地址。") from None
    if (len(value) > 512 or any(character.isspace() for character in value)
            or parsed.scheme not in {"https", "http"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or port == 0 or "\\" in value):
        raise ValueError("请输入服务商提供的 HTTP 或 HTTPS API 基础地址。")
    return value


def model_settings_router(get_base_settings, render_page) -> APIRouter:
    router = APIRouter()

    def form(current: Settings, *, message="", status=200):
        key_status = "已配置。保留现有密钥时可留空。" if current.openai_api_key else "请填写 API 密钥。"
        body = f"""<section class="panel" style="max-width:620px">
        <p>使用支持 Chat Completions 的服务。保存后从下一轮对话生效。</p>
        <form action="/settings/model" method="post">
          <label>API 基础地址<input type="text" name="base_url" maxlength="512" required
            value="{escape(current.base_url or DEFAULT_BASE_URL)}"></label>
          <label>模型 ID<input type="text" name="model" maxlength="128" required
            value="{escape(current.openai_model)}"></label>
          <label>API 密钥<input type="password" name="api_key" maxlength="512" autocomplete="new-password">
            <span class="hint">{key_status}</span></label>
          <div class="actions"><button type="submit" class="primary">保存设置</button>
            <a href="/chat">返回工作台</a></div>
          <div role="status">{escape(message)}</div>
        </form></section>"""
        return HTMLResponse(render_page("模型设置", body), status_code=status, headers=HEADERS)

    @router.get("/settings/model", response_class=HTMLResponse)
    def model_settings(request: Request, saved: bool = False):
        _require_local(request)
        return form(conversation_settings(get_base_settings()), message="已保存。" if saved else "")

    @router.post("/settings/model")
    def save_model_settings(request: Request, base_url: str = Form(""),
                            model: str = Form(""), api_key: str = Form("")):
        _require_local(request)
        try:
            base_url = _validate_base_url(base_url)
            model, api_key = model.strip(), api_key.strip()
            if not model or len(model) > 128 or any(not character.isprintable() for character in model):
                raise ValueError("请输入 1 到 128 个字符的模型 ID。")
            if api_key and (len(api_key) > 512 or any(not 33 <= ord(character) <= 126 for character in api_key)):
                raise ValueError("请输入有效的 API 密钥。")
            with MODEL_SETTINGS_PATH.with_suffix(".lock").open("a+b") as lock:
                file_locks.flock(lock, file_locks.LOCK_EX)
                current = conversation_settings(get_base_settings())
                previous_url = (current.base_url or DEFAULT_BASE_URL).rstrip("/")
                if not api_key and base_url != previous_url:
                    raise ValueError("更换 API 地址时，请填写该地址对应的密钥。")
                api_key = api_key or current.openai_api_key
                if not api_key:
                    raise ValueError("请填写 API 密钥。")
                write_json(MODEL_SETTINGS_PATH, {"base_url": base_url, "model": model, "api_key": api_key})
        except ValueError as error:
            return form(conversation_settings(get_base_settings()), message=str(error), status=400)
        return RedirectResponse("/settings/model?saved=true", status_code=303, headers=HEADERS)

    return router
