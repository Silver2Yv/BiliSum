"""Connection-probe tests for the Bailian Qwen ASR integration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import video_sum_service.integrations as integrations
from fastapi import HTTPException
from video_sum_core.qwen_asr import FILETRANS_MODEL, NATIVE_SYNC_MODEL, OPENAI_ASR_MODEL
from video_sum_infra.config import ServiceSettings

WORKSPACE = "https://ws.cn-beijing.maas.aliyuncs.com"
POLICY = {
    "policy": "policy-value",
    "signature": "signature-value",
    "upload_dir": "dashscope-instant/ws/2026-12-16/abc",
    "upload_host": "https://oss.example.com",
    "expire_in_seconds": "300",
    "max_file_size_mb": "100",
    "capacity_limit_mb": "1000",
    "oss_access_key_id": "ak-value",
    "x_oss_object_acl": "private",
    "x_oss_forbid_overwrite": "true",
}


def _settings(
    tmp_path: Path,
    *,
    model: str,
    base_url: str = WORKSPACE,
    api_key: str = "sk-test",
) -> ServiceSettings:
    return ServiceSettings(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        tasks_dir=tmp_path / "tasks",
        transcription_provider="multimodal",
        multimodal_asr_base_url=base_url,
        multimodal_asr_model=model,
        multimodal_asr_api_key=api_key,
    )


def _install_transport(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    real_client = httpx.Client

    def factory(*args, **kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(integrations.httpx, "Client", factory)


def test_probe_dispatches_native_qwen_sync(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"output": {"text": " 测试语音识别 "}})

    _install_transport(monkeypatch, handler)
    result = integrations._probe_multimodal_asr(
        _settings(tmp_path, model=NATIVE_SYNC_MODEL, base_url=WORKSPACE + "/api/v1/")
    )

    assert result["ok"] is True
    assert result["model"] == NATIVE_SYNC_MODEL
    assert result["responsePreview"] == "测试语音识别"
    assert len(seen) == 1
    assert str(seen[0].url) == (
        f"{WORKSPACE}/api/v1/services/aigc/multimodal-generation/generation"
    )
    assert seen[0].headers["authorization"] == "Bearer sk-test"
    payload = json.loads(seen[0].content)
    assert payload["model"] == NATIVE_SYNC_MODEL
    assert payload["parameters"] == {"format": "wav"}
    audio = payload["input"]["messages"][0]["content"][0]["input_audio"]["data"]
    assert audio.startswith("data:audio/wav;base64,")


def test_probe_dispatches_openai_compatible_qwen_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "OpenAI 兼容识别结果"}}]},
        )

    _install_transport(monkeypatch, handler)
    result = integrations._probe_multimodal_asr(
        _settings(
            tmp_path,
            model=OPENAI_ASR_MODEL,
            base_url=WORKSPACE + "/compatible-mode/v1",
        )
    )

    assert result["ok"] is True
    assert result["responsePreview"] == "OpenAI 兼容识别结果"
    assert len(seen) == 1
    assert str(seen[0].url) == f"{WORKSPACE}/compatible-mode/v1/chat/completions"
    payload = json.loads(seen[0].content)
    assert payload["model"] == OPENAI_ASR_MODEL
    assert payload["stream"] is False


def test_probe_dispatches_qwen_filetrans(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/v1/uploads":
            calls.append("policy")
            return httpx.Response(200, json={"data": POLICY})
        if request.method == "POST" and request.url.host == "oss.example.com":
            calls.append("upload")
            return httpx.Response(200, text="")
        if (
            request.method == "POST"
            and request.url.path == "/api/v1/services/audio/asr/transcription"
        ):
            calls.append("submit")
            return httpx.Response(
                200,
                json={"output": {"task_id": "task-9", "task_status": "PENDING"}},
            )
        if request.method == "GET" and request.url.path == "/api/v1/tasks/task-9":
            calls.append("task")
            return httpx.Response(
                200,
                json={
                    "output": {
                        "task_id": "task-9",
                        "task_status": "SUCCEEDED",
                        "results": [
                            {
                                "subtask_status": "SUCCEEDED",
                                "transcription_url": "https://result.example.com/t.json",
                            }
                        ],
                    }
                },
            )
        if request.method == "GET" and request.url.host == "result.example.com":
            calls.append("result")
            return httpx.Response(
                200,
                json={"transcripts": [{"text": "语音识别连接测试", "sentences": []}]},
            )
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    _install_transport(monkeypatch, handler)
    result = integrations._probe_multimodal_asr(
        _settings(tmp_path, model=FILETRANS_MODEL, base_url=WORKSPACE + "/api/v1")
    )

    assert result["ok"] is True
    assert result["responsePreview"] == "语音识别连接测试"
    assert calls == ["policy", "upload", "submit", "task", "result"]


def test_probe_qwen_validates_key_and_url(tmp_path: Path) -> None:
    with pytest.raises(HTTPException) as exc_info:
        integrations._probe_multimodal_asr(_settings(tmp_path, model=NATIVE_SYNC_MODEL, api_key=""))
    assert exc_info.value.status_code == 400
    assert "API Key" in str(exc_info.value.detail)

    with pytest.raises(HTTPException) as exc_info:
        integrations._probe_multimodal_asr(
            _settings(tmp_path, model=NATIVE_SYNC_MODEL, base_url="not-a-url")
        )
    assert exc_info.value.status_code == 400
    assert "URL" in str(exc_info.value.detail)


def test_probe_qwen_maps_authentication_error_to_401(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"code": "InvalidApiKey", "message": "bad key"})

    _install_transport(monkeypatch, handler)
    with pytest.raises(HTTPException) as exc_info:
        integrations._probe_multimodal_asr(_settings(tmp_path, model=NATIVE_SYNC_MODEL))
    assert exc_info.value.status_code == 401
    assert "bad key" in str(exc_info.value.detail)


def test_probe_qwen_maps_upstream_error_to_502(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"code": "InvalidParameter", "message": "format mismatch"}},
        )

    _install_transport(monkeypatch, handler)
    with pytest.raises(HTTPException) as exc_info:
        integrations._probe_multimodal_asr(_settings(tmp_path, model=NATIVE_SYNC_MODEL))
    assert exc_info.value.status_code == 502
    assert "format mismatch" in str(exc_info.value.detail)


def test_probe_qwen_maps_network_error_to_502(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host", request=request)

    _install_transport(monkeypatch, handler)
    with pytest.raises(HTTPException) as exc_info:
        integrations._probe_multimodal_asr(_settings(tmp_path, model=NATIVE_SYNC_MODEL))
    assert exc_info.value.status_code == 502
    assert "连接失败" in str(exc_info.value.detail)


def test_probe_qwen_rejects_empty_transcript(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"output": {"text": "   "}})

    _install_transport(monkeypatch, handler)
    with pytest.raises(HTTPException) as exc_info:
        integrations._probe_multimodal_asr(_settings(tmp_path, model=NATIVE_SYNC_MODEL))
    assert exc_info.value.status_code == 502
    assert "未返回转写文本" in str(exc_info.value.detail)
