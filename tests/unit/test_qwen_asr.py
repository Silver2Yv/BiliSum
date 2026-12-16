"""Unit tests for the DashScope Qwen ASR protocol helpers."""

from __future__ import annotations

import base64
import io
import json
import re

import httpx
import pytest
from video_sum_core.errors import (
    TranscriptionAuthenticationError,
    TranscriptionConfigurationError,
    VideoSumError,
)
from video_sum_core.qwen_asr import (
    FILETRANS_MODEL,
    NATIVE_SYNC_MODEL,
    OPENAI_ASR_MODEL,
    QwenAsr,
    _read_file_transcript,
)

WORKSPACE_ROOT = "https://ws.cn-beijing.maas.aliyuncs.com"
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


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _make_asr(
    client: httpx.Client, base_url: str = WORKSPACE_ROOT, model: str = NATIVE_SYNC_MODEL
) -> QwenAsr:
    return QwenAsr(client, base_url, model, "sk-test")


@pytest.mark.parametrize(
    ("base_url", "expected_root"),
    [
        (WORKSPACE_ROOT, WORKSPACE_ROOT),
        (WORKSPACE_ROOT + "/", WORKSPACE_ROOT),
        (WORKSPACE_ROOT + "/api/v1", WORKSPACE_ROOT),
        (WORKSPACE_ROOT + "/api/v1/", WORKSPACE_ROOT),
        (
            WORKSPACE_ROOT + "/api/v1/services/audio/asr/transcription",
            WORKSPACE_ROOT,
        ),
        (WORKSPACE_ROOT + "/compatible-mode/v1", WORKSPACE_ROOT),
        (WORKSPACE_ROOT + "/compatible-mode/v1/chat/completions", WORKSPACE_ROOT),
        ("  " + WORKSPACE_ROOT + "/api/v1  ", WORKSPACE_ROOT),
        ("https://proxy.example.com/bailian/api/v1", "https://proxy.example.com/bailian"),
    ],
)
def test_base_url_is_normalized_to_workspace_root(base_url: str, expected_root: str) -> None:
    with _mock_client(lambda request: httpx.Response(200, json={})) as client:
        asr = _make_asr(client, base_url)
    assert asr.root == expected_root


def test_base_url_only_strips_api_prefix_at_a_path_boundary() -> None:
    with _mock_client(lambda request: httpx.Response(200, json={})) as client:
        asr = _make_asr(client, "https://proxy.example.com/api/v10")
    assert asr.root == "https://proxy.example.com/api/v10"


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "   ",
        "not a url",
        "ftp://ws.cn-beijing.maas.aliyuncs.com",
        "https://user:secret@ws.cn-beijing.maas.aliyuncs.com",
        "https:///api/v1",
    ],
)
def test_invalid_base_urls_raise_configuration_error(base_url: str) -> None:
    with _mock_client(lambda request: httpx.Response(200, json={})) as client:
        with pytest.raises(TranscriptionConfigurationError):
            _make_asr(client, base_url)


def test_empty_api_key_raises_configuration_error() -> None:
    with _mock_client(lambda request: httpx.Response(200, json={})) as client:
        with pytest.raises(TranscriptionConfigurationError, match="API Key"):
            QwenAsr(client, WORKSPACE_ROOT, NATIVE_SYNC_MODEL, "  ")


@pytest.mark.parametrize(
    ("mime_type", "expected_format"),
    [
        ("audio/wav", "wav"),
        ("audio/x-wav", "wav"),
        ("audio/mpeg", "mp3"),
        ("audio/mp3", "mp3"),
        ("audio/mp4", "m4a"),
        ("audio/ogg", "ogg"),
        ("audio/flac", "flac"),
    ],
)
def test_native_sync_sends_documented_payload(mime_type: str, expected_format: str) -> None:
    audio = b"RIFF-fake-audio"
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers.get("authorization")
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"output": {"text": " 你好，世界。 ", "sentence": {"begin_time": 0}}},
        )

    with _mock_client(handler) as client:
        asr = _make_asr(client, WORKSPACE_ROOT + "/api/v1")
        assert asr.transcribe_audio(audio, mime_type) == "你好，世界。"

    assert seen["url"] == (
        f"{WORKSPACE_ROOT}/api/v1/services/aigc/multimodal-generation/generation"
    )
    assert seen["authorization"] == "Bearer sk-test"
    payload = seen["payload"]
    assert payload["model"] == NATIVE_SYNC_MODEL
    assert payload["parameters"] == {"format": expected_format}
    messages = payload["input"]["messages"]
    assert messages[0]["role"] == "user"
    audio_part = messages[0]["content"][0]
    assert audio_part["type"] == "input_audio"
    assert audio_part["input_audio"]["data"] == (
        f"data:{mime_type};base64," + base64.b64encode(audio).decode("ascii")
    )


def test_openai_compatible_sync_sends_documented_payload() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers.get("authorization")
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": " 兼容结果 "}}]})

    with _mock_client(handler) as client:
        asr = _make_asr(
            client,
            WORKSPACE_ROOT + "/compatible-mode/v1",
            model=OPENAI_ASR_MODEL,
        )
        assert asr.transcribe_audio(b"audio-bytes", "audio/mpeg") == "兼容结果"

    assert seen["url"] == f"{WORKSPACE_ROOT}/compatible-mode/v1/chat/completions"
    assert seen["authorization"] == "Bearer sk-test"
    payload = seen["payload"]
    assert payload["model"] == OPENAI_ASR_MODEL
    assert payload["stream"] is False
    audio_part = payload["messages"][0]["content"][0]
    assert audio_part["type"] == "input_audio"
    assert audio_part["input_audio"]["data"] == (
        "data:audio/mpeg;base64," + base64.b64encode(b"audio-bytes").decode("ascii")
    )


def test_openai_compatible_content_list_is_joined() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": [{"type": "text", "text": "第一段"}, {"text": "第二段"}]
                        }
                    }
                ]
            },
        )

    with _mock_client(handler) as client:
        asr = _make_asr(client, model=OPENAI_ASR_MODEL)
        assert asr.transcribe_audio(b"audio", "audio/wav") == "第一段第二段"


@pytest.mark.parametrize(
    ("status_code", "body", "error_type", "detail_fragment"),
    [
        (
            401,
            {"code": "InvalidApiKey", "message": "bad key"},
            TranscriptionAuthenticationError,
            "bad key",
        ),
        (
            403,
            {"error": {"code": "AccessDenied", "message": "denied"}},
            TranscriptionAuthenticationError,
            "denied",
        ),
        (
            400,
            {"error": {"code": "InvalidParameter", "message": "format mismatch"}},
            VideoSumError,
            "format mismatch",
        ),
        (429, {"code": "Throttling", "message": "slow down"}, VideoSumError, "slow down"),
        (502, "upstream unavailable", VideoSumError, "HTTP 502"),
        (200, {"error": "upstream failure"}, VideoSumError, "upstream failure"),
        (200, {"code": "InternalError", "message": "bad state"}, VideoSumError, "bad state"),
    ],
)
def test_sync_errors_are_classified(
    status_code: int,
    body: object,
    error_type: type[Exception],
    detail_fragment: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, str):
            return httpx.Response(status_code, text=body)
        return httpx.Response(status_code, json=body)

    with _mock_client(handler) as client:
        asr = _make_asr(client)
        with pytest.raises(error_type) as exc_info:
            asr.transcribe_audio(b"audio", "audio/wav")
    if error_type is TranscriptionAuthenticationError:
        assert isinstance(exc_info.value, TranscriptionAuthenticationError)
    else:
        assert not isinstance(exc_info.value, TranscriptionAuthenticationError)
    assert detail_fragment in str(exc_info.value)


def test_malformed_success_body_returns_empty_text() -> None:
    with _mock_client(lambda request: httpx.Response(200, json={"output": []})) as client:
        asr = _make_asr(client)
        assert asr.transcribe_audio(b"audio", "audio/wav") == ""
    with _mock_client(lambda request: httpx.Response(200, json={})) as client:
        asr = _make_asr(client, model=OPENAI_ASR_MODEL)
        assert asr.transcribe_audio(b"audio", "audio/wav") == ""


def test_filetrans_flow_uploads_submits_polls_and_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr(
        "video_sum_core.qwen_asr.time.sleep", lambda seconds: sleep_calls.append(seconds)
    )
    calls: list[tuple[str, httpx.Request, object]] = []
    task_responses = iter(
        [
            {
                "output": {
                    "task_id": "task-123",
                    "task_status": "RUNNING",
                }
            },
            {
                "output": {
                    "task_id": "task-123",
                    "task_status": "SUCCEEDED",
                    "results": [
                        {
                            "file_url": "oss://temporary",
                            "subtask_status": "SUCCEEDED",
                            "transcription_url": (
                                "https://result.example.com/transcript.json?Expires=1&Signature=x"
                            ),
                        }
                    ],
                }
            },
        ]
    )
    transcript_body = {
        "transcripts": [
            {
                "text": "第一句。第二句。",
                "sentences": [
                    {"begin_time": 160, "end_time": 1620, "text": "第一句。"},
                    {"begin_time": 1620, "end_time": 3000, "text": "第二句。"},
                ],
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/v1/uploads":
            calls.append(("policy", request, dict(request.url.params)))
            return httpx.Response(200, json={"data": POLICY})
        if request.method == "POST" and request.url.host == "oss.example.com":
            calls.append(("upload", request, request.read()))
            return httpx.Response(200, text="")
        if (
            request.method == "POST"
            and request.url.path == "/api/v1/services/audio/asr/transcription"
        ):
            calls.append(("submit", request, json.loads(request.content)))
            return httpx.Response(
                200,
                json={"output": {"task_id": "task-123", "task_status": "PENDING"}},
            )
        if request.method == "GET" and request.url.path == "/api/v1/tasks/task-123":
            calls.append(("task", request, None))
            return httpx.Response(200, json=next(task_responses))
        if request.method == "GET" and request.url.host == "result.example.com":
            calls.append(("result", request, None))
            return httpx.Response(200, json=transcript_body)
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    with _mock_client(handler) as client:
        asr = _make_asr(client, WORKSPACE_ROOT + "/api/v1", model=FILETRANS_MODEL)
        result = asr.transcribe_file(io.BytesIO(b"fake-mp3-bytes"), ".mp3")

    assert [kind for kind, _, _ in calls] == [
        "policy",
        "upload",
        "submit",
        "task",
        "task",
        "result",
    ]
    assert sleep_calls == [2.0]

    policy_request = calls[0][1]
    assert calls[0][2] == {"action": "getPolicy", "model": FILETRANS_MODEL}
    assert policy_request.headers["authorization"] == "Bearer sk-test"

    upload_request, upload_body = calls[1][1], calls[1][2]
    assert "authorization" not in upload_request.headers
    assert upload_request.headers["content-type"].startswith("multipart/form-data; boundary=")
    upload_text = upload_body.decode("utf-8", errors="replace")
    file_matches = re.findall(r"dashscope-instant/ws/2026-12-16/abc/[0-9a-f]{32}\.mp3", upload_text)
    assert file_matches
    upload_key = f"oss://{file_matches[0]}"
    assert 'name="key"' in upload_text
    assert 'name="OSSAccessKeyId"' in upload_text
    assert 'name="Signature"' in upload_text
    assert 'name="policy"' in upload_text
    assert 'name="x-oss-object-acl"' in upload_text
    assert 'name="x-oss-forbid-overwrite"' in upload_text
    assert 'name="success_action_status"' in upload_text
    assert 'name="file"; filename="' + file_matches[0].rsplit("/", 1)[1] + '"' in upload_text
    assert b"fake-mp3-bytes" in upload_body

    submit_request, submit_body = calls[2][1], calls[2][2]
    assert submit_request.headers["authorization"] == "Bearer sk-test"
    assert submit_request.headers["x-dashscope-async"] == "enable"
    assert submit_request.headers["x-dashscope-ossresourceresolve"] == "enable"
    assert submit_body == {
        "model": FILETRANS_MODEL,
        "input": {"file_urls": [upload_key]},
        "parameters": {},
    }

    for task_request in (calls[3][1], calls[4][1]):
        assert task_request.headers["authorization"] == "Bearer sk-test"
        assert task_request.url.path == "/api/v1/tasks/task-123"

    result_request = calls[5][1]
    assert "authorization" not in result_request.headers
    assert result.text == "第一句。第二句。"
    assert result.segments == [
        {"start": 0.16, "end": 1.62, "text": "第一句。"},
        {"start": 1.62, "end": 3.0, "text": "第二句。"},
    ]


def test_read_file_transcript_handles_missing_text_and_bad_sentences() -> None:
    body = {
        "transcripts": [
            {
                "sentences": [
                    {"begin_time": "bad", "end_time": 100, "text": "忽略一"},
                    {"begin_time": 3000, "end_time": 2000, "text": "忽略二"},
                    {"begin_time": 100, "end_time": 900, "text": "保留"},
                ]
            },
            "not-a-transcript",
        ]
    }
    result = _read_file_transcript(body)
    assert result.text == "保留"
    assert result.segments == [{"start": 0.1, "end": 0.9, "text": "保留"}]


def test_read_file_transcript_prefers_paragraph_text() -> None:
    body = {
        "transcripts": [
            {
                "text": "段落文本",
                "sentences": [{"begin_time": 0, "end_time": 1000, "text": "句子文本"}],
            }
        ]
    }
    result = _read_file_transcript(body)
    assert result.text == "段落文本"
    assert result.segments == [{"start": 0.0, "end": 1.0, "text": "句子文本"}]


def test_wait_for_result_reports_failed_subtask_detail() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "output": {
                    "task_id": "task-1",
                    "task_status": "FAILED",
                    "results": [
                        {
                            "subtask_status": "FAILED",
                            "code": "FILE_403_FORBIDDEN",
                            "message": "cannot fetch audio",
                        }
                    ],
                }
            },
        )

    with _mock_client(handler) as client:
        asr = _make_asr(client, model=FILETRANS_MODEL)
        with pytest.raises(VideoSumError) as exc_info:
            asr._wait_for_result("task-1", 30)
    message = str(exc_info.value)
    assert "task-1" in message
    assert "FAILED" in message
    assert "FILE_403_FORBIDDEN" in message
    assert "cannot fetch audio" in message


def test_wait_for_result_raises_when_the_deadline_is_already_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr(
        "video_sum_core.qwen_asr.time.sleep", lambda seconds: sleep_calls.append(seconds)
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"output": {"task_id": "task-1", "task_status": "RUNNING"}},
        )

    with _mock_client(handler) as client:
        asr = _make_asr(client, model=FILETRANS_MODEL)
        with pytest.raises(VideoSumError, match="等待超时"):
            asr._wait_for_result("task-1", 0)
    assert sleep_calls == []


def test_upload_rejects_incomplete_policy_and_non_https_host() -> None:
    def incomplete(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": {"upload_dir": "somewhere"}})

    with _mock_client(incomplete) as client:
        asr = _make_asr(client, model=FILETRANS_MODEL)
        with pytest.raises(VideoSumError, match="字段不完整"):
            asr.transcribe_file(io.BytesIO(b"audio"), ".wav")

    def insecure(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"data": {**POLICY, "upload_host": "http://oss.example.com"}}
        )

    with _mock_client(insecure) as client:
        asr = _make_asr(client, model=FILETRANS_MODEL)
        with pytest.raises(VideoSumError, match="HTTPS"):
            asr.transcribe_file(io.BytesIO(b"audio"), ".wav")


def test_upload_failure_is_reported_with_status() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/uploads":
            return httpx.Response(200, json={"data": POLICY})
        return httpx.Response(403, text="<Error><Code>AccessDenied</Code></Error>")

    with _mock_client(handler) as client:
        asr = _make_asr(client, model=FILETRANS_MODEL)
        with pytest.raises(VideoSumError, match="上传失败：HTTP 403"):
            asr.transcribe_file(io.BytesIO(b"audio"), ".wav")


def test_policy_authentication_failure_is_classified() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"code": "InvalidApiKey", "message": "bad key"})

    with _mock_client(handler) as client:
        asr = _make_asr(client, model=FILETRANS_MODEL)
        with pytest.raises(TranscriptionAuthenticationError, match="bad key"):
            asr.transcribe_file(io.BytesIO(b"audio"), ".wav")


def test_filetrans_download_requires_https() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/uploads":
            return httpx.Response(200, json={"data": POLICY})
        if request.url.host == "oss.example.com":
            return httpx.Response(200, text="")
        if request.url.path == "/api/v1/services/audio/asr/transcription":
            return httpx.Response(
                200,
                json={"output": {"task_id": "task-1", "task_status": "PENDING"}},
            )
        if request.url.path == "/api/v1/tasks/task-1":
            return httpx.Response(
                200,
                json={
                    "output": {
                        "task_id": "task-1",
                        "task_status": "SUCCEEDED",
                        "results": [
                            {
                                "subtask_status": "SUCCEEDED",
                                "transcription_url": "http://result.example.com/transcript.json",
                            }
                        ],
                    }
                },
            )
        raise AssertionError(f"unexpected request: {request.url}")

    with _mock_client(handler) as client:
        asr = _make_asr(client, model=FILETRANS_MODEL)
        with pytest.raises(VideoSumError, match="HTTPS"):
            asr.transcribe_file(io.BytesIO(b"audio"), ".wav")
