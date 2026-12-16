"""HTTP protocols for DashScope's recorded-audio Qwen ASR models.

The supported models use three different DashScope interfaces:

* ``qwen-audio-3.1-asr-flash`` — native synchronous multimodal generation.
* ``qwen3-asr-flash`` — OpenAI-compatible chat completions.
* ``qwen-audio-3.1-asr-flash-filetrans`` — asynchronous transcription task fed by a
  temporary ``oss://`` upload (valid for 48 hours).

References:
* https://help.aliyun.com/zh/model-studio/qwen-audio-asr-http-api
* https://help.aliyun.com/zh/model-studio/qwen-audio-asr-filetrans-http-api
* https://help.aliyun.com/zh/model-studio/qwen-asr-api-reference
"""

from __future__ import annotations

import base64
import re
import time
from dataclasses import dataclass
from typing import BinaryIO
from urllib.parse import quote, urlsplit, urlunsplit
from uuid import uuid4

import httpx

from video_sum_core.errors import (
    TranscriptionAuthenticationError,
    TranscriptionConfigurationError,
    VideoSumError,
)

NATIVE_SYNC_MODEL = "qwen-audio-3.1-asr-flash"
FILETRANS_MODEL = "qwen-audio-3.1-asr-flash-filetrans"
OPENAI_ASR_MODEL = "qwen3-asr-flash"
SYNC_MODELS = {NATIVE_SYNC_MODEL, OPENAI_ASR_MODEL}
QWEN_ASR_MODELS = SYNC_MODELS | {FILETRANS_MODEL}

# DashScope requires the real audio format in ``parameters.format``. MP3 audio must
# use ``audio/mpeg`` in data URIs, so map the MIME types we can actually produce.
_AUDIO_FORMATS = {
    "audio/aac": "aac",
    "audio/amr": "amr",
    "audio/flac": "flac",
    "audio/m4a": "m4a",
    "audio/mp3": "mp3",
    "audio/mp4": "m4a",
    "audio/mpeg": "mp3",
    "audio/ogg": "ogg",
    "audio/opus": "opus",
    "audio/wav": "wav",
    "audio/wave": "wav",
    "audio/webm": "webm",
    "audio/x-flac": "flac",
    "audio/x-m4a": "m4a",
    "audio/x-wav": "wav",
}

# A base URL may point at a workspace root or include one of the documented API
# prefixes (or a complete endpoint URL). Truncate the path before that prefix.
_ENDPOINT_PREFIX = re.compile(r"/(?:api/v1|compatible-mode/v1)(?:/|$)")


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _audio_format(mime_type: str) -> str:
    normalized = str(mime_type or "").split(";", 1)[0].strip().lower()
    if normalized in _AUDIO_FORMATS:
        return _AUDIO_FORMATS[normalized]
    return normalized.removeprefix("audio/") or "wav"


@dataclass
class FileTranscript:
    text: str
    segments: list[dict[str, object]]


class QwenAsr:
    def __init__(self, client: httpx.Client, base_url: str, model: str, api_key: str):
        url = urlsplit(str(base_url or "").strip())
        if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
            raise TranscriptionConfigurationError("请填写有效的百炼业务空间 URL。")
        api_key = str(api_key or "").strip()
        if not api_key:
            raise TranscriptionConfigurationError("请填写百炼 API Key。")
        path = url.path.rstrip("/")
        prefix = _ENDPOINT_PREFIX.search(path)
        if prefix is not None:
            path = path[: prefix.start()]
        self.root = urlunsplit((url.scheme, url.netloc, path, "", ""))
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.client = client
        self.model = model

    def transcribe_audio(self, audio: bytes, mime_type: str) -> str:
        data = base64.b64encode(audio).decode("ascii")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": f"data:{mime_type};base64,{data}"},
                    }
                ],
            }
        ]
        if self.model == NATIVE_SYNC_MODEL:
            payload = {
                "model": self.model,
                "input": {"messages": messages},
                "parameters": {"format": _audio_format(mime_type)},
            }
            response = self.client.post(
                f"{self.root}/api/v1/services/aigc/multimodal-generation/generation",
                headers=self.headers,
                json=payload,
            )
            result = _response_json(response, "同步转写")
            output = result.get("output")
            return _clean_text(output.get("text")) if isinstance(output, dict) else ""

        payload = {"model": self.model, "messages": messages, "stream": False}
        response = self.client.post(
            f"{self.root}/compatible-mode/v1/chat/completions",
            headers=self.headers,
            json=payload,
        )
        result = _response_json(response, "同步转写")
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return ""
        message = choices[0].get("message")
        if not isinstance(message, dict):
            return ""
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                _clean_text(part.get("text")) for part in content if isinstance(part, dict)
            )
        return _clean_text(content)

    def _upload(self, audio: BinaryIO, suffix: str) -> str:
        response = self.client.get(
            f"{self.root}/api/v1/uploads",
            headers=self.headers,
            params={"action": "getPolicy", "model": self.model},
        )
        data = _response_json(response, "获取上传凭证").get("data")
        if not isinstance(data, dict):
            raise VideoSumError("百炼 ASR 获取上传凭证失败：返回字段不完整。")
        filename = f"{uuid4().hex}{suffix}"
        try:
            key = f"{str(data['upload_dir']).rstrip('/')}/{filename}"
            upload_host = _https_url(data["upload_host"], "上传")
            form = {
                "key": key,
                "OSSAccessKeyId": data["oss_access_key_id"],
                "Signature": data["signature"],
                "policy": data["policy"],
                "x-oss-object-acl": data["x_oss_object_acl"],
                "x-oss-forbid-overwrite": data["x_oss_forbid_overwrite"],
                "success_action_status": "200",
            }
        except KeyError as exc:
            raise VideoSumError("百炼 ASR 获取上传凭证失败：返回字段不完整。") from exc

        # The upload goes to OSS, not DashScope; do not reuse ``self.headers`` here.
        response = self.client.post(upload_host, data=form, files={"file": (filename, audio)})
        if not response.is_success:
            body = _response_body(response)
            detail = _describe_error(body.get("error")) or _describe_error(body)
            suffix_text = f"：{detail}" if detail else "。"
            raise VideoSumError(f"百炼 ASR 音频上传失败：HTTP {response.status_code}{suffix_text}")
        return f"oss://{key}"

    def transcribe_file(
        self, audio: BinaryIO, suffix: str, *, wait_seconds: float = 1800
    ) -> FileTranscript:
        file_url = self._upload(audio, suffix)
        response = self.client.post(
            f"{self.root}/api/v1/services/audio/asr/transcription",
            headers={
                **self.headers,
                "X-DashScope-Async": "enable",
                "X-DashScope-OssResourceResolve": "enable",
            },
            json={"model": self.model, "input": {"file_urls": [file_url]}, "parameters": {}},
        )
        output = _response_json(response, "提交转写").get("output")
        task_id = _clean_text(output.get("task_id")) if isinstance(output, dict) else ""
        if not task_id:
            raise VideoSumError("百炼 ASR 提交转写失败：未返回任务 ID。")
        url = self._wait_for_result(task_id, wait_seconds)
        # The transcription URL is a signed OSS link; it must not receive the API key.
        response = self.client.get(_https_url(url, "下载转写结果"), follow_redirects=True)
        return _read_file_transcript(_response_json(response, "下载转写结果"))

    def _wait_for_result(self, task_id: str, wait_seconds: float) -> str:
        deadline = time.monotonic() + max(0.0, float(wait_seconds))
        while True:
            response = self.client.get(
                f"{self.root}/api/v1/tasks/{quote(task_id, safe='')}",
                headers=self.headers,
            )
            result = _response_json(response, "查询转写")
            output = result.get("output")
            output = output if isinstance(output, dict) else {}
            status = output.get("task_status")
            if status not in {"PENDING", "RUNNING"}:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise VideoSumError(f"百炼 ASR 等待超时，任务 ID：{task_id}。")
            time.sleep(min(2.0, remaining))

        results = output.get("results")
        subtask = (
            results[0]
            if isinstance(results, list) and results and isinstance(results[0], dict)
            else {}
        )
        url = subtask.get("transcription_url")
        if status == subtask.get("subtask_status") == "SUCCEEDED" and isinstance(url, str) and url:
            return url
        detail = ""
        for part in (subtask, output, result.get("error"), result):
            detail = _describe_error(part)
            if detail:
                break
        raise VideoSumError(
            f"百炼 ASR 转写失败（任务 {task_id}，{status or '未知状态'}）：{detail or '无可用结果'}"
        )


def _https_url(value: object, stage: str) -> str:
    url_text = value.strip() if isinstance(value, str) else ""
    url = urlsplit(url_text)
    if url.scheme != "https" or not url.hostname or url.username is not None:
        raise VideoSumError(f"百炼 ASR {stage}失败：服务未返回有效的 HTTPS 地址。")
    return url_text


def _response_body(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _describe_error(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if not isinstance(value, dict):
        return ""
    return " ".join(
        str(value[key]).strip()
        for key in ("code", "message")
        if value.get(key) is not None and str(value[key]).strip()
    )


def _response_json(response: httpx.Response, stage: str) -> dict:
    try:
        parsed = response.json()
    except ValueError:
        parsed = None
    if (
        isinstance(parsed, dict)
        and response.is_success
        and not parsed.get("code")
        and not parsed.get("error")
    ):
        return parsed
    body = parsed if isinstance(parsed, dict) else {}
    detail = _describe_error(body.get("error")) or _describe_error(body)
    message = f"百炼 ASR {stage}失败（HTTP {response.status_code}）：{detail or '响应无有效结果'}"
    if response.status_code in {401, 403}:
        raise TranscriptionAuthenticationError(message)
    raise VideoSumError(message)


def _milliseconds_to_seconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    seconds = float(value) / 1000.0
    return seconds if seconds >= 0 else None


def _read_file_transcript(body: dict) -> FileTranscript:
    texts: list[str] = []
    segments: list[dict[str, object]] = []
    transcripts = body.get("transcripts")
    for transcript in transcripts if isinstance(transcripts, list) else []:
        if not isinstance(transcript, dict):
            continue
        text = _clean_text(transcript.get("text"))
        if text:
            texts.append(text)
        sentences = transcript.get("sentences")
        for sentence in sentences if isinstance(sentences, list) else []:
            if not isinstance(sentence, dict):
                continue
            start = _milliseconds_to_seconds(sentence.get("begin_time"))
            end = _milliseconds_to_seconds(sentence.get("end_time"))
            sentence_text = _clean_text(sentence.get("text"))
            if sentence_text and start is not None and end is not None and end > start:
                segments.append({"start": start, "end": end, "text": sentence_text})
    text = "\n".join(texts) or "\n".join(str(segment["text"]) for segment in segments)
    return FileTranscript(text, segments)
