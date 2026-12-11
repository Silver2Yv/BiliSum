"""HTTP protocols for DashScope's recorded-audio Qwen ASR models."""

import base64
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


@dataclass
class FileTranscript:
    text: str
    segments: list[dict[str, object]]


class QwenAsr:
    def __init__(self, client: httpx.Client, base_url: str, model: str, api_key: str):
        url = urlsplit(base_url.strip())
        if not url.hostname or url.scheme not in {"http", "https"} or url.username is not None:
            raise TranscriptionConfigurationError("请填写有效的百炼业务空间 URL。")
        path = url.path.rstrip("/")
        for suffix in ("/api/v1", "/compatible-mode/v1"):
            prefix, marker, _ = path.partition(suffix)
            if marker:
                path = prefix
                break
        if not api_key:
            raise TranscriptionConfigurationError("请填写百炼 API Key。")
        self.root = urlunsplit((url.scheme, url.netloc, path, "", ""))
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.client = client
        self.model = model

    def transcribe_audio(self, audio: bytes, mime_type: str) -> str:
        data = base64.b64encode(audio).decode("ascii")
        messages = [{
            "role": "user",
            "content": [{
                "type": "input_audio",
                "input_audio": {"data": f"data:{mime_type};base64,{data}"},
            }],
        }]
        payload = {"model": self.model}
        if self.model == NATIVE_SYNC_MODEL:
            audio_format = {"audio/mpeg": "mp3", "audio/mp4": "m4a"}.get(
                mime_type, mime_type.removeprefix("audio/")
            )
            payload.update(input={"messages": messages}, parameters={"format": audio_format})
            response = self.client.post(
                f"{self.root}/api/v1/services/aigc/multimodal-generation/generation",
                headers=self.headers,
                json=payload,
            )
            result = _response_json(response, "同步转写")
            return str((result.get("output") or {}).get("text") or "").strip()

        payload.update(messages=messages, stream=False)
        response = self.client.post(
            f"{self.root}/compatible-mode/v1/chat/completions",
            headers=self.headers,
            json=payload,
        )
        result = _response_json(response, "同步转写")
        choices = result.get("choices") or []
        return str(choices[0]["message"].get("content") or "").strip() if choices else ""

    def _upload(self, audio: BinaryIO, suffix: str) -> str:
        response = self.client.get(
            f"{self.root}/api/v1/uploads",
            headers=self.headers,
            params={"action": "getPolicy", "model": self.model},
        )
        data = _response_json(response, "获取上传凭证").get("data") or {}
        filename = f"{uuid4().hex}{suffix}"
        try:
            key = f"{data['upload_dir']}/{filename}"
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

        response = self.client.post(upload_host, data=form, files={"file": (filename, audio)})
        if not response.is_success:
            raise VideoSumError(f"百炼 ASR 音频上传失败：HTTP {response.status_code}。")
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
        task_id = (_response_json(response, "提交转写").get("output") or {}).get("task_id")
        if not task_id:
            raise VideoSumError("百炼 ASR 提交转写失败：未返回任务 ID。")
        url = self._wait_for_result(task_id, wait_seconds)
        response = self.client.get(_https_url(url, "下载转写结果"))
        return _read_file_transcript(_response_json(response, "下载转写结果"))

    def _wait_for_result(self, task_id: str, wait_seconds: float) -> str:
        deadline = time.monotonic() + wait_seconds
        while True:
            response = self.client.get(
                f"{self.root}/api/v1/tasks/{quote(task_id, safe='')}",
                headers=self.headers,
            )
            result = _response_json(response, "查询转写")
            output = result.get("output") or {}
            status = output.get("task_status")
            if status not in {"PENDING", "RUNNING"}:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise VideoSumError(f"百炼 ASR 等待超时，任务 ID：{task_id}。")
            time.sleep(min(2, remaining))

        subtask = next(iter(output.get("results") or []), {})
        url = subtask.get("transcription_url")
        if status == subtask.get("subtask_status") == "SUCCEEDED" and url:
            return url
        error = next((part for part in (subtask, output, result) if part.get("code") or part.get("message")), {})
        detail = " ".join(str(error[k]) for k in ("code", "message") if error.get(k))
        raise VideoSumError(f"百炼 ASR 转写失败（任务 {task_id}，{status or '未知状态'}）：{detail or '无可用结果'}")


def _https_url(value: str, stage: str) -> str:
    url = urlsplit(value)
    if url.scheme != "https" or not url.hostname or url.username is not None:
        raise VideoSumError(f"百炼 ASR {stage}失败：服务未返回有效的 HTTPS 地址。")
    return value


def _response_json(response: httpx.Response, stage: str) -> dict:
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and response.is_success and not body.get("code"):
        return body
    body = body if isinstance(body, dict) else {}
    error = body.get("error") or body
    detail = " ".join(str(error[k]) for k in ("code", "message") if error.get(k))
    message = f"百炼 ASR {stage}失败（HTTP {response.status_code}）：{detail or '响应无有效结果'}"
    if response.status_code in {401, 403}:
        raise TranscriptionAuthenticationError(message)
    raise VideoSumError(message)


def _read_file_transcript(body: dict) -> FileTranscript:
    texts: list[str] = []
    segments: list[dict[str, object]] = []
    for transcript in body.get("transcripts") or []:
        text = str(transcript.get("text") or "").strip()
        if text:
            texts.append(text)
        for sentence in transcript.get("sentences") or []:
            start = sentence.get("begin_time")
            end = sentence.get("end_time")
            text = str(sentence.get("text") or "").strip()
            if text and isinstance(start, (float, int)) and isinstance(end, (float, int)):
                segments.append({"start": start / 1000, "end": end / 1000, "text": text})
    return FileTranscript("\n".join(texts) or "\n".join(str(s["text"]) for s in segments), segments)
