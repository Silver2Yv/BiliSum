"""Pipeline integration tests for the Bailian Qwen ASR models."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import httpx
import pytest
from video_sum_core.errors import VideoSumError
from video_sum_core.pipeline.real import PipelineSettings, RealPipelineRunner
from video_sum_core.qwen_asr import (
    FILETRANS_MODEL,
    NATIVE_SYNC_MODEL,
    OPENAI_ASR_MODEL,
    FileTranscript,
)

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


def _runner(
    tmp_path: Path,
    *,
    model: str,
    base_url: str = WORKSPACE,
    chunk_duration_seconds: int = 180,
) -> RealPipelineRunner:
    return RealPipelineRunner(
        PipelineSettings(
            tasks_dir=tmp_path,
            transcription_provider="multimodal",
            multimodal_asr_base_url=base_url,
            multimodal_asr_model=model,
            multimodal_asr_api_key="sk-test",
            multimodal_asr_chunk_duration_seconds=chunk_duration_seconds,
        )
    )


def _install_transport(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    real_client = httpx.Client

    def factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("video_sum_core.pipeline.real.httpx.Client", factory)


def test_qwen_native_sync_small_audio_uses_native_endpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"small-audio")
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"output": {"text": "识别结果。"}})

    _install_transport(monkeypatch, handler)
    events: list[tuple[object, ...]] = []
    runner = _runner(tmp_path / "tasks", model=NATIVE_SYNC_MODEL, base_url=WORKSPACE + "/api/v1")
    transcript, segments = runner._transcribe_with_multimodal(
        audio, 12.0, lambda *args: events.append(args)
    )

    assert seen["url"] == f"{WORKSPACE}/api/v1/services/aigc/multimodal-generation/generation"
    payload = seen["payload"]
    assert payload["model"] == NATIVE_SYNC_MODEL
    assert payload["parameters"] == {"format": "mp3"}
    audio_uri = payload["input"]["messages"][0]["content"][0]["input_audio"]["data"]
    assert audio_uri == "data:audio/mpeg;base64," + base64.b64encode(b"small-audio").decode()
    assert transcript == "[00:00] 识别结果。"
    assert segments == [{"start": 0.0, "end": 12.0, "text": "识别结果。"}]
    assert events and events[0][0] == "transcribing"


def test_qwen_openai_sync_small_audio_uses_compatible_endpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"small-audio")
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "兼容结果。"}}]})

    _install_transport(monkeypatch, handler)
    runner = _runner(
        tmp_path / "tasks",
        model=OPENAI_ASR_MODEL,
        base_url=WORKSPACE + "/compatible-mode/v1",
    )
    transcript, segments = runner._transcribe_with_multimodal(audio, 12.0, lambda *args: None)

    assert seen["url"] == f"{WORKSPACE}/compatible-mode/v1/chat/completions"
    payload = seen["payload"]
    assert payload["model"] == OPENAI_ASR_MODEL
    assert payload["stream"] is False
    assert transcript == "[00:00] 兼容结果。"
    assert segments == [{"start": 0.0, "end": 12.0, "text": "兼容结果。"}]


def test_qwen_sync_chunk_durations_stay_below_the_service_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio_path = tmp_path / "long.mp3"
    audio_path.write_bytes(b"fake audio")
    ffmpeg_exe = tmp_path / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    ffmpeg_exe.write_text("", encoding="utf-8")
    commands: list[list[str]] = []

    class FakeCompletedProcess:
        stdout = ""
        stderr = ""
        returncode = 0

    def fake_run(command, *args, **kwargs):
        command = [str(item) for item in command]
        commands.append(command)
        Path(command[-1]).write_bytes(b"chunk")
        return FakeCompletedProcess()

    payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"output": {"text": "片段"}})

    monkeypatch.setattr("video_sum_core.pipeline.real.ffmpeg_location", lambda: ffmpeg_exe)
    monkeypatch.setattr("video_sum_core.pipeline.real.subprocess.run", fake_run)
    _install_transport(monkeypatch, handler)

    runner = _runner(
        tmp_path / "tasks",
        model=NATIVE_SYNC_MODEL,
        chunk_duration_seconds=600,
    )
    transcript, segments = runner._transcribe_with_multimodal(audio_path, 601.0, lambda *args: None)

    assert len(commands) == 3
    durations = [float(command[command.index("-t") + 1]) for command in commands]
    starts = [float(command[command.index("-ss") + 1]) for command in commands]
    assert durations == [288.0, 290.0, 290.0]
    assert starts == [0.0, 286.0, 574.0]
    assert all(duration < 300 for duration in durations)
    assert len(payloads) == 3
    assert all(payload["parameters"] == {"format": "mp3"} for payload in payloads)
    assert transcript.count("片段") == 3
    assert len(segments) == 3


def test_qwen_sync_large_audio_with_unknown_duration_fails_clearly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio_path = tmp_path / "large.mp3"
    audio_path.write_bytes(b"0" * (8 * 1024 * 1024))
    ffmpeg_exe = tmp_path / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    ffprobe_exe = tmp_path / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    ffmpeg_exe.write_text("", encoding="utf-8")
    ffprobe_exe.write_text("", encoding="utf-8")

    class FailedProcess:
        stdout = ""
        stderr = ""
        returncode = 1

    monkeypatch.setattr("video_sum_core.pipeline.real.ffmpeg_location", lambda: ffmpeg_exe)
    monkeypatch.setattr(
        "video_sum_core.pipeline.real.subprocess.run",
        lambda *args, **kwargs: FailedProcess(),
    )

    runner = _runner(tmp_path / "tasks", model=NATIVE_SYNC_MODEL)
    with pytest.raises(VideoSumError, match="Unable to determine audio duration"):
        runner._transcribe_with_multimodal(audio_path, None, lambda *args: None)


def test_qwen_filetrans_pipeline_returns_timestamped_transcript(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"audio-bytes")
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/v1/uploads":
            calls.append("policy")
            return httpx.Response(200, json={"data": POLICY})
        if request.method == "POST" and request.url.host == "oss.example.com":
            calls.append("upload")
            assert b"audio-bytes" in request.read()
            return httpx.Response(200, text="")
        if (
            request.method == "POST"
            and request.url.path == "/api/v1/services/audio/asr/transcription"
        ):
            calls.append("submit")
            return httpx.Response(
                200,
                json={"output": {"task_id": "task-1", "task_status": "PENDING"}},
            )
        if request.method == "GET" and request.url.path == "/api/v1/tasks/task-1":
            calls.append("poll")
            return httpx.Response(
                200,
                json={
                    "output": {
                        "task_id": "task-1",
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
                json={
                    "transcripts": [
                        {
                            "text": "第一句。第二句。",
                            "sentences": [
                                {"begin_time": 160, "end_time": 1620, "text": "第一句。"},
                                {"begin_time": 1620, "end_time": 3000, "text": "第二句。"},
                            ],
                        }
                    ]
                },
            )
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    _install_transport(monkeypatch, handler)
    events: list[tuple[object, ...]] = []
    runner = _runner(tmp_path / "tasks", model=FILETRANS_MODEL)
    transcript, segments = runner._transcribe_with_multimodal(
        audio, 3600.0, lambda *args: events.append(args)
    )

    assert calls == ["policy", "upload", "submit", "poll", "result"]
    assert transcript == "[00:00] 第一句。\n[00:01] 第二句。"
    assert segments == [
        {"start": 0.16, "end": 1.62, "text": "第一句。"},
        {"start": 1.62, "end": 3.0, "text": "第二句。"},
    ]
    assert any(event[0] == "transcribing" and "转写完成" in str(event[2]) for event in events)


def test_qwen_filetrans_pipeline_builds_fallback_segments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"audio-bytes")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/v1/uploads":
            return httpx.Response(200, json={"data": POLICY})
        if request.method == "POST" and request.url.host == "oss.example.com":
            return httpx.Response(200, text="")
        if request.method == "POST" and request.url.path.endswith("/transcription"):
            return httpx.Response(
                200,
                json={"output": {"task_id": "task-2", "task_status": "PENDING"}},
            )
        if request.method == "GET" and request.url.path == "/api/v1/tasks/task-2":
            return httpx.Response(
                200,
                json={
                    "output": {
                        "task_id": "task-2",
                        "task_status": "SUCCEEDED",
                        "results": [
                            {
                                "subtask_status": "SUCCEEDED",
                                "transcription_url": "https://result.example.com/t2.json",
                            }
                        ],
                    }
                },
            )
        if request.method == "GET" and request.url.host == "result.example.com":
            return httpx.Response(
                200,
                json={"transcripts": [{"text": "没有句级时间戳的整段文本。"}]},
            )
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    _install_transport(monkeypatch, handler)
    runner = _runner(tmp_path / "tasks", model=FILETRANS_MODEL)
    transcript, segments = runner._transcribe_with_multimodal(audio, 20.0, lambda *args: None)

    assert transcript == "[00:00] 没有句级时间戳的整段文本。"
    assert segments
    assert all(0 <= segment["start"] < segment["end"] <= 20.0 for segment in segments)


def test_qwen_filetrans_pipeline_rejects_empty_transcript(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"audio-bytes")

    monkeypatch.setattr(
        "video_sum_core.pipeline.real.QwenAsr.transcribe_file",
        lambda self, audio_file, suffix, **kwargs: FileTranscript("", []),
    )
    runner = _runner(tmp_path / "tasks", model=FILETRANS_MODEL)
    with pytest.raises(VideoSumError, match="转写结果为空"):
        runner._transcribe_with_multimodal(audio, 20.0, lambda *args: None)
