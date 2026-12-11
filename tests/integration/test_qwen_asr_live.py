"""Run against Bailian with DASHSCOPE_API_KEY and BILISUM_QWEN_ASR_BASE_URL."""

import os
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from video_sum_core.models.tasks import InputType, TaskInput
from video_sum_core.pipeline.base import PipelineContext
from video_sum_core.pipeline.real import PipelineSettings, RealPipelineRunner
from video_sum_core.qwen_asr import FILETRANS_MODEL, NATIVE_SYNC_MODEL, OPENAI_ASR_MODEL


@pytest.mark.parametrize(
    ("model", "suffix"),
    [
        (NATIVE_SYNC_MODEL, ""),
        (FILETRANS_MODEL, "/api/v1/services/audio/asr/transcription"),
        (OPENAI_ASR_MODEL, "/compatible-mode/v1"),
    ],
)
def test_live_connection_and_local_audio_transcription(model, suffix, tmp_path, monkeypatch):
    key = os.environ.get("DASHSCOPE_API_KEY")
    base_url = os.environ.get("BILISUM_QWEN_ASR_BASE_URL")
    if not key or not base_url:
        pytest.skip("Requires explicit Bailian credentials and workspace URL.")

    monkeypatch.setenv("VIDEO_SUM_APP_DATA_ROOT", str(tmp_path))
    from video_sum_service.routers.system import router

    config = {
        "transcription_provider": "multimodal",
        "multimodal_asr_model": model,
        "multimodal_asr_base_url": base_url.rstrip("/") + suffix,
        "multimodal_asr_api_key": key,
    }
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post("/api/v1/asr/test", json=config)
    assert response.status_code == 200, response.json().get("detail")
    assert "语音识别" in response.json()["responsePreview"]

    sample = (
        Path(__file__).resolve().parents[2]
        / "apps/service/src/video_sum_service/assets/asr_test_zh.wav"
    )
    runner = RealPipelineRunner(PipelineSettings(tasks_dir=tmp_path / "tasks", **config))
    result = runner.run_transcription(PipelineContext(
        task_id="qwen-live",
        task_input=TaskInput(input_type=InputType.AUDIO_FILE, source=str(sample)),
    ))
    assert "语音识别" in result.transcript
    assert result.segments
    assert "语音识别" in (result.task_dir / "transcript.txt").read_text(encoding="utf-8")
    if model == FILETRANS_MODEL:
        assert all(0 <= segment["start"] < segment["end"] for segment in result.segments)
        assert result.segments[0]["start"] > 0
