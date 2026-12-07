"""Настройки приложения. Всё переопределяется переменными окружения."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


@dataclass
class Config:
    kb_dir: Path = ROOT / "kb"

    # ASR
    asr_model: str = "small"
    asr_device: str = "cpu"
    asr_compute: str = "int8"
    language: str = "ru"
    sample_rate: int = 16000

    # VAD / нарезка на реплики
    frame_ms: int = 30
    silence_ms: int = 600
    min_speech_ms: int = 350
    max_utterance_s: float = 14.0
    preroll_ms: int = 300
    energy_factor: float = 2.8
    abs_floor: float = 0.004

    # Подсказки
    context_utterances: int = 3
    top_k: int = 3
    min_score: float = 1.6
    cooldown_s: float = 45.0
    # Частичный транскрипт по ходу реплики. По умолчанию выключен: whisper всё
    # равно считает 30-секундное окно, и на CPU частичные распознавания
    # удлиняют обработку финальных. Включается COACH_PARTIAL_S=3.
    partial_interval_s: float = 0.0

    # LLM (OpenAI-совместимый API: Ollama, llama.cpp, vLLM и т.п.)
    llm_base_url: str = ""
    llm_model: str = "qwen2.5:7b-instruct"
    llm_api_key_env: str = "COACH_LLM_API_KEY"
    llm_timeout_s: float = 20.0

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            kb_dir=Path(os.environ.get("COACH_KB_DIR", str(ROOT / "kb"))),
            asr_model=os.environ.get("COACH_ASR_MODEL", "small"),
            asr_device=os.environ.get("COACH_ASR_DEVICE", "cpu"),
            asr_compute=os.environ.get("COACH_ASR_COMPUTE", "int8"),
            language=os.environ.get("COACH_LANGUAGE", "ru"),
            silence_ms=_int("COACH_SILENCE_MS", 450),
            min_score=_float("COACH_MIN_SCORE", 1.6),
            cooldown_s=_float("COACH_COOLDOWN_S", 45.0),
            partial_interval_s=_float("COACH_PARTIAL_S", 0.0),
            llm_base_url=os.environ.get("COACH_LLM_BASE_URL", ""),
            llm_model=os.environ.get("COACH_LLM_MODEL", "qwen2.5:7b-instruct"),
            llm_timeout_s=_float("COACH_LLM_TIMEOUT_S", 20.0),
        )

    @property
    def asr_enabled(self) -> bool:
        return os.environ.get("COACH_ASR", "auto") != "off"
