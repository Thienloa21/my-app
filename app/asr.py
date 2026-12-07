"""Распознавание речи. Основной движок — faster-whisper (локально, без облака)."""
from __future__ import annotations

import abc
import logging
import threading

import numpy as np

log = logging.getLogger(__name__)


class Transcriber(abc.ABC):
    """Контракт движка распознавания речи."""

    name = "base"

    @abc.abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Возвращает текст реплики (пустая строка, если речи нет)."""

    def warmup(self) -> None:
        """Заранее загружает модель, чтобы первая реплика не ждала."""
        return None


class FasterWhisperTranscriber(Transcriber):
    def __init__(self, model_size: str = "small", device: str = "cpu",
                 compute_type: str = "int8", language: str = "ru"):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language or None
        self._model = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"faster-whisper:{self.model_size}"

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            log.info("загружаю модель %s на %s", self.model_size, self.device)
            self._model = WhisperModel(
                self.model_size, device=self.device, compute_type=self.compute_type
            )
        return self._model

    def warmup(self) -> None:
        self._load()

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        if len(audio) < sample_rate * 0.25:
            return ""
        model = self._load()
        with self._lock:
            segments, _info = model.transcribe(
                audio.astype(np.float32),
                language=self.language,
                beam_size=1,
                best_of=1,
                vad_filter=False,
                condition_on_previous_text=False,
                without_timestamps=True,
            )
            parts = [seg.text.strip() for seg in segments]
        return " ".join(p for p in parts if p).strip()


class EchoTranscriber(Transcriber):
    """Заглушка для тестов пайплайна без модели: возвращает маркер вместо текста."""

    name = "echo"

    def warmup(self) -> None:
        pass

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        return f"[аудио {len(audio) / sample_rate:.1f} с]"


def build_transcriber(cfg) -> Transcriber:
    import os

    if os.environ.get("COACH_ASR", "auto") == "echo":
        return EchoTranscriber()
    return FasterWhisperTranscriber(
        model_size=cfg.asr_model,
        device=cfg.asr_device,
        compute_type=cfg.asr_compute,
        language=cfg.language,
    )
