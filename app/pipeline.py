"""Сборка всего конвейера: звук -> VAD -> ASR -> подсказки."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Callable

import numpy as np

from .asr import Transcriber
from .audio import AudioSource, source_label
from .config import Config
from .hints import HintEngine
from .kb import tokenize

log = logging.getLogger(__name__)

Event = dict


class EndpointDetector:
    """Энергетический VAD: режет поток на реплики по паузам."""

    def __init__(self, sample_rate: int = 16000, frame_ms: int = 30, silence_ms: int = 450,
                 min_speech_ms: int = 350, max_utterance_s: float = 14.0,
                 preroll_ms: int = 300, energy_factor: float = 2.8, abs_floor: float = 0.004):
        self.frame_ms = frame_ms
        self.silence_frames = max(1, silence_ms // frame_ms)
        self.min_speech_frames = max(1, min_speech_ms // frame_ms)
        self.max_frames = max(1, int(max_utterance_s * 1000 / frame_ms))
        self.preroll: deque[np.ndarray] = deque(maxlen=max(1, preroll_ms // frame_ms))
        self.energy_factor = energy_factor
        self.abs_floor = abs_floor
        self.noise_floor = 0.003
        self.reset()

    def reset(self) -> None:
        self._buf: list[np.ndarray] = []
        self._silence = 0
        self._speech_frames = 0
        self._active = False

    def push(self, frame: np.ndarray) -> np.ndarray | None:
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)) + 1e-9)
        threshold = max(self.abs_floor, self.noise_floor * self.energy_factor)
        speech = rms > threshold

        if not speech and not self._active:
            self.noise_floor = 0.97 * self.noise_floor + 0.03 * rms
            self.preroll.append(frame)
            return None

        if not self._active:
            self._active = True
            self._buf = list(self.preroll) + [frame]
            self.preroll.clear()
            self._silence = 0
            self._speech_frames = 1
            return None

        self._buf.append(frame)
        if speech:
            self._silence = 0
            self._speech_frames += 1
        else:
            self._silence += 1

        if self._silence >= self.silence_frames or len(self._buf) >= self.max_frames:
            audio = np.concatenate(self._buf) if self._buf else np.zeros(0, dtype=np.float32)
            speech_enough = self._speech_frames >= self.min_speech_frames
            self.reset()
            return audio if speech_enough else None
        return None

    def flush(self) -> np.ndarray | None:
        if not self._active or self._speech_frames < self.min_speech_frames:
            self.reset()
            return None
        audio = np.concatenate(self._buf)
        self.reset()
        return audio


class Session:
    """Одна встреча: слушает сразу несколько источников и отдаёт события через callback."""

    # Микрофон слышит и колонки, поэтому реплику «я», совпавшую с только что
    # сказанным клиентом, считаем эхом и не показываем.
    ECHO_WINDOW_S = 6.0
    ECHO_SIMILARITY = 0.6

    def __init__(self, cfg: Config, transcriber: Transcriber, hints: HintEngine,
                 on_event: Callable[[Event], None]):
        self.cfg = cfg
        self.transcriber = transcriber
        self.hints = hints
        self.on_event = on_event
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._sources: list[AudioSource] = []
        self._asr_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._client_recent: deque[tuple[float, set[str]]] = deque(maxlen=8)
        self.context: list[str] = []
        self.transcript: list[dict] = []
        self.hint_list: list[dict] = []
        self.started_at = 0.0
        self.state = "idle"
        self.source_label = ""

    # ---- управление ----
    def start(self, source: AudioSource | list[AudioSource]) -> None:
        if self.running:
            raise RuntimeError("сессия уже запущена")
        sources = [source] if isinstance(source, AudioSource) else list(source)
        if not sources:
            raise ValueError("не выбран ни один источник звука")
        self._stop.clear()
        self.hints.reset()
        self._sources = sources
        self.source_label = " + ".join(source_label(s) for s in sources)
        self.context.clear()
        self.transcript.clear()
        self.hint_list.clear()
        self._client_recent.clear()
        self.started_at = time.time()
        self.state = "listening"
        self._emit({
            "type": "status", "state": self.state, "source": self.source_label,
            "sources": [
                {"label": s.label, "speaker": s.speaker, "speaker_label": s.speaker_label}
                for s in sources
            ],
        })
        self._threads = [
            threading.Thread(target=self._run, args=(s,), name=f"coach-{s.speaker}", daemon=True)
            for s in sources
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        for source in self._sources:
            source.close()
        me = threading.current_thread()
        for thread in self._threads:
            if thread.is_alive() and thread is not me:
                thread.join(timeout=5)
        self._threads = []
        self.state = "idle"
        self._emit({"type": "status", "state": self.state})

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    # ---- внутреннее ----
    def _emit(self, event: Event) -> None:
        try:
            self.on_event(event)
        except Exception:  # pragma: no cover - подписчик не должен ломать поток
            log.exception("ошибка обработчика событий")

    def _run(self, source: AudioSource) -> None:
        det = EndpointDetector(
            sample_rate=self.cfg.sample_rate,
            frame_ms=self.cfg.frame_ms,
            silence_ms=self.cfg.silence_ms,
            min_speech_ms=self.cfg.min_speech_ms,
            max_utterance_s=self.cfg.max_utterance_s,
            preroll_ms=self.cfg.preroll_ms,
            energy_factor=self.cfg.energy_factor,
            abs_floor=self.cfg.abs_floor,
        )
        last_partial = 0.0
        try:
            for frame in source.frames(self.cfg.frame_ms):
                if self._stop.is_set():
                    break
                audio = det.push(frame)
                now = time.time()
                if self.cfg.partial_interval_s > 0:
                    speech_len = sum(len(f) for f in det._buf) / self.cfg.sample_rate
                    if (
                        det._active and speech_len > 1.0
                        and now - last_partial > self.cfg.partial_interval_s
                        and speech_len < self.cfg.max_utterance_s - 0.5
                    ):
                        last_partial = now
                        with self._asr_lock:
                            partial = self.transcriber.transcribe(np.concatenate(det._buf[-60:]))
                        if partial:
                            self._emit({
                                "type": "partial", "text": partial,
                                "speaker": source.speaker,
                                "speaker_label": source.speaker_label,
                            })
                if audio is not None:
                    self._handle_utterance(audio, source)
            tail = det.flush()
            if tail is not None:
                self._handle_utterance(tail, source)
        except Exception as exc:  # источник отвалился или модель не загрузилась
            log.exception("сессия упала: %s", source.label)
            self._emit({"type": "error", "message": str(exc), "source": source.label})
        finally:
            self._finish(source)

    def _finish(self, source: AudioSource) -> None:
        """Последний источник гасит встречу, остальные просто выходят."""
        with self._state_lock:
            others = [t for t in self._threads
                      if t is not threading.current_thread() and t.is_alive()]
            if others:
                log.info("источник остановлен: %s", source.label)
                return
            if self.state == "idle":
                return
            self.state = "idle"
        self._emit({"type": "status", "state": self.state})

    def _is_echo(self, text: str) -> bool:
        tokens = set(tokenize(text))
        if len(tokens) < 2:
            return False
        now = time.time()
        for ts, other in self._client_recent:
            if now - ts > self.ECHO_WINDOW_S:
                continue
            union = tokens | other
            if union and len(tokens & other) / len(union) >= self.ECHO_SIMILARITY:
                return True
        return False

    def _handle_utterance(self, audio: np.ndarray, source: AudioSource) -> None:
        with self._asr_lock:
            text = self.transcriber.transcribe(audio).strip()
        if not text or len(text) < 2:
            return
        now = time.time()
        if source.speaker == "me" and self._is_echo(text):
            log.info("эхо микрофона отброшено: %s", text)
            self._emit({"type": "echo", "text": text, "speaker": source.speaker})
            return
        if source.speaker == "client":
            self._client_recent.append((now, set(tokenize(text))))
        item = {"type": "utterance", "text": text, "ts": now,
                "duration": round(len(audio) / self.cfg.sample_rate, 1),
                "speaker": source.speaker, "speaker_label": source.speaker_label}
        self.transcript.append(item)
        self.context.append(text)
        if len(self.context) > 10:
            self.context = self.context[-10:]
        self._emit(item)

        if source.speaker != "client":
            return
        hint = self.hints.process(text, self.context[:-1])
        if hint:
            payload = hint.as_dict()
            self.hint_list.append(payload)
            self._emit({"type": "hint", **payload})

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "running": self.running,
            "source": self.source_label,
            "transcript": self.transcript[-40:],
            "hints": self.hint_list[-20:],
            "started_at": self.started_at,
        }
