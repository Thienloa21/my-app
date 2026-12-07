"""Источники звука: системный монитор PulseAudio/PipeWire и wav-файл (демо)."""
from __future__ import annotations

import abc
import re
import shutil
import subprocess
import time
import wave
from pathlib import Path
from typing import Iterator

import numpy as np

SAMPLE_RATE = 16000


def pulse_available() -> bool:
    return bool(shutil.which("parec") and shutil.which("pactl"))


def list_sources() -> list[dict]:
    """Все входные устройства (включая <sink>.monitor — «то, что слышно в колонках»)."""
    if not pulse_available():
        return []
    try:
        out = subprocess.run(
            ["pactl", "list", "short", "sources"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    sources = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        name = parts[1]
        sources.append({
            "name": name,
            "is_monitor": name.endswith(".monitor"),
            "label": "Звук встречи" if name.endswith(".monitor") else "Микрофон",
        })
    return sources


def default_monitor() -> str | None:
    """monitor-источник для устройства вывода по умолчанию."""
    if not pulse_available():
        return None
    try:
        sink = subprocess.run(
            ["pactl", "get-default-sink"], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        sink = ""
    sources = list_sources()
    if sink:
        for src in sources:
            if src["name"] == f"{sink}.monitor":
                return src["name"]
    for src in sources:
        if src["is_monitor"]:
            return src["name"]
    return None


def resample(data: np.ndarray, src_rate: int, dst_rate: int = SAMPLE_RATE) -> np.ndarray:
    if src_rate == dst_rate or len(data) == 0:
        return data.astype(np.float32)
    n = int(round(len(data) * dst_rate / src_rate))
    idx = np.linspace(0, len(data) - 1, n)
    return np.interp(idx, np.arange(len(data)), data).astype(np.float32)


class AudioSource(abc.ABC):
    """Контракт источника звука: поток моно-фреймов float32 с частотой 16 кГц."""

    kind = "base"
    label = "источник"

    @abc.abstractmethod
    def frames(self, frame_ms: int = 30) -> Iterator[np.ndarray]:
        """Бесконечный (до конца записи) поток фреймов; закрывается через close()."""

    def close(self) -> None:
        return None


class PulseSource(AudioSource):
    """Поток с любого источника PulseAudio: monitor (звук встречи) или микрофон."""

    def __init__(self, device: str, label: str = ""):
        self.device = device
        self.label = label or device
        self.kind = "monitor" if device.endswith(".monitor") else "mic"
        self._proc: subprocess.Popen | None = None

    def frames(self, frame_ms: int = 30) -> Iterator[np.ndarray]:
        block = int(SAMPLE_RATE * frame_ms / 1000)
        cmd = [
            "parec", f"--device={self.device}", "--format=s16le",
            f"--rate={SAMPLE_RATE}", "--channels=1", "--raw", "--latency-msec=80",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert self._proc.stdout is not None
        try:
            while True:
                raw = self._proc.stdout.read(block * 2)
                if not raw or len(raw) < block * 2:
                    break
                yield np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        finally:
            self.close()

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()


class WavSource(AudioSource):
    """Проигрывает wav в реальном времени — для демо и тестов без звуковой карты."""

    def __init__(self, path: Path | str, realtime: bool = True):
        self.path = Path(path)
        self.realtime = realtime
        self.kind = "demo"
        self.label = f"демо: {self.path.name}"

    def frames(self, frame_ms: int = 30) -> Iterator[np.ndarray]:
        block = int(SAMPLE_RATE * frame_ms / 1000)
        with wave.open(str(self.path)) as w:
            sr = w.getframerate()
            ch = w.getnchannels()
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1)
        data = resample(data, sr)
        for i in range(0, len(data), block):
            chunk = data[i : i + block]
            if len(chunk) < block:
                chunk = np.pad(chunk, (0, block - len(chunk)))
            yield chunk
            if self.realtime:
                time.sleep(frame_ms / 1000)


def make_source(kind: str, arg: str | None, demo_path: Path) -> AudioSource:
    if kind == "demo":
        return WavSource(demo_path)
    if kind == "mic":
        return PulseSource(arg or "@DEFAULT_SOURCE@")
    if kind == "monitor":
        device = arg or default_monitor()
        if not device:
            raise RuntimeError(
                "Не найден monitor-источник. Проверьте `pactl list short sources` "
                "или укажите устройство явно."
            )
        return PulseSource(device)
    raise ValueError(f"неизвестный источник: {kind}")


__all__ = [
    "AudioSource", "PulseSource", "WavSource", "make_source",
    "list_sources", "default_monitor", "pulse_available", "resample", "SAMPLE_RATE",
]
