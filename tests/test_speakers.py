import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.audio import AudioSource, PulseSource, SPEAKERS  # noqa: E402
from app.config import Config  # noqa: E402
from app.hints import ExcerptGenerator, HintEngine  # noqa: E402
from app.kb import KnowledgeBase  # noqa: E402
from app.pipeline import Session  # noqa: E402

KB = KnowledgeBase(ROOT / "kb")


class ToneSource(AudioSource):
    """Короткий «голос»: 0,6 с тона и пауза, после чего источник заканчивается."""

    kind = "test"

    def __init__(self, speaker: str, delay: float = 0.0):
        self.speaker = speaker
        self.label = f"тест-{speaker}"
        self.delay = delay

    def frames(self, frame_ms: int = 30):
        if self.delay:
            time.sleep(self.delay)
        n = 16000 * frame_ms // 1000
        t = np.arange(n) / 16000
        tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        for _ in range(20):
            yield tone
        for _ in range(20):
            yield np.zeros(n, dtype=np.float32)

    def close(self) -> None:
        pass


class StubASR:
    def __init__(self, texts: dict[str, str]):
        self.texts = texts
        self.default = next(iter(texts.values()), "")

    def transcribe(self, audio) -> str:
        speaker = threading.current_thread().name.removeprefix("coach-")
        return self.texts.get(speaker, self.default)

    def warmup(self) -> None:
        pass


def engine() -> HintEngine:
    return HintEngine(KB, ExcerptGenerator(), cooldown_s=0)


def run(sources, texts: dict[str, str] | None = None) -> list[dict]:
    texts = texts or {"client": "Сколько стоит тариф Про на год",
                      "me": "Сколько стоит тариф Про на год"}
    events: list[dict] = []
    cfg = Config()
    cfg.partial_interval_s = 0
    session = Session(cfg, StubASR(texts), engine(), events.append)
    session.start(sources)
    deadline = time.time() + 10
    while session.running and time.time() < deadline:
        time.sleep(0.05)
    session.stop()
    return events


def utterances(events):
    return [e for e in events if e["type"] == "utterance"]


def test_pulse_sources_have_speaker_roles():
    assert SPEAKERS == {"me": "Я", "client": "Клиент"}
    assert PulseSource("alsa_output.pci.analog-stereo.monitor").speaker == "client"
    assert PulseSource("alsa_input.pci.analog-stereo").speaker == "me"
    assert PulseSource("alsa_input.usb.mic", speaker="client").speaker_label == "Клиент"


def test_microphone_utterance_is_marked_as_me():
    events = run(ToneSource("me"))
    said = utterances(events)
    assert said, events
    assert said[0]["speaker"] == "me"
    assert said[0]["speaker_label"] == "Я"
    assert not [e for e in events if e["type"] == "hint"], "подсказки только на слова клиента"


def test_client_utterance_gets_hint_and_label():
    events = run(ToneSource("client"))
    said = utterances(events)
    assert said and said[0]["speaker"] == "client"
    assert said[0]["speaker_label"] == "Клиент"
    hints = [e for e in events if e["type"] == "hint"]
    assert hints and hints[0]["category"] == "price"


def test_two_sources_are_labeled_separately():
    events = run(
        [ToneSource("client"), ToneSource("me", delay=0.4)],
        {"client": "Сколько стоит тариф Про на год", "me": "Да, давайте обсудим"},
    )
    labels = {e["speaker_label"] for e in utterances(events)}
    assert labels == {"Клиент", "Я"}, events


def test_microphone_echo_of_client_is_dropped():
    events = run([ToneSource("client"), ToneSource("me", delay=0.4)])
    said = utterances(events)
    assert [e["speaker"] for e in said] == ["client"], said
    assert [e for e in events if e["type"] == "echo"], events
