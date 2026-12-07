import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("faster_whisper")

from app.asr import FasterWhisperTranscriber  # noqa: E402
from app.audio import WavSource  # noqa: E402
from app.config import Config  # noqa: E402
from app.hints import ExcerptGenerator, HintEngine  # noqa: E402
from app.kb import KnowledgeBase  # noqa: E402
from app.pipeline import Session  # noqa: E402

DEMO = ROOT / "demo" / "ru_meeting.wav"


@pytest.mark.slow
def test_end_to_end_demo_gives_transcript_and_hint():
    cfg = Config.from_env()
    cfg.asr_model = os.environ.get("COACH_ASR_MODEL", "tiny")
    trunk = FasterWhisperTranscriber(cfg.asr_model, "cpu", "int8", "ru")
    engine = HintEngine(KnowledgeBase(ROOT / "kb"), ExcerptGenerator(), min_score=1.6, cooldown_s=0)

    events: list[dict] = []
    session = Session(cfg, trunk, engine, events.append)
    session.start(WavSource(DEMO, realtime=False))
    deadline = time.time() + 180
    while session.running and time.time() < deadline:
        time.sleep(0.2)

    utterances = [e["text"].lower() for e in events if e["type"] == "utterance"]
    hints = [e for e in events if e["type"] == "hint"]
    transcript = " ".join(utterances)

    assert utterances, f"речь не распознана, события: {events[:5]}"
    assert "тариф" in transcript or "подписк" in transcript, transcript
    assert "sla" in transcript or "авари" in transcript, transcript
    assert hints, f"подсказок нет, транскрипт: {transcript}"
    assert any(h["source_title"].startswith(("01", "02")) for h in hints), [h["source_title"] for h in hints]
