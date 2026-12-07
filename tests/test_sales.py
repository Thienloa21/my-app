import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.hints import ExcerptGenerator, HintEngine, categorize  # noqa: E402
from app.kb import KnowledgeBase  # noqa: E402

KB = KnowledgeBase(ROOT / "kb")
DEMO = ROOT / "demo" / "sales_call.wav"


def engine(**kw):
    return HintEngine(KB, ExcerptGenerator(), **kw)


def test_categorize_objection_and_price():
    assert categorize("Дорого, у нас уже есть решение", "01-тарифы.md") == "objection"
    assert categorize("Сколько стоит тариф Про на год", "01-тарифы.md") == "price"
    assert categorize("Чем вы лучше конкурентов?", "05-конкуренты.md") == "competitor"
    assert categorize("Покажите кейс по логистике", "06-кейсы.md") == "case"


def test_objection_hint_points_to_objections_doc():
    hint = engine(cooldown_s=0).process("Честно говоря, дорого, у нас уже есть решение")
    assert hint is not None
    assert hint.category == "objection"
    assert hint.source_title.startswith("04")


def test_price_hint_shows_pro_tier():
    hint = engine(cooldown_s=0).process("Сколько стоит тариф про на год")
    assert hint is not None
    assert "62 100" in hint.text or "6 900" in hint.text
    assert hint.category == "price"


def test_competitor_hint():
    hint = engine(cooldown_s=0).process("Чем вы лучше конкурентов, у аналитики про дешевле")
    assert hint is not None
    assert hint.category == "competitor"
    assert hint.source_title.startswith("05")


def test_plain_small_talk_gives_no_hint():
    assert engine(cooldown_s=0).process("Мы посмотрели предложение.") is None


def test_hint_payload_has_category_label():
    hint = engine(cooldown_s=0).process("Нам нужно согласовать с юристами и безопасностью")
    assert hint is not None
    payload = hint.as_dict()
    assert payload["category"] in {"objection", "security"}
    assert payload["category_label"]


@pytest.mark.slow
def test_sales_demo_end_to_end():
    pytest.importorskip("faster_whisper")
    from app.asr import FasterWhisperTranscriber
    from app.audio import WavSource
    from app.config import Config
    from app.pipeline import Session

    cfg = Config.from_env()
    cfg.asr_model = os.environ.get("COACH_ASR_MODEL", "small")
    events: list[dict] = []
    session = Session(
        cfg,
        FasterWhisperTranscriber(cfg.asr_model, "cpu", "int8", "ru"),
        engine(cooldown_s=0),
        events.append,
    )
    session.start(WavSource(DEMO, realtime=False))
    deadline = time.time() + 300
    while session.running and time.time() < deadline:
        time.sleep(0.2)

    transcript = " ".join(e["text"].lower() for e in events if e["type"] == "utterance")
    hints = [e for e in events if e["type"] == "hint"]
    assert "дорого" in transcript or "решение" in transcript, transcript
    assert hints, f"нет подсказок, транскрипт: {transcript}"
    cats = {h["category"] for h in hints}
    assert "objection" in cats or "price" in cats, cats
    assert any(h["source_title"].startswith(("01", "04", "05")) for h in hints)
