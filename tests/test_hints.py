import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.hints import ExcerptGenerator, HintEngine, is_question  # noqa: E402
from app.kb import KnowledgeBase  # noqa: E402

KB = KnowledgeBase(ROOT / "kb")


def make_engine(**kw):
    return HintEngine(KB, ExcerptGenerator(), **kw)


def test_hint_answers_price_question():
    engine = make_engine(cooldown_s=0)
    hint = engine.process("Сколько стоит годовая подписка на тариф Про?")
    assert hint is not None
    assert "62 100" in hint.text or "6 900" in hint.text
    assert hint.source_title.startswith("01")


def test_hint_answers_sla_question():
    engine = make_engine(cooldown_s=0)
    hint = engine.process("Какой у нас SLA на восстановление сервиса после аварии?")
    assert hint is not None
    assert hint.source_title.startswith("02"), hint.source_title
    assert "1 час" in hint.text or "99,9" in hint.text


def test_cooldown_suppresses_repeat():
    engine = make_engine(cooldown_s=10000)
    q = "Какой у нас SLA на восстановление сервиса после аварии?"
    assert engine.process(q) is not None
    assert engine.process(q) is None
    engine.reset()
    assert engine.process(q) is not None


def test_irrelevant_talk_gives_no_hint():
    engine = make_engine(cooldown_s=0)
    assert engine.process("Привет, как дела, что нового у тебя сегодня утром") is None


def test_short_filler_ignored():
    engine = make_engine(cooldown_s=0)
    assert engine.process("ну да") is None


def test_is_question():
    assert is_question("Сколько это стоит?")
    assert is_question("Какой у нас срок")
    assert not is_question("Ок, договорились")


def test_context_only_used_when_utterance_weak():
    engine = make_engine(cooldown_s=0)
    strong = engine.process("Какой SLA на восстановление после аварии", ["обсуждали тарифы"])
    assert strong is not None and strong.source_title.startswith("02")
