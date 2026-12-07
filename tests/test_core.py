import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.audio import WavSource  # noqa: E402
from app.kb import KnowledgeBase  # noqa: E402
from app.pipeline import EndpointDetector  # noqa: E402

DEMO = ROOT / "demo" / "ru_meeting.wav"


def test_kb_finds_price_by_inflected_query():
    kb = KnowledgeBase(ROOT / "kb")
    assert len(kb.chunks) > 3
    res = kb.search("сколько стоит годовая подписка на тариф Про", k=3)
    assert res, "поиск ничего не нашёл"
    top = res[0]
    assert "62 100" in top.chunk.text or "62 100" in " ".join(
        r.chunk.text for r in res[:2]
    ), [r.chunk.text[:80] for r in res]
    assert top.chunk.doc_title.startswith("01"), top.chunk.source


def test_kb_finds_sla():
    kb = KnowledgeBase(ROOT / "kb")
    text = " ".join(r.chunk.text for r in kb.search("какой SLA на восстановление после аварии", k=2))
    assert "1 час" in text or "RTO" in text


def test_kb_empty_query_returns_nothing():
    kb = KnowledgeBase(ROOT / "kb")
    assert kb.search("") == []
    assert kb.search("и в на то") == []


def test_vad_splits_on_silence():
    det = EndpointDetector(silence_ms=150, min_speech_ms=90, frame_ms=30)
    t = np.arange(480) / 16000
    silence = np.zeros(480, dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    out = []
    for _ in range(10):
        out.append(det.push(tone))
    for _ in range(10):
        out.append(det.push(silence))
    got = [x for x in out if x is not None]
    assert len(got) == 1
    assert len(got[0]) / 16000 > 0.2


def test_vad_ignores_silence():
    det = EndpointDetector()
    for _ in range(50):
        assert det.push(np.random.normal(0, 0.0005, 480).astype(np.float32)) is None


def test_wav_source_is_16k_mono():
    frames = list(WavSource(DEMO, realtime=False).frames())
    assert frames
    total = sum(len(f) for f in frames) / 16000
    assert 13.0 < total < 16.0
    assert frames[0].dtype == np.float32
