"""Генерация подсказок: поиск по базе знаний + короткий ответ."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field

from .kb import KnowledgeBase, SearchResult, tokenize

QUESTION_RE = re.compile(
    r"\b(сколько|как(ой|ая|ие|им|ую)?|почему|зачем|когда|где|кто|чем|что|"
    r"можно ли|есть ли|правда ли|какие|какой)\b",
    re.IGNORECASE,
)

# Категория подсказки: менеджер сразу видит, возражение это, цена или кейс.
CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("objection", ("дорого", "не подходит", "не подойдёт", "подума", "позже", "некогда",
                   "уже есть", "уже используем", "сомнева", "не уверен", "согласовать",
                   "юрист", "безопасн", "бюджет", "не готовы", "отложим")),
    ("competitor", ("конкурент", "аналог", "вендор", "сравн", "другие", "альтернатив")),
    ("case", ("кейс", "пример", "опыт", "как у других", "аналогичный проект")),
    ("price", ("цена", "цену", "стоит", "стоимость", "скидк", "тариф", "сколько")),
]

SOURCE_CATEGORY = {
    "01-тарифы.md": "price",
    "02-надёжность.md": "fact",
    "03-безопасность.md": "security",
    "04-возражения.md": "objection",
    "05-конкуренты.md": "competitor",
    "06-кейсы.md": "case",
}

CATEGORY_LABELS = {
    "objection": "возражение",
    "competitor": "конкурент",
    "case": "кейс",
    "price": "цена",
    "security": "безопасность",
    "fact": "факт",
}


def categorize(text: str, source: str) -> str:
    low = text.lower()
    for category, markers in CATEGORY_RULES:
        if any(marker in low for marker in markers):
            return category
    return SOURCE_CATEGORY.get(source, "fact")


@dataclass
class Hint:
    id: str
    created_at: float
    query: str
    text: str
    source_title: str
    source_path: str
    score: float
    engine: str
    category: str = "fact"
    sources: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "ts": self.created_at,
            "query": self.query,
            "text": self.text,
            "source_title": self.source_title,
            "source_path": self.source_path,
            "score": round(self.score, 2),
            "engine": self.engine,
            "category": self.category,
            "category_label": CATEGORY_LABELS.get(self.category, self.category),
            "sources": self.sources,
        }


def is_question(text: str) -> bool:
    return "?" in text or bool(QUESTION_RE.search(text))


def best_excerpt(query: str, result: SearchResult, limit: int = 320) -> str:
    """Короткий ответ: фрагмент базы знаний, ужатый до 2–3 предложений.

    Чанки строятся по абзацам, поэтому выбирать предложение внутри больше не нужно:
    вызов оставлен с прежней сигнатурой для совместимости генераторов.
    """
    text = re.sub(r"\s+", " ", result.chunk.text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[: end + 1] if end > 60 else cut.rsplit(" ", 1)[0] + "…"


class ExcerptGenerator:
    """Без LLM: подсказка = самый релевантный фрагмент базы знаний."""

    name = "excerpt"

    def generate(self, query: str, results: list[SearchResult]) -> tuple[str, str]:
        top = results[0]
        return best_excerpt(query, top), self.name


class LLMGenerator:
    """Ответ по найденному контексту через OpenAI-совместимый API (Ollama, vLLM...)."""

    name = "llm"

    SYSTEM = (
        "Ты — ассистент менеджера по продажам на звонке с клиентом. Тебе дают реплику "
        "клиента и фрагменты внутренней базы знаний. Дай 1–2 предложения, которые менеджер "
        "может сразу произнести вслух: коротко, по делу, только фактами из фрагментов. "
        "Если это возражение — сначала признай его, затем приведи контраргумент или цифру. "
        "Если в фрагментах нет ответа — верни ровно NO_ANSWER. Без вступлений и вежливости. "
        "Числа, сроки и названия приводи дословно."
    )

    def __init__(self, base_url: str, model: str, api_key_env: str = "", timeout: float = 20.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self._fallback = ExcerptGenerator()

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"llm:{self.model}"

    def _api_key(self) -> str:
        import os

        return os.environ.get(self.api_key_env, "") if self.api_key_env else ""

    def generate(self, query: str, results: list[SearchResult]) -> tuple[str, str]:
        context = "\n\n".join(
            f"[{i+1}] {r.chunk.doc_title} — {r.chunk.heading}\n{r.chunk.text}"
            for i, r in enumerate(results[:3])
        )
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": 220,
            "messages": [
                {"role": "system", "content": self.SYSTEM},
                {"role": "user", "content": f"Вопрос: {query}\n\nБаза знаний:\n{context}"},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self._api_key()}"} if self._api_key() else {}),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode())
            text = data["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError):
            return self._fallback.generate(query, results)
        if not text or "NO_ANSWER" in text:
            return "", "llm:none"
        return re.sub(r"\s+", " ", text), self.name


class HintEngine:
    def __init__(self, kb: KnowledgeBase, generator, min_score: float = 1.6,
                 cooldown_s: float = 45.0, top_k: int = 3):
        self.kb = kb
        self.generator = generator
        self.min_score = min_score
        self.cooldown_s = cooldown_s
        self.top_k = top_k
        self._last_shown: dict[str, float] = {}
        self._last_query: dict[str, float] = {}

    def reset(self) -> None:
        """Сбрасывает историю показанных подсказок (новая встреча)."""
        self._last_shown.clear()
        self._last_query.clear()

    def _cooled_down(self, chunk_id: str, now: float) -> bool:
        last = self._last_shown.get(chunk_id)
        return last is None or (now - last) >= self.cooldown_s

    def process(self, utterance: str, context: list[str] | None = None) -> Hint | None:
        text = (utterance or "").strip()
        if len(tokenize(text)) < 2:
            return None

        # Подсказка нужна на вопрос или возражение клиента, а не на каждую фразу:
        # обычная реплика должна быть уверенно релевантной, чтобы её комментировать.
        signal = is_question(text) or any(
            marker in text.lower()
            for _, markers in CATEGORY_RULES for marker in markers
        )

        results = self.kb.search(text, k=self.top_k)
        best = results[0].score if results else 0.0
        # Контекст подмешиваем только к реплике-сигналу, которая сама по себе
        # не даёт ответа («а сколько это стоит?» после обсуждения тарифов).
        if context and signal and best < self.min_score:
            merged = self.kb.search(" ".join([*context[-2:], text]), k=self.top_k)
            if merged and merged[0].score > best:
                results = merged
        if not results:
            return None

        threshold = self.min_score * (0.7 if signal else 1.8)
        relevant = [r for r in results if r.score >= threshold]
        if not relevant:
            return None

        now = time.time()
        fresh = [r for r in relevant if self._cooled_down(r.chunk.id, now)]
        if not fresh:
            return None
        key = " ".join(tokenize(text))
        last_q = self._last_query.get(key)
        if last_q is not None and now - last_q < self.cooldown_s:
            return None
        top = fresh[0]

        answer, engine = self.generator.generate(text, fresh)
        if not answer:
            return None
        for r in fresh[:3]:
            self._last_shown[r.chunk.id] = now
        self._last_query[key] = now
        return Hint(
            id=uuid.uuid4().hex[:8],
            created_at=now,
            query=text,
            text=answer,
            source_title=top.chunk.doc_title,
            source_path=top.chunk.source,
            score=top.score,
            engine=engine,
            category=categorize(text, top.chunk.source),
            sources=[
                {"title": r.chunk.doc_title, "path": r.chunk.source, "heading": r.chunk.heading}
                for r in fresh[:2]
            ],
        )


def build_generator(cfg):
    if cfg.llm_base_url:
        return LLMGenerator(cfg.llm_base_url, cfg.llm_model, cfg.llm_api_key_env, cfg.llm_timeout_s)
    return ExcerptGenerator()
