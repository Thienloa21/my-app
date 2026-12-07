"""Локальная база знаний: разбор markdown, лемматизация и BM25-поиск.

Никаких внешних сервисов: индекс строится в памяти при старте.
Для нескольких сотен документов этого достаточно; для больших баз
поиск меняется на эмбеддинги + pgvector, интерфейс KnowledgeBase при этом не трогаем.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

_WORD = re.compile(r"[a-zа-яё0-9]+(?:[-'][a-zа-яё0-9]+)*", re.IGNORECASE)

STOPWORDS = set(
    """и в во не что он на я с со как а то все она так его но да ты к у же вы за бы
    по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли
    если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя
    ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без
    будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой
    совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех
    никогда можно при наконец два об другой хоть после над больше тот через эти нас
    всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда
    лучше чуть том нельзя такой им более всегда конечно всю между это пожалуйста
    добрый день здравствуйте коллеги вопрос скажите подскажите""".split()
)

try:  # лемматизация русского; без pymorphy3 работает усечённый стеммер
    import pymorphy3

    _MORPH = pymorphy3.MorphAnalyzer()

    def _normalize(word: str) -> str:
        return _MORPH.parse(word)[0].normal_form

except Exception:  # pragma: no cover - резервный путь
    _MORPH = None

    def _normalize(word: str) -> str:
        for suffix in (
            "иями", "ями", "ами", "ов", "ев", "ий", "ый", "ая", "ое", "ые", "ых",
            "ами", "ями", "ой", "ей", "ам", "ям", "ах", "ях", "ии", "ия", "ов",
            "а", "я", "ы", "и", "е", "у", "ю", "о",
        ):
            if len(word) > len(suffix) + 3 and word.endswith(suffix):
                return word[: -len(suffix)]
        return word


@lru_cache(maxsize=200_000)
def lemma(word: str) -> str:
    return _normalize(word.lower())


def tokenize(text: str) -> list[str]:
    out = []
    for i, raw in enumerate(_WORD.findall(text)):
        # Слово с заглавной буквы не в начале фразы — это имя продукта
        # («тариф Про»), даже если строчное совпадает с предлогом.
        proper_name = raw[:1].isupper() and i > 0
        if raw.lower() in STOPWORDS and not proper_name:
            continue
        if len(raw) < 2 and not raw.isdigit():
            continue
        out.append(lemma(raw.lower()))
    return out


@dataclass
class Chunk:
    id: str
    doc_title: str
    source: str
    heading: str
    text: str
    tokens: list[str] = field(default_factory=list, repr=False)


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Разбивает markdown на (заголовок, текст) по заголовкам любого уровня."""
    sections: list[tuple[str, list[str]]] = []
    heading = ""
    body: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if m:
            if body and any(b.strip() for b in body):
                sections.append((heading, body))
            heading = m.group(2).strip()
            body = []
        else:
            body.append(line)
    if body and any(b.strip() for b in body):
        sections.append((heading, body))
    return [(h, "\n".join(b).strip()) for h, b in sections]


def _chunk_section(heading: str, body: str, max_chars: int = 900) -> list[str]:
    """Один абзац — один чанк: и поиск, и подсказка работают на одном уровне."""
    chunks: list[str] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", body)):
        if not para:
            continue
        para = re.sub(r"[ \t]+", " ", para)
        if len(para) <= max_chars:
            chunks.append(para)
            continue
        buf = ""
        for sentence in re.split(r"(?<=[.!?])\s+", para):
            if buf and len(buf) + len(sentence) > max_chars:
                chunks.append(buf.strip())
                buf = sentence
            else:
                buf = f"{buf} {sentence}".strip()
        if buf:
            chunks.append(buf)
    return chunks or [heading]


def entity_terms(text: str) -> set[str]:
    """Слова с заглавной буквы (кроме первого в фразе) — имена продуктов и людей."""
    terms: set[str] = set()
    for i, raw in enumerate(_WORD.findall(text)):
        if i > 0 and len(raw) > 1 and raw[:1].isupper():
            terms.add(lemma(raw.lower()))
    return terms


class KnowledgeBase:
    def __init__(self, directory: Path | str | None = None):
        self.directory = Path(directory) if directory else None
        self.chunks: list[Chunk] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0
        self._k1 = 1.5
        self._b = 0.75
        self.lexicon: set[str] = set()
        if self.directory:
            self.reload()

    def reload(self) -> int:
        self.chunks = []
        if not self.directory or not self.directory.exists():
            return 0
        for path in sorted(self.directory.rglob("*")):
            if path.suffix.lower() not in {".md", ".txt", ".markdown"} or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            title = path.stem
            for i, (heading, body) in enumerate(_split_sections(text)):
                if not body:
                    continue
                if i == 0 and not heading:
                    heading = title
                for j, chunk_text in enumerate(_chunk_section(heading, body)):
                    tokens = tokenize(f"{heading} {chunk_text}")
                    self.chunks.append(
                        Chunk(
                            id=f"{path.name}#{i}.{j}",
                            doc_title=title,
                            source=str(path.relative_to(self.directory)),
                            heading=heading or title,
                            text=chunk_text,
                            tokens=tokens,
                        )
                    )
        self._build_index()
        return len(self.chunks)

    def _build_index(self) -> None:
        self._df = Counter()
        for chunk in self.chunks:
            self._df.update(set(chunk.tokens))
        total = sum(len(c.tokens) for c in self.chunks)
        self._avgdl = total / len(self.chunks) if self.chunks else 0.0
        self._build_lexicon()

    def _build_lexicon(self) -> None:
        """Имена из кавычек в заголовках («Аналитики Про») — их нельзя терять как стоп-слова."""
        lexicon: set[str] = set()
        for chunk in self.chunks:
            for phrase in re.findall(r"«([^»]+)»", chunk.heading):
                for word in _WORD.findall(phrase.lower()):
                    if len(word) > 1 and word not in STOPWORDS:
                        lexicon.add(lemma(word))
        self.lexicon = lexicon

    def _idf(self, term: str) -> float:
        n = len(self.chunks)
        df = self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _score(self, chunk: Chunk, q_tokens: list[str]) -> float:
        if not chunk.tokens:
            return 0.0
        tf = Counter(chunk.tokens)
        dl = len(chunk.tokens)
        score = 0.0
        for term in set(q_tokens):
            f = tf.get(term, 0)
            if not f:
                continue
            idf = self._idf(term)
            denom = f + self._k1 * (1 - self._b + self._b * dl / (self._avgdl or 1))
            score += idf * (f * (self._k1 + 1)) / denom
        # числа (цены, проценты, сроки) — сильный сигнал, добавляем отдельно
        for term in set(q_tokens):
            if term.isdigit() and term in chunk.tokens:
                score += 1.5
        return score

    def query_tokens(self, text: str) -> list[str]:
        """Токены запроса + имена из базы, которые ASR пишет строчными."""
        tokens = tokenize(text)
        seen = set(tokens)
        for raw in _WORD.findall(text.lower()):
            if raw in self.lexicon and raw not in seen:
                tokens.append(raw)
                seen.add(raw)
        return tokens

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        q_tokens = self.query_tokens(query)
        if not q_tokens or not self.chunks:
            return []
        names = entity_terms(query)
        scored = []
        for chunk in self.chunks:
            score = self._score(chunk, q_tokens)
            if score and names:
                # точное совпадение имени продукта весит больше частых общих слов
                hits = len(names & set(chunk.tokens))
                if hits:
                    score += 2.0 * min(hits, 2)
            if score:
                scored.append(SearchResult(chunk, score))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]
