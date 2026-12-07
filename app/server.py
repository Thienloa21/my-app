"""HTTP/WebSocket-сервер и сборка приложения."""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import audio
from .asr import build_transcriber
from .config import ROOT, Config
from .hints import HintEngine, build_generator
from .kb import KnowledgeBase
from .pipeline import Session

log = logging.getLogger("coach")

DEMO_DIR = ROOT / "demo"


class Broker:
    """Раздаёт события сессии всем подключённым клиентам."""

    def __init__(self) -> None:
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def publish(self, event: dict) -> None:
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            q.put(event)


class AppState:
    def __init__(self) -> None:
        self.cfg = Config.from_env()
        self.kb = KnowledgeBase(self.cfg.kb_dir)
        self.transcriber = build_transcriber(self.cfg)
        self.hints = HintEngine(
            self.kb,
            build_generator(self.cfg),
            min_score=self.cfg.min_score,
            cooldown_s=self.cfg.cooldown_s,
            top_k=self.cfg.top_k,
        )
        self.broker = Broker()
        self.session = Session(self.cfg, self.transcriber, self.hints, self.broker.publish)
        self._lock = threading.Lock()
        self._warmup()

    def _warmup(self) -> None:
        def load() -> None:
            try:
                self.transcriber.warmup()  # type: ignore[attr-defined]
                log.info("ASR готова: %s", getattr(self.transcriber, "name", "?"))
            except Exception as exc:
                log.error("ASR не загрузилась: %s", exc)

        threading.Thread(target=load, daemon=True).start()

    def start(self, source: str, device: str | None) -> dict:
        preferred = DEMO_DIR / "sales_call.wav"
        demo = preferred if preferred.exists() else next(iter(sorted(DEMO_DIR.glob("*.wav"))), None)
        if source == "demo" and demo is None:
            raise HTTPException(400, "нет демо-файла в demo/")
        with self._lock:
            if self.session.running:
                raise HTTPException(409, "сессия уже запущена")
            try:
                srcs = audio.make_sources(source, device, demo)  # type: ignore[arg-type]
            except RuntimeError as exc:
                raise HTTPException(400, str(exc)) from exc
            self.session.start(srcs)
        return {
            "ok": True,
            "source": " + ".join(audio.source_label(s) for s in srcs),
            "sources": [
                {"label": s.label, "speaker": s.speaker, "speaker_label": s.speaker_label}
                for s in srcs
            ],
        }

    def stop(self) -> dict:
        with self._lock:
            self.session.stop()
        return {"ok": True}


state = AppState()
app = FastAPI(title="Meeting Coach", version="0.1.0")
app.state.coach = state


class StartRequest(BaseModel):
    source: str = "both"
    device: str | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "index.html")


@app.get("/api/status")
def status() -> JSONResponse:
    snap = state.session.snapshot()
    snap.update({
        "asr": getattr(state.transcriber, "name", "?"),
        "hint_engine": getattr(state.hints.generator, "name", "?"),
        "kb_chunks": len(state.kb.chunks),
        "kb_docs": len({c.source for c in state.kb.chunks}),
        "pulse": audio.pulse_available(),
    })
    return JSONResponse(snap)


@app.get("/api/sources")
def sources() -> dict:
    mon = audio.default_monitor()
    return {"pulse": audio.pulse_available(), "monitor": mon, "sources": audio.list_sources()}


@app.post("/api/start")
def start(req: StartRequest) -> dict:
    return state.start(req.source, req.device)


@app.post("/api/stop")
def stop() -> dict:
    return state.stop()


@app.get("/api/search")
def search(q: str, k: int = 5) -> dict:
    results = state.kb.search(q, k=k)
    return {
        "query": q,
        "results": [
            {
                "title": r.chunk.doc_title,
                "heading": r.chunk.heading,
                "source": r.chunk.source,
                "text": r.chunk.text,
                "score": round(r.score, 2),
            }
            for r in results
        ],
    }


@app.get("/api/kb")
def kb() -> dict:
    docs: dict[str, dict] = {}
    for chunk in state.kb.chunks:
        entry = docs.setdefault(chunk.source, {"source": chunk.source, "title": chunk.doc_title, "chunks": 0})
        entry["chunks"] += 1
    return {"directory": str(state.cfg.kb_dir), "documents": sorted(docs.values(), key=lambda d: d["source"])}


@app.websocket("/ws")
async def ws(websocket: WebSocket) -> None:
    await websocket.accept()
    q = state.broker.subscribe()
    try:
        await websocket.send_text(json.dumps({"type": "snapshot", **state.session.snapshot()}))
        while True:
            try:
                event = await asyncio.to_thread(q.get, True, 1.0)
            except queue.Empty:
                continue
            await websocket.send_text(json.dumps(event, ensure_ascii=False))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        state.broker.unsubscribe(q)


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}
