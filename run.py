#!/usr/bin/env python3
"""Запуск Meeting Coach.

  python run.py                     # веб-интерфейс на http://127.0.0.1:8765
  python run.py --source demo       # сразу проиграть демо-запись
  python run.py --cli --source monitor   # без браузера, события в терминал
"""
from __future__ import annotations

import argparse
import logging
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser(description="Meeting Coach — подсказки по базе знаний во время встречи")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--source", choices=["both", "monitor", "mic", "demo"], default=None,
                        help="both — встреча и микрофон (по умолчанию), monitor — звук встречи, "
                             "mic — микрофон рядом, demo — демо-запись")
    parser.add_argument("--device", default=None, help="имя источника PulseAudio")
    parser.add_argument("--cli", action="store_true", help="вывод в терминал без веб-интерфейса")
    parser.add_argument("--open", action="store_true", help="открыть интерфейс в браузере")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.cli:
        return run_cli(args)

    import uvicorn

    from app.server import app, state

    if args.verbose:
        logging.getLogger("app").setLevel(logging.DEBUG)
    print(f"Meeting Coach: http://{args.host}:{args.port}  (Ctrl+C — выход)")
    if args.open and not args.cli:
        import threading
        import webbrowser

        url = f"http://{args.host}:{args.port}"
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    if args.source:
        try:
            state.start(args.source, args.device)
        except Exception as exc:  # noqa: BLE001
            print(f"не удалось запустить сессию: {exc}", file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def run_cli(args) -> int:
    from app.server import state

    def on_event(event: dict) -> None:
        kind = event.get("type")
        if kind == "utterance":
            print(f"  · {event.get('speaker_label', 'Клиент')}: {event['text']}")
        elif kind == "partial":
            pass
        elif kind == "hint":
            print()
            print(f"  ▸ ПОДСКАЗКА [{event['source_title']}] ({event['score']})")
            print(f"    {event['text']}")
            print()
        elif kind == "error":
            print(f"  ! {event['message']}", file=sys.stderr)
        elif kind == "status":
            print(f"[{event['state']}]")

    state.session.on_event = on_event

    try:
        state.start(args.source or "both", args.device)
    except Exception as exc:  # noqa: BLE001
        print(f"не удалось запустить: {exc}", file=sys.stderr)
        return 1
    try:
        while state.session.running:
            time.sleep(0.2)
    except KeyboardInterrupt:
        state.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
