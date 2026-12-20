#!/usr/bin/env python3
"""Smoke-проверка запущенного сервиса: /health, /docs, корректный и ошибочный /predict.

Только стандартная библиотека — запускается и на хосте, и в CI без установки зависимостей.
    python scripts/smoke_test.py --url http://localhost:8000
Код возврата 0 — всё в порядке, 1 — проверка не пройдена.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def call(method: str, url: str, payload: dict | None = None) -> tuple[int, str]:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def wait_for_health(base: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last = "нет ответа"
    while time.monotonic() < deadline:
        try:
            status, body = call("GET", f"{base}/health")
            if status == 200:
                return
            last = f"HTTP {status}: {body}"
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            last = str(exc)
        time.sleep(1)
    raise SystemExit(f"FAIL: сервис не стал готовым за {timeout:.0f} с ({last})")


def check(condition: bool, message: str) -> None:
    print(("OK   " if condition else "FAIL ") + message)
    if not condition:
        raise SystemExit(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    base = args.url.rstrip("/")

    wait_for_health(base, args.timeout)
    status, body = call("GET", f"{base}/health")
    health = json.loads(body)
    check(
        status == 200 and health["status"] == "ok" and health["model_loaded"],
        f"GET /health -> {body}",
    )

    status, _ = call("GET", f"{base}/docs")
    check(status == 200, "GET /docs -> 200")

    status, body = call("POST", f"{base}/predict", {"text": "Отличное платье, всё понравилось!"})
    result = json.loads(body)
    check(
        status == 200 and {"label", "probabilities", "model_version"} <= set(result),
        f"POST /predict -> {body}",
    )
    check(
        result["model_version"] == health["model_version"],
        "версия модели в /predict и /health совпадает",
    )

    status, body = call("POST", f"{base}/predict", {"text": "   "})
    check(
        status == 422 and json.loads(body)["error"] == "validation_error",
        f"POST /predict (пустой текст) -> {status} {body}",
    )
    print("Smoke-проверка пройдена")
    return 0


if __name__ == "__main__":
    sys.exit(main())
