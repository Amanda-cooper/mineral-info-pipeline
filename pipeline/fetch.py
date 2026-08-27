"""HTTP transport with retry/backoff and per-fetch throttling. Session injectable for tests."""
from __future__ import annotations

import json
import time

import requests

from pipeline.models import SourceError

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


class Fetcher:
    def __init__(
        self,
        timeout: float = 15.0,
        retries: int = 2,
        backoff: float = 1.0,
        min_interval: float = 0.0,
        headers: dict | None = None,
        session: requests.Session | None = None,
    ):
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.min_interval = min_interval
        self.headers = {"User-Agent": DEFAULT_UA, **(headers or {})}
        self.session = session or requests.Session()
        self._last = 0.0

    def _throttle(self) -> None:
        if self.min_interval > 0:
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        self._last = time.monotonic()

    def get(self, url: str, **kwargs) -> str:
        headers = {**self.headers, **kwargs.pop("headers", {})}
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, timeout=self.timeout, headers=headers, **kwargs)
                resp.raise_for_status()
                return resp.text
            except requests.RequestException as exc:  # noqa: PERF203
                last_err = exc
                if attempt < self.retries:
                    time.sleep(self.backoff * (attempt + 1))
        raise SourceError(f"GET {url} failed after {self.retries + 1} tries: {last_err}")

    def get_json(self, url: str, **kwargs) -> dict:
        return json.loads(self.get(url, **kwargs))
