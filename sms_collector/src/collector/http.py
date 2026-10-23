from __future__ import annotations

from typing import Mapping

import requests

USER_AGENT = "course-work-collector/0.1 (university course project)"


class HttpFetcher:
    def __init__(self, timeout: float = 120.0):
        self.timeout = timeout

    def __call__(self, url: str, params: Mapping[str, str] | None = None) -> bytes:
        r = requests.get(
            url, params=params, timeout=self.timeout, headers={"User-Agent": USER_AGENT}
        )
        r.raise_for_status()
        return r.content
