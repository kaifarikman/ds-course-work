from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Iterator

from ...domain import Provenance, RawMessage
from ...normalize import collapse_ws, strip_invisible
from ...ports import Fetcher
from ...rawstore import RawStore

_RAW_NAME = "getsmish.json"
# Остатки интерфейса телефона, которые попадают в текст при распознавании скриншота.
_UI_NOISE = re.compile(
    r"^(?:today|yesterday|text message|imessage|delivered|read|sms/mms)\b.*$"
    r"|^\d{1,2}:\d{2}(?:\s?[ap]m)?$"
    r"|^\d{1,3}%$",
    re.IGNORECASE,
)


def clean_ocr(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines()]
    return collapse_ws(" ".join(ln for ln in lines if ln and not _UI_NOISE.match(ln)))


class SmishTankSource:
    """SmishTank: скользящая лента из 100 последних смишингов, поэтому снимки копятся и объединяются."""

    name = "smishtank"

    def __init__(self, store: RawStore, fetch: Fetcher, endpoint: str, license: str,
                 citation: str, label: str = "spam", site_url: str = ""):
        self._store, self._fetch = store, fetch
        self._endpoint, self._license, self._citation = endpoint, license, citation
        self._label, self._site_url = label, site_url or endpoint

    def fetch_raw(self) -> None:
        data = self._fetch(self._endpoint, {"type": "smish"})
        payload = json.loads(data)
        if not isinstance(payload.get("smishes"), list):
            raise ValueError("SmishTank: в ответе нет списка `smishes`")
        self._store.put(self.name, _RAW_NAME, data)

    def read(self) -> Iterator[RawMessage]:
        seen: set[str] = set()
        for snap in self._store.snapshots(self.name, _RAW_NAME):
            items = json.loads(snap.path.read_bytes())["smishes"]
            for item in items:
                mid = str(item.get("messageID", ""))
                text = item.get("messageContent")
                if not text or mid in seen:
                    continue
                seen.add(mid)
                text = strip_invisible(text)
                sms_type = item.get("smsType", "")
                if sms_type == "image":
                    text = clean_ocr(text)
                yield RawMessage(
                    text=text,
                    prior_label=self._label,  # type: ignore[arg-type]
                    provenance=Provenance(
                        source=self.name,
                        url=self._site_url,
                        accessed_at=snap.accessed_at,
                        license=self._license,
                        citation=self._citation,
                        source_id=mid,
                        published_at=_ms_to_iso(item.get("timeReceived")),
                        extra={"smsType": sms_type, "brand": item.get("brand")},
                    ),
                )


def _ms_to_iso(ms) -> str:
    try:
        return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError, OverflowError, OSError):
        return ""
