from __future__ import annotations

import io
import json
import zipfile

import pytest

from collector.domain import Provenance, RawMessage


def make_msg(text, label="spam", source="smishtank", source_id="1", **extra):
    return RawMessage(
        text, label,
        Provenance(source, "http://x", "2026-10-23T00:00:00Z", "lic", "cit", source_id, extra=extra),
    )


@pytest.fixture
def smishtank_json() -> bytes:
    items = [
        {"messageID": "a1", "messageContent": "USPS: your package is held, confirm address at usps-track.top/x1",
         "smsType": "text", "timeReceived": 1_760_000_000_000, "brand": "USPS"},
        {"messageID": "a2", "messageContent": "Today 7:51PM\nInstagram\nYour account will be closed, verify now at insta-verify.xyz",
         "smsType": "image", "timeReceived": 1_760_000_100_000, "brand": "Instagram"},
        {"messageID": "a3", "messageContent": "", "smsType": "text", "timeReceived": 1, "brand": None},
    ]
    return json.dumps({"smishes": items}).encode()


@pytest.fixture
def nus_zip() -> bytes:
    xml = (
        "<?xml version='1.0'?><smsCorpus>"
        "<message id='1'><text>Go until jurong point crazy</text><collectionMethod time='2011/03/01'/></message>"
        "<message id='2'><text>See you at the library at six tomorrow</text><collectionMethod time='2013/05/09'/></message>"
        "<message id='3'><text>Old message from the early days</text><collectionMethod time='2003/01/01'/></message>"
        "</smsCorpus>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("corpus.xml", xml)
    return buf.getvalue()


@pytest.fixture
def mendeley_zip() -> bytes:
    csv_text = (
        "LABEL,TEXT,URL,EMAIL,PHONE\n"
        'smishing,"Your bank card is blocked, call now",yes,no,no\n'
        'spam,"Win a free cruise, reply YES",no,no,no\n'
        'ham,"Lunch at noon?",no,no,no\n'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Dataset_5971.csv", csv_text)
    return buf.getvalue()


@pytest.fixture
def uci_csv() -> bytes:
    return (
        "label,message\n"
        'ham,"Go until jurong point, crazy.."\n'
        'spam,"Free entry in 2 a wkly comp to win FA Cup final tkts"\n'
    ).encode()
