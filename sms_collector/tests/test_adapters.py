import pytest

from collector.adapters.reference.uci_csv import SmsSpamCollectionCsv
from collector.adapters.sources.mendeley_csv import MendeleySource
from collector.adapters.sources.nus_xml import NusSource
from collector.adapters.sources.smishtank import SmishTankSource, clean_ocr
from collector.rawstore import RawStore


def test_rawstore_is_immutable_and_verifies_checksum(tmp_path):
    from datetime import datetime, timezone

    store = RawStore(tmp_path)
    now = datetime(2026, 10, 1, tzinfo=timezone.utc)
    path = store.put("src", "f.bin", b"abc", now=now)
    with pytest.raises(FileExistsError):
        store.put("src", "f.bin", b"abc", now=now)
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        store.snapshots("src", "f.bin")


def test_rawstore_latest_missing_hints_fetch(tmp_path):
    with pytest.raises(FileNotFoundError, match="collector fetch"):
        RawStore(tmp_path).latest("nope", "x")


def test_clean_ocr_strips_phone_ui():
    assert clean_ocr("Today 7:51PM\nInstagram\nVerify now") == "Instagram Verify now"


def test_smishtank(tmp_path, smishtank_json):
    store = RawStore(tmp_path)
    src = SmishTankSource(store, lambda url, params: smishtank_json, "http://api", "lic", "cit")
    src.fetch_raw()
    out = list(src.read())
    assert [m.provenance.source_id for m in out] == ["a1", "a2"]  # пустое сообщение пропущено
    assert out[1].provenance.extra["smsType"] == "image"
    assert "Today" not in out[1].text
    assert out[0].provenance.published_at.startswith("2025-")
    assert out[0].prior_label == "spam"


def test_smishtank_snapshots_union_without_duplicates(tmp_path, smishtank_json):
    import json
    from datetime import datetime, timezone

    store = RawStore(tmp_path)
    store.put("smishtank", "getsmish.json", smishtank_json, now=datetime(2026, 10, 1, tzinfo=timezone.utc))
    newer = json.loads(smishtank_json)
    newer["smishes"].append({"messageID": "b9", "messageContent": "A new smishing message text here",
                             "smsType": "text", "timeReceived": 5})
    store.put("smishtank", "getsmish.json", json.dumps(newer).encode(),
              now=datetime(2026, 10, 8, tzinfo=timezone.utc))
    src = SmishTankSource(store, lambda *a: b"", "http://api", "lic", "cit")
    assert [m.provenance.source_id for m in src.read()] == ["a1", "a2", "b9"]


def test_smishtank_rejects_unexpected_payload(tmp_path):
    src = SmishTankSource(RawStore(tmp_path), lambda *a: b'{"smishes": null}', "http://api", "l", "c")
    with pytest.raises(ValueError):
        src.fetch_raw()


def test_nus_filters_by_year(tmp_path, nus_zip):
    src = NusSource(RawStore(tmp_path), lambda *a: nus_zip, "http://nus", "pd", "cit", years=(2012, 2015))
    src.fetch_raw()
    out = list(src.read())
    assert [m.provenance.source_id for m in out] == ["2"]
    assert out[0].prior_label == "ham" and out[0].provenance.published_at == "2013/05/09"


def test_nus_checksum_mismatch(tmp_path, nus_zip):
    src = NusSource(RawStore(tmp_path), lambda *a: nus_zip, "http://nus", "pd", "cit", expected_sha256="0" * 64)
    with pytest.raises(ValueError):
        src.fetch_raw()


def test_mendeley_maps_labels_and_drops_ham(tmp_path, mendeley_zip):
    src = MendeleySource(RawStore(tmp_path), lambda *a: mendeley_zip, "http://m", "CC BY 4.0", "cit",
                         label_map={"spam": "spam", "smishing": "spam"})
    src.fetch_raw()
    out = list(src.read())
    assert len(out) == 2 and {m.prior_label for m in out} == {"spam"}
    assert {m.provenance.extra["original_label"] for m in out} == {"spam", "smishing"}


def test_reference_corpus_reads_multiline_csv(tmp_path):
    data = b'label,message\nham,"line one\nline two"\nspam,second\n'
    ref = SmsSpamCollectionCsv(RawStore(tmp_path), lambda *a: data, "http://u")
    ref.fetch_raw()
    assert list(ref.texts()) == ["line one\nline two", "second"]


def test_smishtank_strips_zero_width_chars(tmp_path):
    import json

    payload = {"smishes": [{"messageID": "z1", "messageContent": "\u200b\u200cDoria here from ZipRecruiter, remote job",
                            "smsType": "text", "timeReceived": 1}]}
    src = SmishTankSource(RawStore(tmp_path), lambda *a: json.dumps(payload).encode(), "http://api", "l", "c")
    src.fetch_raw()
    assert next(src.read()).text == "Doria here from ZipRecruiter, remote job"
