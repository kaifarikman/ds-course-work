from collector import pipeline

from conftest import make_msg

REFERENCE = ["Go until jurong point, crazy.. Available only in bugis n great world la e buffet", "Free entry in 2 a wkly comp to win FA Cup final tkts"]


def cfg(**kw):
    base = dict(seed=1, quotas={"spam": 2, "ham": 1}, priority=("smishtank", "mendeley", "nus"))
    base.update(kw)
    return pipeline.PipelineConfig(**base)


def msgs():
    return {
        "smishtank": [
            make_msg("Your parcel is held, confirm address at usps-track.top/1", source_id="s1"),
            make_msg("YOUR PARCEL IS HELD, CONFIRM ADDRESS AT usps-track.top/2", source_id="s2"),  # точный дубль
            make_msg("Your bank account has been suspended verify at bank-secure.xyz", source_id="s3"),
        ],
        "mendeley": [
            make_msg("Win a free cruise to the Bahamas, reply YES now", source="mendeley", source_id="m1"),
        ],
        "nus": [
            make_msg("Go until jurong point crazy Available only in bugis n great world la e buffet", "ham", "nus", "n1"),  # дубль базы
            make_msg("See you at the library at six tomorrow", "ham", "nus", "n2"),
            make_msg("see you at the library at 6 tomorrow!", "ham", "nus", "n3"),  # почти-дубль n2
        ],
    }


def test_dedup_against_reference_and_internal():
    res = pipeline.run(msgs(), REFERENCE, cfg())
    f = res.funnel["sources"]
    assert f["smishtank"]["dup:internal_exact"] == 1
    assert f["nus"]["dup:reference_exact"] == 1
    assert f["nus"]["dup:internal_near"] == 1  # n3 отличается от n2 только цифрой и знаком
    assert len(res.candidates) == 4


def test_near_duplicate_detected():
    data = {"nus": [make_msg("See you at the library at six tomorrow", "ham", "nus", "n1"),
                    make_msg("See you at the library at six tomorrow ok", "ham", "nus", "n2")]}
    res = pipeline.run(data, [], cfg(priority=("nus",), quotas={"ham": 1}))
    assert res.funnel["sources"]["nus"]["dup:internal_near"] == 1


def test_priority_fills_quota_from_next_source():
    res = pipeline.run(msgs(), REFERENCE, cfg(quotas={"spam": 3, "ham": 1}))
    sources = {c.message.provenance.source for c in res.pool if c.message.prior_label == "spam"}
    assert sources == {"smishtank", "mendeley"}
    assert res.funnel["shortfall"] == {}


def test_shortfall_reported():
    res = pipeline.run(msgs(), REFERENCE, cfg(quotas={"spam": 10, "ham": 1}))
    assert res.funnel["shortfall"] == {"spam": 7}


def test_pool_ids_unique_and_deterministic():
    a = pipeline.run(msgs(), REFERENCE, cfg())
    b = pipeline.run(msgs(), REFERENCE, cfg())
    assert [c.pool_id for c in a.pool] == [f"m{i:04d}" for i in range(1, len(a.pool) + 1)]
    assert [c.message.provenance.source_id for c in a.pool] == [c.message.provenance.source_id for c in b.pool]


def test_masking_applied_after_dedup_and_original_kept():
    res = pipeline.run(msgs(), REFERENCE, cfg())
    cand = next(c for c in res.candidates if c.message.provenance.source_id == "s1")
    assert "<URL>" in cand.masked_text and "usps-track" not in cand.masked_text
    assert "usps-track" in cand.message.text
