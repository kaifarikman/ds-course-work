from collector.filters import FilterConfig, check
from collector.normalize import dedup_key, mask_pii

from conftest import make_msg


def test_dedup_key_ignores_case_digits_punctuation():
    assert dedup_key("Call 0800 NOW!!!") == dedup_key("call 1234 now")
    assert dedup_key("Go until jurong point, crazy..") == dedup_key("go until jurong point crazy")


def test_dedup_key_treats_urls_as_one_token():
    assert dedup_key("verify at http://a.com/x1 now") == dedup_key("verify at www.b.net/y2 now")


def test_mask_pii():
    out = mask_pii("call +44 7700 900123 or mail me@x.org, see http://evil.top/a or bit.ly/zz")
    assert "<PHONE>" in out and "<EMAIL>" in out and out.count("<URL>") == 2
    assert "7700" not in out and "evil" not in out


def test_mask_pii_keeps_plain_numbers_short():
    assert mask_pii("meet at 5 pm, room 12") == "meet at 5 pm, room 12"


def test_filters_reasons():
    cfg = FilterConfig()
    assert check(make_msg(""), cfg) == "empty"
    assert check(make_msg("ok"), cfg) == "too_short"
    assert check(make_msg("x" * 600), cfg) == "too_long"
    assert check(make_msg("Привет, как дела у тебя сегодня?"), cfg) == "non_english"
    assert check(make_msg("Der mangler betaling for din parkeringsafgift"), cfg) == "non_english"
    assert check(make_msg("UCI SMS Spam Collection"), cfg) == "non_english"
    assert check(make_msg("legedly \u0f45 you must respond now to this notice"), cfg) == "non_english"
    assert check(make_msg("Win a prize \ufffd500 now, reply yes"), cfg) == "encoding_noise"
    assert check(make_msg("12345 67890 11121 31415"), cfg) == "low_alpha"
    assert check(make_msg("http://example.com/some/long/path"), cfg) == "url_only"
    assert check(make_msg("Your parcel is waiting, confirm delivery today"), cfg) is None


def test_filters_ocr_noise_only_for_images():
    noisy = "|| a1 b2 |c3 d4 ## yes you win big ||"
    assert check(make_msg(noisy, smsType="image"), FilterConfig()) == "ocr_noise"
    assert check(make_msg(noisy, smsType="text"), FilterConfig()) != "ocr_noise"
