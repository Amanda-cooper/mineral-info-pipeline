from pipeline.clean import clean_item, detect_lang, normalize_date, strip_html
from pipeline.models import RawItem


def test_strip_html_removes_script_and_normalizes_whitespace():
    html = "<p>Hello   <b>world</b></p><script>bad()</script>"
    assert strip_html(html) == "Hello world"


def test_normalize_date_iso():
    assert normalize_date("2026-08-21T00:00:00+00:00").startswith("2026-08-21")


def test_normalize_date_rfc2822():
    assert normalize_date("Thu, 21 Aug 2026 10:00:00 +0000").startswith("2026-08-21")


def test_normalize_date_naive_is_utc_not_local():
    # Date-only and naive-ISO inputs must be treated as UTC, never shifted by
    # the host's local timezone (UTC+8 would turn "2026-08-21" into "2026-08-20T16:00").
    assert normalize_date("2026-08-21") == "2026-08-21T00:00:00+00:00"
    assert normalize_date("2026-08-21T12:30:00") == "2026-08-21T12:30:00+00:00"


def test_detect_lang_zh():
    assert detect_lang("中国稀土出口政策") == "zh"
    assert detect_lang("copper prices fell") == "en"


def test_clean_item_builds_id_and_lang():
    raw = RawItem(
        source_type="news", source="mining.com", title="  铜价  上涨  ",
        content="<p>Copper</p>", published_at="2026-08-21", url="https://x.com/1",
    )
    doc = clean_item(raw)
    assert doc.id.startswith("news:")
    assert doc.lang == "zh"
    assert doc.title == "铜价 上涨"


def test_clean_item_redetects_lang_ignores_hardcoded_en():
    # Price adapters hardcode lang="en" even for Chinese SHFE/Mysteel content;
    # clean_item must re-detect from the text rather than trust raw.lang.
    raw = RawItem(
        source_type="price", source="shfe", title="碳酸锂 2026-08-21",
        content="碳酸锂: 112000 CNY/t", published_at="2026-08-21", lang="en",
    )
    assert clean_item(raw).lang == "zh"
