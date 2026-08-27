from pipeline.clean import clean_item, detect_lang, normalize_date, strip_html
from pipeline.models import RawItem


def test_strip_html_removes_script_and_normalizes_whitespace():
    html = "<p>Hello   <b>world</b></p><script>bad()</script>"
    assert strip_html(html) == "Hello world"


def test_normalize_date_iso():
    assert normalize_date("2026-08-21T00:00:00+00:00").startswith("2026-08-21")


def test_normalize_date_rfc2822():
    assert normalize_date("Thu, 21 Aug 2026 10:00:00 +0000").startswith("2026-08-21")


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
    assert doc.lang in ("zh", "en")
    assert doc.title == "铜价 上涨"
