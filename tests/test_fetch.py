import requests
import pytest

from pipeline.fetch import Fetcher
from pipeline.models import SourceError


class _Resp:
    def __init__(self, text="<html>ok</html>"):
        self.text = text
    def raise_for_status(self):
        return None


class _OKSession:
    def get(self, url, **kwargs):
        return _Resp()


class _FailSession:
    def __init__(self):
        self.calls = 0
    def get(self, url, **kwargs):
        self.calls += 1
        raise requests.ConnectionError("boom")


def test_get_returns_text():
    assert Fetcher(session=_OKSession(), retries=0).get("http://x") == "<html>ok</html>"


def test_get_retries_then_raises_source_error():
    s = _FailSession()
    with pytest.raises(SourceError):
        Fetcher(session=s, retries=2, backoff=0).get("http://x")
    assert s.calls == 3


def test_get_json_parses():
    class _JSONSession:
        def get(self, url, **kwargs):
            return _Resp('{"a": 1}')
    assert Fetcher(session=_JSONSession(), retries=0).get_json("http://x") == {"a": 1}
