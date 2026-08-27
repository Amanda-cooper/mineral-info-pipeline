"""Price adapters. Best-effort against public pages/endpoints; login-walled in production."""
from __future__ import annotations

from bs4 import BeautifulSoup

from pipeline import config
from pipeline.models import RawItem
from pipeline.sources.base import BaseSource


def _price_item(source: str, commodity: str, value: float, unit: str, date: str,
                change: float | None = None, url: str = "") -> RawItem:
    title = f"{commodity} {date}"
    content = f"{commodity}: {value} {unit} on {date}" + (f" (change {change})" if change is not None else "")
    return RawItem(
        source_type="price", source=source, title=title, content=content,
        published_at=date, url=url, lang="en",
        meta={"commodity": commodity.lower(), "unit": unit, "value": value, "change": change},
    )


class LmeSource(BaseSource):
    source_type = "price"
    source = "lme"

    def __init__(self, fetcher=None, url=config.LME_URL):
        super().__init__(fetcher)
        self.url = url

    def fetch(self) -> list[RawItem]:
        payload = self.fetcher.get_json(self.url)
        data = payload.get("data")
        if not isinstance(data, list):
            raise ValueError("unexpected LME payload shape")
        items = []
        for row in data:
            try:
                items.append(_price_item(
                    self.source, row["metal"], float(row["price"]), row.get("unit", "USD/t"),
                    row["date"], change=row.get("change"), url=self.url,
                ))
            except (KeyError, ValueError):
                continue
        return items


class ShfeSource(BaseSource):
    source_type = "price"
    source = "shfe"

    def __init__(self, fetcher=None, url=config.SHFE_URL):
        super().__init__(fetcher)
        self.url = url

    def fetch(self) -> list[RawItem]:
        html = self.fetcher.get(self.url)
        soup = BeautifulSoup(html, "lxml")
        table = soup.find("table")
        if table is None:
            raise ValueError("SHFE table not found")
        items = []
        for tr in table.find_all("tr")[1:]:
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cells) < 3:
                continue
            commodity, value, date = cells[0], cells[1], cells[2]
            try:
                items.append(_price_item(self.source, commodity, float(value.replace(",", "")),
                                         "CNY/t", date, url=self.url))
            except ValueError:
                continue
        return items


class MysteelSource(BaseSource):
    source_type = "price"
    source = "mysteel"

    def __init__(self, fetcher=None, url=config.MYSTEEL_URL):
        super().__init__(fetcher)
        self.url = url

    def fetch(self) -> list[RawItem]:
        # Iron ore index; login-walled in production. Raises if no real value/date parseable.
        html = self.fetcher.get(self.url)
        soup = BeautifulSoup(html, "lxml")
        table = soup.find("table")
        if table is None:
            raise ValueError("Mysteel index table not found (login wall?)")
        items = []
        for tr in table.find_all("tr")[1:]:
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cells) < 3:
                continue
            name, value, date = cells[0], cells[1], cells[2]
            try:
                items.append(_price_item(self.source, name, float(value.replace(",", "")),
                                         "CNY/t", date, url=self.url))
            except ValueError:
                continue
        if not items:
            raise ValueError("Mysteel index values not parseable (login wall?)")
        return items
