"""Abstract source adapter contract."""
from __future__ import annotations

from abc import ABC, abstractmethod

from pipeline.fetch import Fetcher
from pipeline.models import RawItem


class BaseSource(ABC):
    source_type: str = ""
    source: str = ""

    def __init__(self, fetcher: Fetcher | None = None):
        self.fetcher = fetcher or Fetcher()

    @abstractmethod
    def fetch(self) -> list[RawItem]:
        """Fetch and parse items. Network/parse failures raise SourceError (caught by run.py)."""
