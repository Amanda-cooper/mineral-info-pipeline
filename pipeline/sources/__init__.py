"""Source adapter registry. run.py iterates ALL_SOURCES."""
from pipeline.sources.base import BaseSource
from pipeline.sources.mining_news import MiningNewsSource
from pipeline.sources.policy import ChinaRareEarthSource, DisrSource
from pipeline.sources.prices import LmeSource, MysteelSource, ShfeSource

ALL_SOURCES: list[type[BaseSource]] = [
    MiningNewsSource,
    DisrSource,
    ChinaRareEarthSource,
    LmeSource,
    ShfeSource,
    MysteelSource,
]

SOURCE_REGISTRY: dict[str, type[BaseSource]] = {cls.source: cls for cls in ALL_SOURCES}

__all__ = ["BaseSource", "ALL_SOURCES", "SOURCE_REGISTRY"]
