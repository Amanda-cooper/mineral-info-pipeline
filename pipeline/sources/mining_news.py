from pipeline.sources.base import BaseSource


class MiningNewsSource(BaseSource):
    source_type = "news"
    source = "mining.com"
    # fetch() implemented in Task 4
