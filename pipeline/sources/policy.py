from pipeline.sources.base import BaseSource


class DisrSource(BaseSource):
    source_type = "policy"
    source = "disr"
    # fetch() implemented in Task 5


class ChinaRareEarthSource(BaseSource):
    source_type = "policy"
    source = "china_rare_earth"
    # fetch() implemented in Task 5
