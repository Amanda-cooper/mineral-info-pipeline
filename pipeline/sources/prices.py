from pipeline.sources.base import BaseSource


class LmeSource(BaseSource):
    source_type = "price"
    source = "lme"
    # fetch() implemented in Task 6


class ShfeSource(BaseSource):
    source_type = "price"
    source = "shfe"
    # fetch() implemented in Task 6


class MysteelSource(BaseSource):
    source_type = "price"
    source = "mysteel"
    # fetch() implemented in Task 6
