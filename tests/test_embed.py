from pipeline.embed import Embedder


def test_embedder_is_lazy():
    e = Embedder(model_name="BAAI/bge-m3")
    assert e._model is None  # no download at construction time


def test_embed_empty_returns_empty():
    assert Embedder().embed([]) == []
