from eval.run_eval import recall_at_k


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c", "d", "e"], ["c", "z"], k=5) == 0.5
    assert recall_at_k(["a", "b"], ["x"], k=5) == 0.0
    assert recall_at_k(["a"], [], k=5) == 0.0
