from src.models import Hit
from src.retrieval import merge_hits


def hit(article, score):
    return Hit("texto", article, 1, 1, score)


def test_merge_keeps_best_score_per_article():
    merged = merge_hits([[hit("7", 0.5)], [hit("7", 0.7), hit("8", 0.6)]], k=4)
    assert [(h.article, h.score) for h in merged] == [("7", 0.7), ("8", 0.6)]


def test_merge_respects_k_and_orders_by_score():
    merged = merge_hits([[hit("1", 0.3), hit("2", 0.9)], [hit("3", 0.5)]], k=2)
    assert [h.article for h in merged] == ["2", "3"]


def test_original_query_still_contributes_when_rewrite_loses_meaning():
    # regressão real: a reescrita perdeu "fins pessoais"; a original salva o Art. 4
    merged = merge_hits([[hit("4", 0.72)], [hit("55-J", 0.61)]], k=4)
    assert merged[0].article == "4"