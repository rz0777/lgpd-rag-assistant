"""Estratégia de busca: combina resultados da pergunta original e da reescrita."""
from src import config
from src.models import Hit


def merge_hits(result_lists: list[list[Hit]], k: int) -> list[Hit]:
    """Une várias listas: um hit por artigo, mantendo a maior similaridade."""
    best: dict[str, Hit] = {}
    for hits in result_lists:
        for h in hits:
            if h.article not in best or h.score > best[h.article].score:
                best[h.article] = h
    return sorted(best.values(), key=lambda h: h.score, reverse=True)[:k]


def search_with_rewrite(question, retriever, rewriter=None, merge=True):
    """Devolve (hits, consulta_usada). Sem rewriter, é uma busca normal."""
    if rewriter is None:
        return retriever.search(question), question
    query = rewriter.rewrite(question)
    if query == question:
        return retriever.search(question), question
    rewritten = retriever.search(query)
    if not merge:  # só para o eval comparar as estratégias
        return rewritten, query
    return merge_hits([retriever.search(question), rewritten], config.TOP_K), query