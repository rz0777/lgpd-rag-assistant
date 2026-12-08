"""Busca semântica: pergunta -> vetor -> chunks mais próximos no Chroma."""
import chromadb
from sentence_transformers import SentenceTransformer

from src import config
from src.models import Hit


class Retriever:
    def __init__(self) -> None:
        # O modelo é carregado uma vez só: é a parte lenta.
        self.model = SentenceTransformer(config.EMBED_MODEL)
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.collection = client.get_collection(config.COLLECTION)

    def search(self, question: str, k: int = config.TOP_K) -> list[Hit]:
        emb = self.model.encode([question], normalize_embeddings=True).tolist()
        res = self.collection.query(query_embeddings=emb, n_results=k * 3)

        by_article: dict[str, dict] = {}
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            score = 1 - dist
            entry = by_article.setdefault(
                meta["article"],
                {"parts": [], "page_start": meta["page_start"],
                 "page_end": meta["page_end"], "score": score},
            )
            entry["parts"].append((meta["part"], doc))
            entry["score"] = max(entry["score"], score)

        hits = [
            Hit(
                text="\n".join(doc for _, doc in sorted(e["parts"])),
                article=article,
                page_start=e["page_start"],
                page_end=e["page_end"],
                score=e["score"],
            )
            for article, e in by_article.items()
        ]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]