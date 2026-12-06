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
        res = self.collection.query(query_embeddings=emb, n_results=k)
        hits = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            hits.append(
                Hit(
                    text=doc,
                    article=meta["article"],
                    page_start=meta["page_start"],
                    page_end=meta["page_end"],
                    score=1 - dist,  # o Chroma devolve distância; convertemos
                )
            )
        return hits