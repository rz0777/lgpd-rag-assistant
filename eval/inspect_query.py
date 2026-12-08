"""Depuração. Uso:
  python -m eval.inspect_query "pergunta"
  python -m eval.inspect_query --article 6
"""
import sys

import chromadb
from sentence_transformers import SentenceTransformer

from src import config


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    col = chromadb.PersistentClient(path=str(config.CHROMA_DIR)).get_collection(config.COLLECTION)

    if sys.argv[1] == "--article":
        got = col.get(where={"article": sys.argv[2]})
        for doc, meta in zip(got["documents"], got["metadatas"]):
            print(f"--- parte {meta['part']} ({len(doc)} caracteres) ---\n{doc}\n")
        return

    model = SentenceTransformer(config.EMBED_MODEL)
    emb = model.encode([" ".join(sys.argv[1:])], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=emb, n_results=10)
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        print(f"{1 - dist:.2f} | Art. {meta['article']} parte {meta['part']} | {doc[:90]!r}")


if __name__ == "__main__":
    main()