"""Ingestão: PDF da LGPD -> chunks por artigo -> embeddings -> ChromaDB."""
import re
from pathlib import Path

from pypdf import PdfReader

from src import config

# "Art. 7º", "Art. 10.", "Art. 55-A" no começo da linha (A maiúsculo evita
# pegar referências no meio do texto como "conforme o art. 7º")
ARTICLE_RE = re.compile(r"^\s*Art\.\s*(\d+)(?:-([A-Z]))?")


def load_pdf(path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(path)
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def split_articles(pages: list[tuple[int, str]]) -> list[dict]:
    """Percorre as linhas e abre um novo artigo a cada 'Art. N'."""
    articles, current = [], None
    for page, text in pages:
        for line in text.splitlines():
            match = ARTICLE_RE.match(line)
            if match:
                if current:
                    articles.append(current)
                label = match.group(1) + (f"-{match.group(2)}" if match.group(2) else "")
                current = {
                    "label": label,
                    "page_start": page,
                    "page_end": page,
                    "lines": [line.strip()],
                }
            elif current and line.strip():
                current["lines"].append(line.strip())
                current["page_end"] = page
    if current:
        articles.append(current)
    return articles


def split_long(lines: list[str], max_chars: int) -> list[str]:
    """Divide artigos longos em pedaços, sempre em quebra de linha."""
    pieces, buf, size = [], [], 0
    for line in lines:
        if buf and size + len(line) > max_chars:
            pieces.append("\n".join(buf))
            buf, size = [], 0
        buf.append(line)
        size += len(line) + 1
    if buf:
        pieces.append("\n".join(buf))
    return pieces


def build_chunks(pages: list[tuple[int, str]], source: str) -> list[dict]:
    chunks = []
    for art in split_articles(pages):
        for i, piece in enumerate(split_long(art["lines"], config.MAX_CHUNK_CHARS)):
            text = piece if i == 0 else f"Art. {art['label']} (continuação)\n{piece}"
            chunks.append(
                {
                    "id": f"chunk-{len(chunks):04d}",
                    "text": text,
                    "metadata": {
                        "article": art["label"],
                        "part": i,
                        "page_start": art["page_start"],
                        "page_end": art["page_end"],
                        "source": source,
                    },
                }
            )
    return chunks


def index(chunks: list[dict]) -> None:
    import chromadb
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.EMBED_MODEL)
    embeddings = model.encode(
        [c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True
    ).tolist()

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:  # recria do zero para a indexação ser repetível
        client.delete_collection(config.COLLECTION)
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[c["metadata"] for c in chunks],
    )


def main() -> None:
    pages = load_pdf(config.PDF_PATH)
    chunks = build_chunks(pages, config.PDF_PATH.name)
    articles = {c["metadata"]["article"] for c in chunks}
    print(f"{len(pages)} páginas -> {len(articles)} artigos -> {len(chunks)} chunks")
    print("Exemplo:\n", chunks[4]["text"][:300], "\n")
    index(chunks)
    print("Indexação concluída.")


if __name__ == "__main__":
    main()