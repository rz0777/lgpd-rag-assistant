from src.ingest import build_chunks


def test_build_chunks_splits_by_article():
    pages = [(1, "Art. 1º Esta Lei dispõe sobre X.\nParágrafo único.\nArt. 2º A disciplina Y.")]
    chunks = build_chunks(pages, "lgpd.pdf")
    assert [c["metadata"]["article"] for c in chunks] == ["1", "2"]


def test_build_chunks_handles_lettered_articles():
    pages = [(1, "Art. 55-A. Fica criada a ANPD.")]
    chunks = build_chunks(pages, "lgpd.pdf")
    assert chunks[0]["metadata"]["article"] == "55-A"


def test_inline_reference_does_not_open_new_article():
    pages = [(1, "Art. 5º Para os fins:\nconforme o art. 7º desta Lei.")]
    chunks = build_chunks(pages, "lgpd.pdf")
    assert len(chunks) == 1