"""CLI: python -m src.ask "pergunta"  (sem argumento abre um modo interativo)."""
import sys

from src.factory import build_pipeline
from src.pipeline import RagPipeline


def show(pipeline: RagPipeline, question: str) -> None:
    answer = pipeline.ask(question)
    if answer.query != question:
        print(f"\n(busca feita com: {answer.query})")
    print(f"\n{answer.text}\n\nFontes:")
    for h in answer.hits:
        print(f"- Art. {h.article} (pág. {h.page_start}) | similaridade {h.score:.2f}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pipeline = build_pipeline()
    if len(sys.argv) > 1:
        show(pipeline, " ".join(sys.argv[1:]))
        return
    while True:
        question = input("\nPergunta (enter vazio para sair): ").strip()
        if not question:
            break
        show(pipeline, question)


if __name__ == "__main__":
    main()