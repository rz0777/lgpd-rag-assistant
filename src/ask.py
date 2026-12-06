"""CLI: python -m src.ask "pergunta"  (sem argumento abre um modo interativo)."""
import sys

from src.llm import get_provider
from src.pipeline import RagPipeline
from src.retriever import Retriever


def show(pipeline: RagPipeline, question: str) -> None:
    answer = pipeline.ask(question)
    print(f"\n{answer.text}\n\nFontes:")
    for h in answer.hits:
        print(f"- Art. {h.article} (pág. {h.page_start}) | similaridade {h.score:.2f}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # acentos no terminal do Windows
    pipeline = RagPipeline(Retriever(), get_provider())
    if len(sys.argv) > 1:
        show(pipeline, " ".join(sys.argv[1:]))
        return
    while True:  # modo interativo: carrega o modelo uma vez e pergunta várias
        question = input("\nPergunta (enter vazio para sair): ").strip()
        if not question:
            break
        show(pipeline, question)


if __name__ == "__main__":
    main()