"""Mede o retriever. Rode: python -m eval.run_eval [--rewrite]"""
import argparse
import json
import sys
from pathlib import Path

from src.llm import get_provider
from src.retriever import Retriever
from src.rewriter import QueryRewriter

EVAL_PATH = Path(__file__).parent / "eval_set.json"
THRESHOLDS = [0.35, 0.40, 0.45, 0.50]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--rewrite", action="store_true", help="reescreve a pergunta com o LLM antes de buscar")
    args = parser.parse_args()

    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    retriever = Retriever()
    rewriter = QueryRewriter(get_provider()) if args.rewrite else None

    def run(question: str):
        query = rewriter.rewrite(question) if rewriter else question
        return query, retriever.search(query)

    in_scope = [c for c in cases if c["expected"]]
    out_scope = [c for c in cases if not c["expected"]]
    in_scores, out_scores, ok_count = [], [], 0

    print(f"Modo: {'COM reescrita' if rewriter else 'pergunta original'}\n\n== Dentro do escopo ==")
    for c in in_scope:
        query, hits = run(c["question"])
        got = [h.article for h in hits]
        ok = any(a in got for a in c["expected"])
        ok_count += ok
        in_scores.append(hits[0].score)
        extra = f"\n      busca: {query!r}" if rewriter else ""
        print(f"{'OK   ' if ok else 'FALHA'} top1={hits[0].score:.2f} esperado={c['expected']} "
              f"veio={got} | {c['question']}{extra}")
    print(f"\nHit rate: {ok_count}/{len(in_scope)} = {ok_count / len(in_scope):.0%}")

    print("\n== Fora do escopo ==")
    for c in out_scope:
        _, hits = run(c["question"])
        out_scores.append(hits[0].score)
        print(f"top1={hits[0].score:.2f} | {c['question']}")

    print("\n== Simulação de MIN_SCORE ==")
    for t in THRESHOLDS:
        blocked_out = sum(s < t for s in out_scores)
        blocked_in = sum(s < t for s in in_scores)
        print(f"MIN_SCORE={t:.2f}: barra {blocked_out}/{len(out_scores)} fora do escopo | "
              f"barra por engano {blocked_in}/{len(in_scores)} dentro do escopo")


if __name__ == "__main__":
    main()