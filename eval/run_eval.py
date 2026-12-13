"""Mede a busca. Rode: python -m eval.run_eval --mode original|rewrite|merge"""
import argparse
import json
import sys
from pathlib import Path

from src import config
from src.llm import get_provider
from src.retriever import Retriever
from src.retrieval import search_with_rewrite
from src.rewriter import QueryRewriter

EVAL_PATH = Path(__file__).parent / "eval_set.json"
THRESHOLDS = [0.40, 0.45, 0.50, 0.55]


def first_rank(got: list[str], expected: list[str]):
    return next((i for i, a in enumerate(got, 1) if a in expected), None)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["original", "rewrite", "merge"], default="original")
    args = parser.parse_args()

    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    retriever = Retriever()
    rewriter = None if args.mode == "original" else QueryRewriter(get_provider())
    merge = args.mode == "merge"

    in_scope = [c for c in cases if c["expected"]]
    out_scope = [c for c in cases if not c["expected"]]
    in_scores, out_scores, ranks = [], [], []

    print(f"Modo: {args.mode}\n\n== Dentro do escopo ==")
    for c in in_scope:
        hits, query = search_with_rewrite(c["question"], retriever, rewriter, merge=merge)
        got = [h.article for h in hits]
        rank = first_rank(got, c["expected"])
        ranks.append(rank)
        in_scores.append(hits[0].score)
        extra = f"\n      busca: {query!r}" if query != c["question"] else ""
        print(f"{'OK   ' if rank else 'FALHA'} {('#' + str(rank)) if rank else '--':>2} "
              f"top1={hits[0].score:.2f} esperado={c['expected']} veio={got} | {c['question']}{extra}")

    n = len(in_scope)
    hit = sum(r is not None for r in ranks)
    hit1 = sum(r == 1 for r in ranks)
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"\nHit@{config.TOP_K}: {hit}/{n} = {hit / n:.0%} | "
          f"Hit@1: {hit1}/{n} = {hit1 / n:.0%} | MRR: {mrr:.2f}")

    print("\n== Fora do escopo ==")
    for c in out_scope:
        hits, _ = search_with_rewrite(c["question"], retriever, rewriter, merge=merge)
        out_scores.append(hits[0].score)
        print(f"top1={hits[0].score:.2f} | {c['question']}")

    print(f"\n== Simulação de MIN_SCORE (menor nota dentro do escopo: {min(in_scores):.2f}) ==")
    for t in THRESHOLDS:
        print(f"MIN_SCORE={t:.2f}: barra {sum(s < t for s in out_scores)}/{len(out_scores)} fora do escopo | "
              f"barra por engano {sum(s < t for s in in_scores)}/{n} dentro do escopo")


if __name__ == "__main__":
    main()