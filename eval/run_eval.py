"""Mede se o retriever traz o artigo certo. Rode: python -m eval.run_eval"""
import json
import sys
from pathlib import Path

from src.retriever import Retriever

EVAL_PATH = Path(__file__).parent / "eval_set.json"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    retriever = Retriever()
    in_scope = [c for c in cases if c["expected"]]
    out_scope = [c for c in cases if not c["expected"]]

    print("== Dentro do escopo ==")
    ok_count = 0
    for c in in_scope:
        hits = retriever.search(c["question"])
        got = [h.article for h in hits]
        ok = any(a in got for a in c["expected"])
        ok_count += ok
        print(f"{'OK   ' if ok else 'FALHA'} top1={hits[0].score:.2f} "
              f"esperado={c['expected']} veio={got} | {c['question']}")
    print(f"\nHit rate: {ok_count}/{len(in_scope)} = {ok_count / len(in_scope):.0%}")

    print("\n== Fora do escopo (nota do melhor resultado) ==")
    for c in out_scope:
        hits = retriever.search(c["question"])
        print(f"top1={hits[0].score:.2f} | {c['question']}")


if __name__ == "__main__":
    main()