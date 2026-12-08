"""Run configuration A, B or C over a pair set and write one record per pair.

Usage:
  uv run python scripts/run_config.py --config A --split dev
  uv run python scripts/run_config.py --config B --split dev --max-cost 1.00
  uv run python scripts/run_config.py --config C --split dev --limit 5

Writes runs/<split>/<config>.jsonl and prints a summary. Calls already in the LLM cache cost
nothing, so re-running a finished run only rebuilds the records.
"""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime

from conflict_detection import config
from conflict_detection.configurations import build_messages, prompt_hash
from conflict_detection.data import load
from conflict_detection.embeddings import MODEL_NAME as EMBEDDING_MODEL
from conflict_detection.llm import BudgetExceeded, Client, Ledger
from conflict_detection.loop import run_c
from conflict_detection.pairs import read_jsonl
from conflict_detection.retrieval import Retriever
from conflict_detection.scoring import summarise


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True, cwd=config.ROOT)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "prompts", "scripts"], check=False, capture_output=True, text=True, cwd=config.ROOT)
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["A", "B", "C"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--max-cost", type=float, default=2.0, help="per-run cap in USD (default 2.00)")
    ap.add_argument("--limit", type=int, help="only the first N pairs (for a smoke test)")
    args = ap.parse_args()

    dataset = load()
    pairs = read_jsonl(config.ROOT / "data" / "pairs" / f"pairs_{args.split}.jsonl")[: args.limit]
    client = Client(ledger=Ledger(run_cap=args.max_cost))
    retriever = Retriever() if args.config in ("B", "C") else None
    meta = {
        "config": args.config, "split": args.split, "model": config.MODEL, "temperature": config.TEMPERATURE,
        "thinking_level": config.THINKING_LEVEL, "k": config.K_CONTEXT if args.config in ("B", "C") else 0,
        "embedding_model": EMBEDDING_MODEL if args.config in ("B", "C") else None,
        "prompt_hash": prompt_hash(), "git_commit": git_commit(),
    }

    out = config.RUNS_DIR / args.split / f"{args.config}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        for n, pair in enumerate(pairs, 1):
            if args.config == "C":
                tag = f"{args.split}/C/{pair.id_1}|{pair.id_2}"
                c_record = run_c(pair, dataset.documents[pair.doc], client, retriever, tag=tag)
                records.append({**meta, "time": datetime.now(UTC).isoformat(timespec="seconds"), **c_record})
                if n % 20 == 0:
                    print(f"  {n}/{len(pairs)}", file=sys.stderr)
                continue
            msgs = build_messages(args.config, pair, dataset.documents[pair.doc], retriever)
            ans = client.ask(msgs.system, msgs.user, tag=f"{args.split}/{args.config}/{pair.id_1}|{pair.id_2}")
            records.append({
                **meta, "time": datetime.now(UTC).isoformat(timespec="seconds"),
                "doc": pair.doc, "id_1": pair.id_1, "id_2": pair.id_2, "gold": pair.gold, "kind": pair.kind,
                "conflict_type": pair.conflict_type,
                "verdict": ans.verdict, "justification": ans.justification, "cited_requirements": ans.cited_requirements,
                "failure": ans.failure, "errors": ans.errors,
                "context_ids": [h.id for h in msgs.context], "context_scores": [round(h.score, 4) for h in msgs.context],
                "input_tokens": ans.input_tokens, "output_tokens": ans.output_tokens, "thinking_tokens": ans.thinking_tokens,
                "cost_usd": ans.cost_usd, "latency_s": ans.latency_s, "model_version": ans.model_version,
                "attempts": ans.attempts, "cached": ans.cached, "cache_key": ans.cache_key,
                "system_prompt": msgs.system, "user_prompt": msgs.user,
            })
            if n % 20 == 0:
                print(f"  {n}/{len(pairs)}", file=sys.stderr)
    except BudgetExceeded as e:
        print(f"Stopped after {len(records)} pairs: {e}", file=sys.stderr)

    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{args.split} {args.config}: {len(records)}/{len(pairs)} pairs -> {out.relative_to(config.ROOT)}")
    for k, v in summarise(records).items():
        print(f"  {k}: {v}")
    print(f"  spent this run: ${client.ledger.run_spent:.4f}   project total: ${client.ledger.spent():.4f} of ${config.BUDGET_TOTAL_USD:.2f}")


if __name__ == "__main__":
    main()
