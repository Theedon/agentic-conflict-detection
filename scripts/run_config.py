"""Run configuration A, B or C over a pair set or the deletion cases and write one record per pair.

Usage:
  uv run python scripts/run_config.py --config A --split dev
  uv run python scripts/run_config.py --config B --split dev --max-cost 1.00
  uv run python scripts/run_config.py --config C --split dev --limit 5
  uv run python scripts/run_config.py --config C --split test --hide-scores
  uv run python scripts/run_config.py --config C --split deletion
  uv run python scripts/run_config.py --config C --split dev --thinking-level high --max-output-tokens 8192

Writes runs/<split>/<config>.jsonl and prints a summary. Calls already in the LLM cache cost
nothing, so re-running a finished run only rebuilds the records.

The deletion split judges each deletion case's pair against its document without the bridge. Its
summary never shows scores: the cases are scored by exact match, not as Conflict or not.
--hide-scores does the same for the other splits, to keep checks of the answer key blind.

--thinking-level and --max-output-tokens default to the frozen values in config.py. A run with any
other value is exploratory: it writes to runs/exploratory/<split>/ instead, and its records carry
the values used. Its calls have their own cache keys, so they never mix with the frozen answers.
"""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from conflict_detection import config
from conflict_detection.configurations import build_messages, prompt_hash
from conflict_detection.data import load
from conflict_detection.deletion import deletion_document, deletion_pair, read_cases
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


def output_path(config_name: str, split: str, thinking_level: str, max_output_tokens: int) -> Path:
    """The frozen run's file, or a file under runs/exploratory/ when a setting differs from config.py."""
    if thinking_level == config.THINKING_LEVEL and max_output_tokens == config.MAX_OUTPUT_TOKENS:
        return config.RUNS_DIR / split / f"{config_name}.jsonl"
    name = f"{config_name}_thinking-{thinking_level}_max-{max_output_tokens}.jsonl"
    return config.RUNS_DIR / "exploratory" / split / name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["A", "B", "C"], required=True)
    ap.add_argument("--split", choices=["dev", "test", "deletion"], required=True)
    ap.add_argument("--max-cost", type=float, default=2.0, help="per-run cap in USD (default 2.00)")
    ap.add_argument("--limit", type=int, help="only the first N pairs (for a smoke test)")
    ap.add_argument("--hide-scores", action="store_true", help="print only the number of pairs and failures")
    ap.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high"], default=config.THINKING_LEVEL,
                    help=f"exploratory runs only (default {config.THINKING_LEVEL})")
    ap.add_argument("--max-output-tokens", type=int, default=config.MAX_OUTPUT_TOKENS,
                    help=f"exploratory runs only (default {config.MAX_OUTPUT_TOKENS})")
    args = ap.parse_args()

    dataset = load()
    pairs_dir = config.ROOT / "data" / "pairs"
    # One (pair, document, extra record fields) per judgement.
    if args.split == "deletion":
        test_pairs = read_jsonl(pairs_dir / "pairs_test.jsonl")
        items = [(deletion_pair(c, test_pairs), deletion_document(c, dataset), {"case": c.case, "bridge": c.bridge})
                 for c in read_cases()]
    else:
        items = [(p, dataset.documents[p.doc], {}) for p in read_jsonl(pairs_dir / f"pairs_{args.split}.jsonl")]
    items = items[: args.limit]
    client = Client(ledger=Ledger(run_cap=args.max_cost), thinking_level=args.thinking_level,
                    max_output_tokens=args.max_output_tokens)
    retriever = Retriever() if args.config in ("B", "C") else None
    meta = {
        "config": args.config, "split": args.split, "model": config.MODEL, "temperature": config.TEMPERATURE,
        "thinking_level": args.thinking_level, "max_output_tokens": args.max_output_tokens, "k": config.K_CONTEXT if args.config in ("B", "C") else 0,
        "embedding_model": EMBEDDING_MODEL if args.config in ("B", "C") else None,
        "prompt_hash": prompt_hash(), "git_commit": git_commit(),
    }

    out = output_path(args.config, args.split, args.thinking_level, args.max_output_tokens)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        for n, (pair, document, extra) in enumerate(items, 1):
            if args.config == "C":
                tag = f"{args.split}/C/{pair.id_1}|{pair.id_2}"
                c_record = run_c(pair, document, client, retriever, tag=tag)
                records.append({**meta, **extra, "time": datetime.now(UTC).isoformat(timespec="seconds"), **c_record})
                if n % 20 == 0:
                    print(f"  {n}/{len(items)}", file=sys.stderr)
                continue
            msgs = build_messages(args.config, pair, document, retriever)
            ans = client.ask(msgs.system, msgs.user, tag=f"{args.split}/{args.config}/{pair.id_1}|{pair.id_2}")
            records.append({
                **meta, **extra, "time": datetime.now(UTC).isoformat(timespec="seconds"),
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
                print(f"  {n}/{len(items)}", file=sys.stderr)
    except BudgetExceeded as e:
        print(f"Stopped after {len(records)} pairs: {e}", file=sys.stderr)

    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{args.split} {args.config}: {len(records)}/{len(items)} pairs -> {out.relative_to(config.ROOT)}")
    if args.hide_scores or args.split == "deletion":
        print(f"  failures: {sum(1 for r in records if r['failure'])}   (scores hidden)")
    else:
        for k, v in summarise(records).items():
            print(f"  {k}: {v}")
    print(f"  spent this run: ${client.ledger.run_spent:.4f}   project total: ${client.ledger.spent():.4f} of ${config.BUDGET_TOTAL_USD:.2f}")


if __name__ == "__main__":
    main()
