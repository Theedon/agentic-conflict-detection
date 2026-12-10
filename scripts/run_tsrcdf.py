"""Train the TSRCDF-SS baseline and predict the test pairs, writing one record per pair.

Usage:
  uv run python scripts/run_tsrcdf.py --seed 1 --hide-scores
  uv run python scripts/run_tsrcdf.py --seed 1 --predict-only

Training stops before any test pair is predicted if the model scores below the build check on the
held-out CN pairs. --predict-only reuses the saved model of that seed, for example after a test pair
has been corrected.

Writes models/tsrcdf/seed<N>/ (the model and its training log) and runs/test/TSRCDF-SS_seed<N>.jsonl.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime

import torch

from conflict_detection import config, tsrcdf
from conflict_detection.data import load
from conflict_detection.pairs import read_jsonl
from conflict_detection.scoring import summarise


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True, cwd=config.ROOT)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts"], check=False, capture_output=True, text=True, cwd=config.ROOT)
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--predict-only", action="store_true", help="reuse the saved model instead of training")
    ap.add_argument("--hide-scores", action="store_true", help="print only the number of test pairs predicted")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = config.ROOT / "models" / "tsrcdf" / f"seed{args.seed}"
    log_path = folder / "training.json"

    if not args.predict_only:
        cn_train, held_out = tsrcdf.split_cn(tsrcdf.load_cn())
        training = cn_train + tsrcdf.development_examples(load())
        print(f"seed {args.seed}: {len(training)} training pairs, {len(held_out)} held out, on {device}", flush=True)
        start = time.time()
        model, history = tsrcdf.train(training, held_out, args.seed, device, log=lambda s: print(s, flush=True))
        model.save(folder)
        log_path.write_text(json.dumps({
            "seed": args.seed, "git_commit": git_commit(), "torch": torch.__version__, "device": device,
            "training_pairs": len(training), "training_conflicts": sum(e.label for e in training),
            "held_out_pairs": len(held_out), "minutes": round((time.time() - start) / 60, 1), "classifier_history": history,
        }, indent=2) + "\n", encoding="utf-8")

    training_log = json.loads(log_path.read_text(encoding="utf-8"))
    macro_f1 = training_log["classifier_history"][-1]["macro_f1"]
    print(f"held-out CN macro-F1: {macro_f1:.4f} (needs {tsrcdf.MIN_CN_MACRO_F1})")
    if macro_f1 < tsrcdf.MIN_CN_MACRO_F1:
        sys.exit("Build check failed: the test pairs were not predicted.")

    model = tsrcdf.Tsrcdf.load(folder, device)
    pairs = read_jsonl(config.ROOT / "data" / "pairs" / "pairs_test.jsonl")
    probabilities = model.conflict_probabilities([(p.text_1, p.text_2) for p in pairs])
    now = datetime.now(UTC).isoformat(timespec="seconds")
    records = [
        {
            "config": "TSRCDF-SS", "split": "test", "seed": args.seed, "git_commit": git_commit(),
            "trained_at_commit": training_log["git_commit"], "time": now,
            "doc": p.doc, "id_1": p.id_1, "id_2": p.id_2, "gold": p.gold, "kind": p.kind, "conflict_type": p.conflict_type,
            "verdict": "Conflict" if prob > 0.5 else "No conflict", "p_conflict": round(prob, 6), "failure": None,
            # It runs locally, so it uses no LLM tokens and costs nothing.
            "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cost_usd": 0.0,
        }
        for p, prob in zip(pairs, probabilities, strict=True)
    ]
    out = config.RUNS_DIR / "test" / f"TSRCDF-SS_seed{args.seed}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"test: {len(records)}/{len(pairs)} pairs -> {out.relative_to(config.ROOT)}")
    if args.hide_scores:
        print("  (scores hidden)")
    else:
        for k, v in summarise(records).items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
