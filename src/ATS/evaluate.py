"""Check whether the ATS score agrees with human judgement.

Put labelled pairs in eval/pairs.jsonl, one JSON object per line:
    {"resume": "eval/data/r1.pdf", "job": "eval/data/jd1.txt", "label": 80}
"label" is your own 0-100 rating of how well the resume fits the job.
Use at least 20 pairs with a spread of good and bad matches.

Usage:
    python evaluate.py --pairs eval/pairs.jsonl
"""
import argparse
import json

from scipy.stats import spearmanr

from main import analyze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="eval/pairs.jsonl")
    parser.add_argument("--out", default="eval/results.json")
    args = parser.parse_args()

    with open(args.pairs, encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    if len(pairs) < 3:
        raise SystemExit("Need at least 3 labelled pairs (20+ recommended).")

    rows = []
    for i, pair in enumerate(pairs, 1):
        print(f"\n### Pair {i}/{len(pairs)}: {pair['resume']} vs {pair['job']}")
        report = analyze(pair["resume"], pair["job"])
        rows.append({
            **pair,
            "predicted": report["overall_score"],
            "computed_only": report["computed"]["computed_content_score"],
        })

    labels = [r["label"] for r in rows]
    summary = {"pairs": len(rows)}
    for key in ("predicted", "computed_only"):
        preds = [r[key] for r in rows]
        rho, p = spearmanr(labels, preds)
        mae = sum(abs(a - b) for a, b in zip(labels, preds)) / len(rows)
        summary[key] = {"spearman": round(float(rho), 3), "p_value": round(float(p), 4), "mae": round(mae, 1)}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)

    print("\n==== Evaluation ====")
    for key in ("predicted", "computed_only"):
        s = summary[key]
        print(f"{key:>14}: Spearman {s['spearman']}  (p={s['p_value']})  MAE {s['mae']}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
