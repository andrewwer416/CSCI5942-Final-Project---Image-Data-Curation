"""Describe what each training selection contains, next to train2017 and val2017.

Post-hoc diagnostic only: val2017 is used to describe the finished selections, never to build
them. Reads the JSONL manifests (COCO annotations only, no images) and prints a Markdown table.

    python3 scripts/profile_selections.py > reports/results/selection_profile.md
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

PERSON = 1
SELECTIONS = {
    "D1 random": "random_seed5942_n15000.jsonl",
    "D2 category-balanced": "category_balanced_t0p025_cap4_seed5942_n15000.jsonl",
    "D3 visual diversity": "visual_diversity_k50_dup0p99_seed5942_n15000.jsonl",
    "D4 caption diversity": "caption_semantic_k50_seed5942_n15000.jsonl",
    "D5 quality-aware": "quality_aware_k50_dup0p99_topiq_lam0p1099_seed5942_n15000.jsonl",
}


def load(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def category_share(records: list[dict]) -> dict[int, float]:
    """Share of images that contain each category (image incidence, normalized to sum 1)."""
    counts = Counter(c for r in records for c in set(r["category_ids"]))
    total = sum(counts.values())
    return {c: n / total for c, n in counts.items()}


def total_variation(p: dict[int, float], q: dict[int, float]) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def profile(records: list[dict], val_share: dict[int, float]) -> dict[str, float]:
    n = len(records)
    words = [len(c["text"].split()) for r in records for c in r["captions"]]
    return {
        "images": n,
        "person %": 100 * sum(PERSON in r["category_ids"] for r in records) / n,
        "no objects %": 100 * sum(not r["category_ids"] for r in records) / n,
        "objects/img": statistics.fmean(r["object_count"] for r in records),
        "categories/img": statistics.fmean(len(set(r["category_ids"])) for r in records),
        "short side px": statistics.median(min(r["width"], r["height"]) for r in records),
        "caption words": statistics.fmean(words),
        "category TV to val": total_variation(category_share(records), val_share),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifests", type=Path, default=Path("data/interim/manifests"))
    parser.add_argument("--selections", type=Path, default=Path("data/processed/selections"))
    args = parser.parse_args(argv)

    val = load(args.manifests / "val2017.jsonl")
    train = {r["image_id"]: r for r in load(args.manifests / "train2017.jsonl")}
    val_share = category_share(val)

    rows = {"train2017 (pool)": profile(list(train.values()), val_share)}
    for name, file in SELECTIONS.items():
        ids = [r["image_id"] for r in load(args.selections / file)]
        rows[name] = profile([train[i] for i in ids], val_share)
    rows["val2017 (test)"] = profile(val, val_share)

    cols = list(next(iter(rows.values())))
    print("| Set | " + " | ".join(cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for name, row in rows.items():
        cells = [f"{v:,.0f}" if k in ("images", "short side px") else f"{v:.3f}" if "TV" in k
                 else f"{v:.1f}" if isinstance(v, float) and not math.isnan(v) else str(v)
                 for k, v in row.items()]
        print(f"| {name} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
