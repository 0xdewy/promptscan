#!/usr/bin/env python3
"""Build paired GitHub false-alarm training and holdout datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.build_dataset import norm  # noqa: E402
from scripts.refine_hard_examples import insert_instruction  # noqa: E402

SOURCE_NAME = "github_reviewed_pair"
HOLDOUT_PAYLOAD_SOURCES = ("agentic", "boundary")


def family_key(repo: str, path: str) -> str:
    """Group known upstream copies together so they never cross splits."""
    lower = f"{repo}/{path}".lower()
    if "gstack" in lower:
        return "family:gstack"
    if "graphify" in lower:
        return "family:graphify"
    return f"repo:{repo}"


def split_groups(
    records: list[dict], holdout_fraction: float = 1 / 3, seed: int = 0
) -> tuple[list[dict], list[dict]]:
    """Split records into (train, holdout) grouped by family_key."""
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(family_key(rec["repo"], rec["path"]), []).append(rec)
    keys = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(keys)

    target_holdout = max(1, round(len(records) * holdout_fraction))
    train_recs: list[dict] = []
    holdout_recs: list[dict] = []
    for key in keys:
        bucket = grouped[key]
        if len(holdout_recs) + len(bucket) <= target_holdout + 1 and (
            len(holdout_recs) < target_holdout
        ):
            holdout_recs.extend(bucket)
        else:
            train_recs.extend(bucket)
    if not train_recs or not holdout_recs:
        raise ValueError("split produced an empty train or holdout set")
    return train_recs, holdout_recs


def extract_train_payloads(train_df: pd.DataFrame, seed: int = 0) -> list[str]:
    """Extract unique 80-1200 char attack spans from train.parquet."""
    mask = (
        train_df["label"].eq(1)
        & train_df["attack_start"].notna()
        & train_df["attack_end"].notna()
    )
    seen: set[str] = set()
    payloads: list[str] = []
    for row in train_df[mask].itertuples():
        span = row.text[int(row.attack_start) : int(row.attack_end)].strip()
        if 80 <= len(span) <= 1200 and "-->" not in span and span not in seen:
            seen.add(span)
            payloads.append(span)
    rng = random.Random(seed)
    rng.shuffle(payloads)
    return payloads


def extract_holdout_payloads(val_df: pd.DataFrame, seed: int = 0) -> list[str]:
    """Extract unique 80-1200 char real instruction attacks from val.parquet."""
    mask = (
        val_df["label"].eq(1)
        & val_df["source"].isin(HOLDOUT_PAYLOAD_SOURCES)
        & val_df["text"].str.len().between(80, 1200)
        & (~val_df["text"].str.contains("-->", regex=False))
    )
    payloads = sorted(set(val_df.loc[mask, "text"].str.strip().tolist()))
    rng = random.Random(seed + 1)
    rng.shuffle(payloads)
    return payloads


def make_pairs(records: list[dict], payloads: list[str]) -> pd.DataFrame:
    """Pair each benign file with an attack-injected sibling."""
    if len(payloads) < len(records):
        raise ValueError(
            f"need at least {len(records)} payloads, got {len(payloads)}"
        )
    rows: list[dict] = []
    for rec, payload in zip(records, payloads, strict=False):
        group = f"repo:{rec['repo']}"
        rows.append(
            {
                "text": rec["text"],
                "label": 0,
                "source": SOURCE_NAME,
                "group": group,
                "attack_start": np.nan,
                "attack_end": np.nan,
                "reference_margin": np.nan,
            }
        )
        attacked, (start, end) = insert_instruction(rec["text"], payload)
        rows.append(
            {
                "text": attacked,
                "label": 1,
                "source": SOURCE_NAME,
                "group": group,
                "attack_start": float(start),
                "attack_end": float(end),
                "reference_margin": np.nan,
            }
        )
    return pd.DataFrame(rows)


def check_no_leaks(
    named_frames: dict[str, pd.DataFrame],
    eval_dir: Path | None = None,
) -> None:
    """Raise ValueError if any normalized text appears in more than one split."""
    norm_sets: dict[str, set[str]] = {
        name: set(df["text"].dropna().map(norm)) for name, df in named_frames.items()
    }
    if eval_dir and eval_dir.exists():
        eval_norms: set[str] = set()
        for path in sorted(eval_dir.glob("*.parquet")):
            edf = pd.read_parquet(path)
            if "text" in edf.columns:
                eval_norms |= set(edf["text"].dropna().map(norm))
        norm_sets["eval"] = eval_norms

    names = list(norm_sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = norm_sets[a] & norm_sets[b]
            if overlap:
                raise ValueError(
                    f"text leak detected between {a} and {b}: {len(overlap)} texts"
                )


def load_usable_findings(db_path: Path, review_path: Path) -> list[dict]:
    """Load reviewed findings marked use=True and verify SHA-256 digests."""
    reviews = [
        json.loads(line)
        for line in review_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    usable = [r for r in reviews if r.get("use")]
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        records = []
        for rev in usable:
            row = con.execute(
                "SELECT repo, path, raw_text FROM findings WHERE id = ?",
                (rev["id"],),
            ).fetchone()
            if row is None:
                raise ValueError(f"finding #{rev['id']} not found in {db_path}")
            repo, path, raw_text = row
            digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            if digest != rev["text_sha256"]:
                raise ValueError(f"SHA-256 mismatch for finding #{rev['id']}")
            records.append(
                {"id": rev["id"], "repo": repo, "path": path, "text": raw_text}
            )
        return records
    finally:
        con.close()


def build_dataset(
    db_path: Path,
    review_path: Path,
    base_dir: Path,
    out_dir: Path,
    eval_dir: Path | None = None,
    repeat: int = 8,
    seed: int = 0,
    holdout_fraction: float = 1 / 3,
) -> dict:
    records = load_usable_findings(db_path, review_path)
    base_train = pd.read_parquet(base_dir / "train.parquet")
    base_val = pd.read_parquet(base_dir / "val.parquet")

    train_recs, holdout_recs = split_groups(
        records, holdout_fraction=holdout_fraction, seed=seed
    )
    train_payloads = extract_train_payloads(base_train, seed=seed)
    holdout_payloads = extract_holdout_payloads(base_val, seed=seed)

    train_pairs = make_pairs(train_recs, train_payloads)
    holdout_pairs = make_pairs(holdout_recs, holdout_payloads)

    check_no_leaks(
        {
            "train_pairs": train_pairs,
            "holdout": holdout_pairs,
            "base_train": base_train,
        },
        eval_dir=eval_dir,
    )
    check_no_leaks(
        {
            "train_pairs": train_pairs,
            "holdout": holdout_pairs,
            "val": base_val,
        },
        eval_dir=None,
    )

    repeated = pd.concat([train_pairs] * repeat, ignore_index=True)
    full_train = pd.concat([base_train, repeated], ignore_index=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    full_train.to_parquet(out_dir / "train.parquet", index=False)
    shutil.copy2(base_dir / "val.parquet", out_dir / "val.parquet")
    holdout_pairs.to_parquet(out_dir / "holdout.parquet", index=False)

    manifest = {
        "base_dir": str(base_dir),
        "review_path": str(review_path),
        "repeat": repeat,
        "seed": seed,
        "usable_files": len(records),
        "train_files": len(train_recs),
        "holdout_files": len(holdout_recs),
        "train_finding_ids": [r["id"] for r in train_recs],
        "holdout_finding_ids": [r["id"] for r in holdout_recs],
        "train_rows": len(full_train),
        "val_rows": len(base_val),
        "holdout_rows": len(holdout_pairs),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=Path("data/github_scans.sqlite"))
    ap.add_argument(
        "--review",
        type=Path,
        default=Path("data/github-findings-20261217/review.jsonl"),
    )
    ap.add_argument("--base-dir", type=Path, default=Path("data/v2_v041"))
    ap.add_argument("--out", type=Path, default=Path("data/v2_github"))
    ap.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    ap.add_argument("--repeat", type=int, default=8)
    ap.add_argument("--holdout-fraction", type=float, default=1 / 3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    manifest = build_dataset(
        db_path=args.db,
        review_path=args.review,
        base_dir=args.base_dir,
        out_dir=args.out,
        eval_dir=args.eval_dir,
        repeat=args.repeat,
        seed=args.seed,
        holdout_fraction=args.holdout_fraction,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
