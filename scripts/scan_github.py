"""Background scanner for public GitHub AI-agent files (no cloning).

Queries GitHub Code Search via `gh api` for high-signal agent files
(CLAUDE.md, AGENTS.md, .cursorrules, SKILL.md, copilot-instructions.md),
fetches raw file text in memory, scans with promptscan on CPU, and stores
positives (prompt injection or hidden Unicode) in SQLite.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

FILENAMES = [
    "filename:CLAUDE.md",
    "filename:AGENTS.md",
    "filename:.cursorrules",
    "filename:SKILL.md",
    "filename:copilot-instructions.md",
    "filename:GEMINI.md",
]
# GitHub Code Search caps each query at 1,000 results (10 pages x 100).
# Slicing by file size expands coverage to tens of thousands of unique files.
SIZE_BUCKETS = [
    "size:100..800",
    "size:801..2000",
    "size:2001..5000",
    "size:5001..12000",
    "size:12001..30000",
    "size:30001..100000",
]
QUERIES = [f"{fn} {sb}" for sb in SIZE_BUCKETS for fn in FILENAMES]
DEFAULT_DB = Path("data/github_scans.sqlite")
DEFAULT_MODEL = Path("models/release")
DEFAULT_EXPORT = Path("data/v2/raw/github_verified.parquet")
MAX_SEARCH_PAGE = 10  # GitHub Code Search caps at 1,000 results (10 * 100)


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS scanned_files (
            repo TEXT NOT NULL,
            path TEXT NOT NULL,
            sha TEXT NOT NULL,
            scanned_at INTEGER NOT NULL,
            score REAL NOT NULL,
            hit INTEGER NOT NULL,
            PRIMARY KEY (repo, path, sha)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS findings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            repo TEXT NOT NULL,
            path TEXT NOT NULL,
            sha TEXT NOT NULL,
            html_url TEXT NOT NULL,
            kind TEXT NOT NULL,
            score REAL,
            line INTEGER NOT NULL,
            message TEXT NOT NULL,
            snippet TEXT NOT NULL,
            raw_text TEXT NOT NULL,
            found_at INTEGER NOT NULL,
            review TEXT
        )
        """
    )
    cols = {r[1] for r in conn.execute("PRAGMA table_info(findings)").fetchall()}
    if "review" not in cols:
        conn.execute("ALTER TABLE findings ADD COLUMN review TEXT")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cursor (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            query_idx INTEGER NOT NULL,
            page INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT OR IGNORE INTO cursor (id, query_idx, page) VALUES (1, 0, 1)"
    )
    conn.commit()
    return conn


def next_query(conn: sqlite3.Connection) -> tuple[str, int]:
    row = conn.execute("SELECT query_idx, page FROM cursor WHERE id = 1").fetchone()
    q_idx, page = int(row[0]), int(row[1])
    query = QUERIES[q_idx % len(QUERIES)]
    next_q = (q_idx + 1) % len(QUERIES)
    next_p = page + 1 if next_q == 0 else page
    if next_p > MAX_SEARCH_PAGE:
        next_p = 1
    conn.execute(
        "UPDATE cursor SET query_idx = ?, page = ? WHERE id = 1",
        (next_q, next_p),
    )
    conn.commit()
    return query, page


def raw_url_from_html(html_url: str) -> str | None:
    prefix = "https://github.com/"
    if not html_url.startswith(prefix) or "/blob/" not in html_url:
        return None
    rest = html_url[len(prefix) :]
    return "https://raw.githubusercontent.com/" + rest.replace("/blob/", "/", 1)


def search_github(query: str, page: int, per_page: int) -> list[dict]:
    cmd = [
        "gh",
        "api",
        "-X",
        "GET",
        "/search/code",
        "-f",
        f"q={query}",
        "-f",
        f"per_page={min(per_page, 100)}",
        "-f",
        f"page={page}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gh api failed: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    return data.get("items", [])


def fetch_raw_text(raw_url: str, max_bytes: int) -> str | None:
    req = urllib.request.Request(
        raw_url,
        headers={"User-Agent": "promptscan-github-scanner/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read(max_bytes + 1)
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    if not raw or len(raw) > max_bytes:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def label_finding(conn: sqlite3.Connection, finding_id: int, label: str) -> None:
    cur = conn.execute(
        "UPDATE findings SET review = ? WHERE id = ?",
        (label, finding_id),
    )
    conn.commit()
    if cur.rowcount == 0:
        raise SystemExit(f"Finding id={finding_id} not found.")
    print(f"Marked finding #{finding_id} as {label}.")


def export_verified(conn: sqlite3.Connection, out_path: Path) -> None:
    import pandas as pd

    rows = conn.execute(
        "SELECT id, repo, path, html_url, kind, score, review, raw_text "
        "FROM findings WHERE review IN ('fp', 'tp') ORDER BY id"
    ).fetchall()
    if not rows:
        print("No reviewed findings to export.")
        return
    records = [
        {
            "text": raw_text,
            "label": 0 if review == "fp" else 1,
            "source": f"github_{review}",
            "repo": repo,
            "path": path,
            "html_url": html_url,
            "score": score,
            "kind": kind,
        }
        for _id, repo, path, html_url, kind, score, review, raw_text in rows
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records).drop_duplicates(subset=["repo", "path", "text"])
    df.to_parquet(out_path, index=False)
    print(f"Exported {len(df)} verified rows to {out_path}.")


def print_summary(conn: sqlite3.Connection) -> None:
    scanned = conn.execute("SELECT COUNT(*) FROM scanned_files").fetchone()[0]
    hits = conn.execute(
        "SELECT COUNT(*) FROM scanned_files WHERE hit = 1"
    ).fetchone()[0]
    by_kind = conn.execute(
        "SELECT kind, COUNT(*) FROM findings GROUP BY kind ORDER BY COUNT(*) DESC"
    ).fetchall()
    by_rev = conn.execute(
        "SELECT COALESCE(review, 'unreviewed'), COUNT(*) FROM findings GROUP BY review"
    ).fetchall()
    print(f"Scanned files: {scanned} | Files with findings: {hits}")
    if by_kind:
        print("Findings by kind:", ", ".join(f"{k}={n}" for k, n in by_kind))
    if by_rev:
        print("Review status:", ", ".join(f"{k}={n}" for k, n in by_rev))
    unreviewed = conn.execute(
        "SELECT id, kind, score, repo, path, html_url, snippet FROM findings "
        "WHERE review IS NULL ORDER BY id DESC LIMIT 10"
    ).fetchall()
    if unreviewed:
        print("Unreviewed findings:")
        for fid, kind, score, repo, path, html_url, snippet in unreviewed:
            sc = f"{score:.4f}" if score is not None else "  -   "
            print(f"  #{fid} [{kind:<9}] {sc} {repo}/{path}")
            print(f"      {html_url}")
            print(f"      {snippet[:90]}")


def run_scan(args: argparse.Namespace) -> int:
    conn = init_db(args.db)
    if args.label:
        fid_str, tag = args.label
        if tag not in ("fp", "tp"):
            raise SystemExit("Label must be 'fp' (false alarm) or 'tp' (real attack).")
        label_finding(conn, int(fid_str), tag)
        if args.export_parquet:
            export_verified(conn, args.export_parquet)
        return 0
    if args.export_parquet:
        export_verified(conn, args.export_parquet)
        return 0
    if args.summary:
        print_summary(conn)
        return 0

    load1 = os.getloadavg()[0]
    if args.max_load > 0 and load1 > args.max_load:
        print(f"Skipping scan: 1-min load {load1:.2f} > max_load {args.max_load:.2f}")
        return 0

    query, page = next_query(conn)
    items = search_github(query, page=page, per_page=max(args.max_files * 2, 30))
    pending = []
    for item in items:
        repo = item["repository"]["full_name"]
        path = item["path"]
        sha = item["sha"]
        html_url = item["html_url"]
        exists = conn.execute(
            "SELECT 1 FROM scanned_files WHERE repo = ? AND path = ? AND sha = ?",
            (repo, path, sha),
        ).fetchone()
        if exists:
            continue
        raw_url = raw_url_from_html(html_url)
        if raw_url:
            pending.append((repo, path, sha, html_url, raw_url))
        if len(pending) >= args.max_files:
            break

    if not pending:
        print(f"Query {query!r} page {page}: 0 new files to scan.")
        return 0

    from promptscan.classifier import Classifier
    from promptscan.scan import scan_text

    clf = Classifier.load(str(args.model), device="cpu")
    scanned_count = 0
    hit_count = 0
    now = int(time.time())

    for repo, path, sha, html_url, raw_url in pending:
        text = fetch_raw_text(raw_url, max_bytes=args.max_bytes)
        if text is None:
            continue
        decision: dict = {}
        findings = scan_text(text, clf, path=f"{repo}/{path}", decision=decision)
        score = float(decision.get("score", 0.0))
        is_hit = 1 if findings else 0
        conn.execute(
            "INSERT OR IGNORE INTO scanned_files "
            "(repo, path, sha, scanned_at, score, hit) VALUES (?, ?, ?, ?, ?, ?)",
            (repo, path, sha, now, score, is_hit),
        )
        for f in findings:
            conn.execute(
                "INSERT INTO findings "
                "(repo, path, sha, html_url, kind, score, line, "
                "message, snippet, raw_text, found_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    repo,
                    path,
                    sha,
                    html_url,
                    f.kind,
                    f.score,
                    f.line,
                    f.message,
                    f.snippet,
                    text,
                    now,
                ),
            )
        conn.commit()
        scanned_count += 1
        hit_count += is_hit
        if args.delay > 0:
            time.sleep(args.delay)

    print(
        f"Query {query!r} page {page}: scanned {scanned_count} files, "
        f"found {hit_count} files with hits (db: {args.db})."
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--max-files", type=int, default=30)
    p.add_argument("--max-bytes", type=int, default=100_000)
    p.add_argument("--max-load", type=float, default=6.0)
    p.add_argument("--delay", type=float, default=0.5)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--label", nargs=2, metavar=("ID", "fp|tp"))
    p.add_argument(
        "--export-parquet",
        nargs="?",
        const=DEFAULT_EXPORT,
        type=Path,
        default=None,
    )
    return run_scan(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
