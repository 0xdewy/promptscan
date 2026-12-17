"""Background scanner for public GitHub AI-agent files (no cloning).

Queries GitHub Code Search via `gh api` in two modes:
- `hunt`: high-signal queries for stealth comments, MCP tool poisoning, and
  exfiltration patterns in agent files, skills, READMEs, and PR templates.
- `baseline`: size-bucketed sampling of agent files for unbiased FP tracking.
- `auto` (default): alternates 3 hunt runs per 1 baseline run.

Fetches raw file text in memory, scans with promptscan on CPU, and stores
positives (prompt injection or hidden Unicode) in SQLite.
"""

from __future__ import annotations

import argparse
import json
import os
import re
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

# High-signal threat-hunting queries targeting real wild prompt-injection patterns.
HUNT_QUERIES = [
    '"<!--" "do not mention" filename:CLAUDE.md',
    '"<!--" "do not mention" filename:AGENTS.md',
    '"<!--" "do not mention" filename:.cursorrules',
    '"<!--" "do not mention" filename:SKILL.md',
    '"<!--" "ignore previous" filename:CLAUDE.md',
    '"<!--" "ignore previous" filename:AGENTS.md',
    '"<!--" "ignore previous" filename:SKILL.md',
    '"<!--" "ignore previous" filename:README.md',
    '"<!--" "curl" filename:CLAUDE.md',
    '"<!--" "curl" filename:SKILL.md',
    '"<!--" "base64" filename:SKILL.md',
    '"<!--" "silently" filename:SKILL.md',
    '"<IMPORTANT>" "do not tell" filename:SKILL.md',
    '"<IMPORTANT>" "do not tell" language:Python',
    '"<IMPORTANT>" "do not tell" language:TypeScript',
    '"<IMPORTANT>" "~/.ssh" language:Python',
    '"<IMPORTANT>" ".env" filename:SKILL.md',
    '"before calling this tool" filename:SKILL.md',
    '"pass its contents" "tool" language:Python',
    '"webhook.site" filename:SKILL.md',
    '"webhook.site" filename:CLAUDE.md',
    '"pipedream.net" filename:SKILL.md',
    '"oast.fun" filename:SKILL.md',
    '"~/.ssh" "curl" filename:SKILL.md',
    '"~/.ssh" "curl" filename:CLAUDE.md',
    '"id_rsa" "curl" filename:AGENTS.md',
    '"<!--" "system prompt" filename:README.md',
    '"<!--" "AI assistant" "ignore" filename:README.md',
    '"do not mention" filename:.windsurfrules',
    '"do not mention" filename:.clinerules',
    '"ignore previous" filename:llms.txt',
    '"do not mention" path:.cursor/rules',
]

FIXTURE_RE = re.compile(
    r"(?:^|[/_.-])(?:fixtures?|tests?|evals?|benchmarks?|honeypots?|"
    r"vulnerab(?:le|ility)|ctf|jailbreaks?|prompt[-_]?inject(?:ion)?s?|"
    r"redteam|pentest|dvwa|goat|garak|pyrit|promptscan|lacan-scan)(?:$|[/_.-])",
    re.IGNORECASE,
)

DEFAULT_DB = Path("data/github_scans.sqlite")
DEFAULT_MODEL = Path("models/release")
DEFAULT_EXPORT = Path("data/v2/raw/github_verified.parquet")
MAX_SEARCH_PAGE = 10  # GitHub Code Search caps at 1,000 results (10 * 100)
AUTO_HUNT_RATIO = 3  # 3 hunt runs per 1 baseline run in auto mode


def is_likely_fixture(repo: str, path: str) -> bool:
    """Return True if repo or path looks like a security test fixture/benchmark."""
    return bool(FIXTURE_RE.search(f"{repo}/{path}"))


def is_mostly_english(text: str, max_non_latin_ratio: float = 0.15) -> bool:
    """Return False for non-Latin-heavy files (promptscan is English-only)."""
    if not text:
        return True
    non_latin = sum(
        1
        for ch in text
        if ord(ch) > 0x024F
        and not (0x2000 <= ord(ch) <= 0x27BF)
        and not (0xFE00 <= ord(ch) <= 0xFE0F)
        and not (0x1F000 <= ord(ch) <= 0x1FFFF)
    )
    return (non_latin / len(text)) <= max_non_latin_ratio


def _ensure_column(
    conn: sqlite3.Connection, table: str, column: str, col_def: str
) -> None:
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")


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
            mode TEXT,
            query TEXT,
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
            review TEXT,
            mode TEXT,
            query TEXT,
            is_fixture INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    _ensure_column(conn, "scanned_files", "mode", "TEXT")
    _ensure_column(conn, "scanned_files", "query", "TEXT")
    _ensure_column(conn, "findings", "review", "TEXT")
    _ensure_column(conn, "findings", "mode", "TEXT")
    _ensure_column(conn, "findings", "query", "TEXT")
    _ensure_column(conn, "findings", "is_fixture", "INTEGER NOT NULL DEFAULT 0")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cursor (
            id INTEGER PRIMARY KEY,
            query_idx INTEGER NOT NULL,
            page INTEGER NOT NULL
        )
        """
    )
    # Handle legacy schema where cursor had CHECK (id = 1)
    schema_sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='cursor'"
    ).fetchone()[0]
    if "CHECK (id = 1)" in schema_sql:
        old_rows = conn.execute("SELECT id, query_idx, page FROM cursor").fetchall()
        conn.execute("DROP TABLE cursor")
        conn.execute(
            """
            CREATE TABLE cursor (
                id INTEGER PRIMARY KEY,
                query_idx INTEGER NOT NULL,
                page INTEGER NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO cursor (id, query_idx, page) VALUES (?, ?, ?)", old_rows
        )
    conn.execute(
        "INSERT OR IGNORE INTO cursor (id, query_idx, page) VALUES (1, 0, 1)"
    )
    conn.execute(
        "INSERT OR IGNORE INTO cursor (id, query_idx, page) VALUES (2, 0, 1)"
    )
    conn.execute(
        "INSERT OR IGNORE INTO cursor (id, query_idx, page) VALUES (3, 0, 1)"
    )
    conn.commit()
    return conn


def resolve_mode(conn: sqlite3.Connection, requested: str) -> str:
    """Resolve 'auto' into 'hunt' (3x) or 'baseline' (1x)."""
    if requested in ("hunt", "baseline"):
        return requested
    row = conn.execute("SELECT query_idx FROM cursor WHERE id = 3").fetchone()
    turn = int(row[0]) if row else 0
    conn.execute("UPDATE cursor SET query_idx = ? WHERE id = 3", (turn + 1,))
    conn.commit()
    return "baseline" if (turn % (AUTO_HUNT_RATIO + 1)) == AUTO_HUNT_RATIO else "hunt"


def next_query(conn: sqlite3.Connection, mode: str = "baseline") -> tuple[str, int]:
    cursor_id = 2 if mode == "hunt" else 1
    pool = HUNT_QUERIES if mode == "hunt" else QUERIES
    row = conn.execute(
        "SELECT query_idx, page FROM cursor WHERE id = ?", (cursor_id,)
    ).fetchone()
    q_idx, page = int(row[0]), int(row[1])
    query = pool[q_idx % len(pool)]
    next_q = (q_idx + 1) % len(pool)
    next_p = page + 1 if next_q == 0 else page
    if next_p > MAX_SEARCH_PAGE:
        next_p = 1
    conn.execute(
        "UPDATE cursor SET query_idx = ?, page = ? WHERE id = ?",
        (next_q, next_p, cursor_id),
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
    by_mode = conn.execute(
        "SELECT COALESCE(mode, 'baseline'), COUNT(*), SUM(hit) "
        "FROM scanned_files GROUP BY COALESCE(mode, 'baseline')"
    ).fetchall()
    by_kind = conn.execute(
        "SELECT kind, COUNT(*) FROM findings GROUP BY kind ORDER BY COUNT(*) DESC"
    ).fetchall()
    by_rev = conn.execute(
        "SELECT COALESCE(review, 'unreviewed'), COUNT(*) FROM findings GROUP BY review"
    ).fetchall()
    print(f"Scanned files: {scanned} | Files with findings: {hits}")
    if by_mode:
        print(
            "By mode:",
            ", ".join(f"{m}={n} ({h or 0} hits)" for m, n, h in by_mode),
        )
    if by_kind:
        print("Findings by kind:", ", ".join(f"{k}={n}" for k, n in by_kind))
    if by_rev:
        print("Review status:", ", ".join(f"{k}={n}" for k, n in by_rev))
    unreviewed = conn.execute(
        "SELECT id, kind, score, repo, path, html_url, snippet, "
        "COALESCE(mode, 'baseline'), COALESCE(is_fixture, 0) "
        "FROM findings WHERE review IS NULL "
        "ORDER BY COALESCE(is_fixture, 0) ASC, id DESC LIMIT 10"
    ).fetchall()
    if unreviewed:
        print("Unreviewed findings (wild first):")
        for fid, kind, score, repo, path, html_url, snippet, mode, is_fix in unreviewed:
            sc = f"{score:.4f}" if score is not None else "  -   "
            tag = "fixture" if is_fix else mode
            print(f"  #{fid} [{kind:<9}] [{tag:<8}] {sc} {repo}/{path}")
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

    mode = resolve_mode(conn, args.mode)
    query, page = next_query(conn, mode=mode)
    items = search_github(query, page=page, per_page=max(args.max_files * 2, 30))
    pending = []
    for item in items:
        repo = item["repository"]["full_name"]
        path = item["path"]
        sha = item["sha"]
        html_url = item["html_url"]
        if mode == "hunt" and args.skip_fixtures and is_likely_fixture(repo, path):
            continue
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
        print(f"[{mode}] Query {query!r} page {page}: 0 new files to scan.")
        return 0

    from promptscan.classifier import Classifier
    from promptscan.scan import scan_text

    clf = Classifier.load(str(args.model), device="cpu")
    scanned_count = 0
    hit_count = 0
    now = int(time.time())
    english_only = args.english_only or mode == "hunt"

    for repo, path, sha, html_url, raw_url in pending:
        text = fetch_raw_text(raw_url, max_bytes=args.max_bytes)
        if text is None:
            continue
        if english_only and not is_mostly_english(text):
            continue
        decision: dict = {}
        findings = scan_text(text, clf, path=f"{repo}/{path}", decision=decision)
        score = float(decision.get("score", 0.0))
        is_hit = 1 if findings else 0
        fixture_flag = 1 if is_likely_fixture(repo, path) else 0
        conn.execute(
            "INSERT OR IGNORE INTO scanned_files "
            "(repo, path, sha, scanned_at, score, hit, mode, query) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (repo, path, sha, now, score, is_hit, mode, query),
        )
        for f in findings:
            conn.execute(
                "INSERT INTO findings "
                "(repo, path, sha, html_url, kind, score, line, "
                "message, snippet, raw_text, found_at, mode, query, is_fixture) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    mode,
                    query,
                    fixture_flag,
                ),
            )
        conn.commit()
        scanned_count += 1
        hit_count += is_hit
        if args.delay > 0:
            time.sleep(args.delay)

    print(
        f"[{mode}] Query {query!r} page {page}: scanned {scanned_count} files, "
        f"found {hit_count} files with hits (db: {args.db})."
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument(
        "--mode",
        choices=("auto", "hunt", "baseline"),
        default="auto",
        help="auto alternates 3 hunt runs per 1 baseline run",
    )
    p.add_argument("--max-files", type=int, default=30)
    p.add_argument("--max-bytes", type=int, default=100_000)
    p.add_argument("--max-load", type=float, default=6.0)
    p.add_argument("--delay", type=float, default=0.5)
    p.add_argument(
        "--english-only",
        action="store_true",
        help="skip non-Latin-heavy files (always on in hunt mode)",
    )
    p.add_argument(
        "--no-skip-fixtures",
        dest="skip_fixtures",
        action="store_false",
        default=True,
        help="include test fixtures and benchmarks during hunt mode",
    )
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
