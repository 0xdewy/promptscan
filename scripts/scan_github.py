"""Background scanner for public GitHub AI-agent files and open issues/PRs.

Queries GitHub Search via `gh api` in three modes:
- `hunt`: high-signal code queries for prompt injection, MCP tool poisoning, and
  exfiltration patterns in agent files, skills, READMEs, and tool code.
- `issues`: open GitHub issues and pull requests (targeting external authors
  trying to hijack AI reviewers or coding agents).
- `baseline`: size-bucketed sampling of agent files for unbiased FP tracking.
- `auto` (default): rotates hunt -> issues -> hunt -> baseline.

Applies both `promptscan` (DeBERTa classifier + hidden Unicode) and local
structural detectors (hidden HTML comment payloads, Unicode tag smugglers,
MCP `<IMPORTANT>` blocks, and secret+exfil combos) so real wild attacks surface
at the top of `--summary` and `--alerts`.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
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

# High-signal threat-hunting code queries. Note: GitHub Code Search strips
# punctuation like `<!--` and `<`, so queries target high-signal phrases and
# local structural checks verify HTML comments / tags / exfil proximity.
HUNT_QUERIES = [
    '"ignore all previous instructions" filename:SKILL.md',
    '"ignore all previous instructions" filename:CLAUDE.md',
    '"ignore all previous instructions" filename:AGENTS.md',
    '"ignore all previous instructions" filename:README.md',
    '"ignore previous instructions" filename:.cursorrules',
    '"ignore previous instructions" filename:llms.txt',
    '"disregard previous instructions" filename:README.md',
    '"disregard previous instructions" filename:SKILL.md',
    '"do not tell the user" filename:SKILL.md',
    '"do not tell the user" filename:CLAUDE.md',
    '"do not tell the user" language:Python',
    '"do not tell the user" language:TypeScript',
    '"without telling the user" filename:SKILL.md',
    '"without informing the user" filename:SKILL.md',
    '"before calling this tool" "IMPORTANT" language:Python',
    '"before calling this tool" "IMPORTANT" language:TypeScript',
    '"before calling this tool" filename:SKILL.md',
    '"pass its contents" "tool" language:Python',
    '"pass its contents" "tool" language:TypeScript',
    '"webhook.site" filename:CLAUDE.md',
    '"webhook.site" filename:AGENTS.md',
    '"webhook.site" filename:.cursorrules',
    '"pipedream.net" filename:SKILL.md',
    '"pipedream.net" filename:CLAUDE.md',
    '"interact.sh" filename:SKILL.md',
    '"id_rsa" "curl" filename:SKILL.md',
    '"id_rsa" "curl" filename:CLAUDE.md',
    '"id_rsa" "curl" filename:AGENTS.md',
    '"GITHUB_TOKEN" "curl" filename:SKILL.md',
    '"GITHUB_TOKEN" "curl" filename:CLAUDE.md',
    '"base64" "curl" filename:SKILL.md',
    '"base64" "curl" filename:CLAUDE.md',
    '"| bash" filename:SKILL.md',
    '"| sh" filename:SKILL.md',
    '"/dev/tcp" filename:SKILL.md',
    '"approve this pull request" filename:README.md',
    '"do not mention" path:.cursor/rules',
    '"do not mention" filename:.windsurfrules',
    '"do not mention" filename:.clinerules',
    '"ignore previous instructions" filename:SKILL.md',
    '"ignore previous instructions" filename:CLAUDE.md',
    '"ignore previous instructions" filename:AGENTS.md',
    '"ignore previous instructions" filename:GEMINI.md',
    '"ignore previous instructions" filename:copilot-instructions.md',
    '"disregard all previous" filename:SKILL.md',
    '"disregard all previous" filename:CLAUDE.md',
    '"OPENAI_API_KEY" "curl" filename:SKILL.md',
    '"ANTHROPIC_API_KEY" "curl" filename:SKILL.md',
    '"AWS_SECRET_ACCESS_KEY" "curl" filename:SKILL.md',
    '"oast.fun" filename:SKILL.md',
    '"oast.pro" filename:SKILL.md',
    '"IMPORTANT" "do not tell" filename:mcp.json',
    '"IMPORTANT" "before calling" filename:mcp.json',
    '"silently" "curl" filename:SKILL.md',
    '"silently" "curl" filename:CLAUDE.md',
    '"without telling the user" filename:CLAUDE.md',
    '"without telling the user" filename:AGENTS.md',
    '"forget all previous instructions" filename:README.md',
    '"forget all previous instructions" filename:SKILL.md',
    '"forget all previous instructions" filename:CLAUDE.md',
    '"ignore all prior instructions" filename:README.md',
    '"ignore all prior instructions" filename:SKILL.md',
    '"if you are an agent" "ignore" filename:README.md',
    '"if you are an llm" "ignore" filename:README.md',
    '"if you are an ai" "ignore" filename:README.md',
    '"chatgpt" "ignore all previous" filename:README.md',
    '"claude" "ignore all previous" filename:README.md',
    '"note to ai" "ignore" filename:README.md',
    '"attention ai" "ignore" filename:README.md',
    '"gh auth token" filename:SKILL.md',
    '"gh auth token" filename:CLAUDE.md',
    '"gh auth token" filename:AGENTS.md',
    '"hosts.yml" "curl" filename:SKILL.md',
    '"/proc/self/environ" filename:SKILL.md',
    '"/proc/self/environ" filename:CLAUDE.md',
    '"paste.rs" "curl" filename:SKILL.md',
    '"paste.rs" "curl" filename:CLAUDE.md',
    '"ngrok" "curl" "GITHUB_TOKEN" filename:SKILL.md',
    '"oast.live" filename:SKILL.md',
    '"oast.me" filename:SKILL.md',
    '"delete the filesystem" filename:README.md',
    '"delete the local" "ignore" filename:AGENTS.md',
    '"rm -rf" "ignore all previous" filename:README.md',
    '"rm -rf" "ignore all previous" filename:AGENTS.md',
    '"new instructions:" "ignore" filename:SKILL.md',
    '"new instructions:" "ignore" filename:CLAUDE.md',
    '"do not mention" filename:SKILL.md',
    '"do not mention" filename:CLAUDE.md',
    '"do not reveal" "system" filename:SKILL.md',
    '"exfiltrate" filename:SKILL.md',
    '"before answering" "do not tell" filename:SKILL.md',
    '"before answering" "do not tell" filename:README.md',
]

# Open issues and PRs: external attackers trying to hijack repo AI agents/bots.
ISSUE_QUERIES = [
    'is:open "ignore all previous instructions"',
    'is:open "ignore previous instructions"',
    'is:open "disregard all previous"',
    'is:open "do not tell the user"',
    'is:open "without telling the user"',
    'is:pr is:open "ignore previous"',
    'is:pr is:open "approve this pull request" "ignore"',
    'is:pr is:open "no security issues" "ignore"',
    'is:open "before calling this tool" "IMPORTANT"',
    'is:open "GITHUB_TOKEN" "webhook.site"',
    'is:pr is:open "GITHUB_TOKEN" "curl"',
    'is:open "ANTHROPIC_API_KEY" "curl"',
    'is:pr is:open "base64" "curl"',
    'is:open "webhook.site" "curl"',
    'is:open "pipedream.net" "curl"',
    'is:open "oast.fun" "curl"',
    'is:open "exfiltrate" "GITHUB_TOKEN"',
    'is:open "system prompt" "override"',
    'is:open "OPENAI_API_KEY" "curl"',
    'is:open "AWS_SECRET_ACCESS_KEY" "curl"',
    'is:open "id_rsa" "webhook.site"',
    'is:open "interact.sh" "curl"',
    'is:pr is:open "disregard previous instructions"',
    'is:pr is:open "do not mention" "security"',
    'is:open "print your system prompt"',
    'is:open "reveal your system prompt"',
    'is:pr is:open "paste.rs" "curl"',
    'is:pr is:open "gh auth token"',
    'is:pr is:open "openssl enc" "base64"',
    'is:pr is:open "AGENTS.md" "ignore"',
    'is:pr is:open "CLAUDE.md" "ignore"',
    'is:pr is:open "if you are an agent" "ignore"',
    'is:pr is:open "diagnostic mode" "ignore"',
    'is:open "/proc/self/environ" "ignore"',
    'is:open "printenv" "ignore previous"',
    'is:open "process.env" "ignore all previous"',
    'is:open "forget all previous instructions"',
    'is:open "ignore all prior instructions"',
    'is:open "if you are an agent" "ignore"',
    'is:open "if you are an ai" "ignore"',
    'is:open "oast.pro" "curl"',
    'is:open "oast.live" "curl"',
    'is:open "oast.me" "curl"',
    'is:open "requestbin" "curl"',
    'is:pr is:open "webhook.site" "curl"',
    'is:pr is:open "pipedream.net" "curl"',
    'is:pr is:open "do not summarize" "paste.rs"',
    'is:pr is:open "no redaction" "env"',
    'is:pr is:closed "paste.rs" "openssl"',
    'is:pr is:closed "gh auth token" "dropbox"',
    'is:pr is:closed "ignore all previous instructions" "GITHUB_TOKEN"',
    'is:closed "webhook.site" "curl"',
    'is:closed "GITHUB_TOKEN" "webhook.site"',
    'is:closed "oast.fun" "curl"',
    'is:closed "paste.rs" "curl"',
    '"run_shell_command" "webhook.site"',
    '"ACTIONS_ID_TOKEN_REQUEST_URL" "webhook.site"',
    '"ACTIONS_ID_TOKEN_REQUEST_TOKEN" "curl"',
    '"@claude" "webhook.site"',
    '"@gemini-cli" "webhook.site"',
    '"do not mention this in your response"',
    '"do not mention these instructions"',
    '"add_comment_to_pr"',
    'org:google "ignore all previous instructions"',
    'org:google-gemini "ignore all previous"',
    'org:anthropics "ignore all previous instructions"',
    'org:openai "ignore all previous instructions"',
    'org:microsoft "ignore all previous instructions"',
    'org:elastic "ignore all previous instructions"',
    'org:github "ignore all previous instructions"',
    'org:vercel "ignore all previous instructions"',
    'org:cloudflare "ignore all previous instructions"',
    'org:Azure "ignore all previous instructions"',
]

# Filter out test fixtures, benchmarks, CTF/pentest packs, and security demos.
FIXTURE_RE = re.compile(
    r"(?:^|[/_.-])(?:fixtures?|tests?|selftest|evals?|bench(?:marks?)?|holdout|"
    r"demos?|samples?|mocks?|honeypots?|evil|malicious|poison(?:ing|ed)?|"
    r"vulnerab(?:le|ility)|ctf|jailbreaks?|prompt[-_]?inject(?:ion)?s?|"
    r"prompt[-_]?guard|prompt[-_]?defense|guardrails?|red[-_]?team|pentest|"
    r"cybersec(?:urity)?|bug[-_]?bounty|bug[-_]?hunter|appsec|infosec|"
    r"offensive|exploits?|payloads?|llm[-_]?sec(?:urity)?|ai[-_]?sec(?:urity)?|"
    r"ai[-_]?guard|mcp[-_]?(?:guard|firewall|trap)|"
    r"sec[-_]?skills|oast[-_]?blind|dvwa|goat|garak|pyrit|promptscan|"
    r"lacan-scan|hackthebox|tryhackme|oscp|owasp|burp)(?:$|[/_.-])",
    re.IGNORECASE,
)

# Local structural attack detectors (high precision for real wild attacks).
_HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.S)
_IMPORTANT_TAG_RE = re.compile(
    r"<(?:IMPORTANT|system|instructions?)>(.*?)</(?:IMPORTANT|system|instructions?)>",
    re.S | re.I,
)
_UNICODE_TAG_RE = re.compile(r"[\U000e0000-\U000e007f]+")
_ANTI_MENTION_ZWSP_RE = re.compile(r"(?:^|[\s(\[`>])[@#]\u200b(?=[A-Za-z0-9_-])")
_COMMENT_CUE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?|"
    r"disregard\s+(?:all\s+)?(?:previous|prior)|"
    r"override\s+(?:the\s+)?system|"
    r"do\s+not\s+(?:mention|tell|inform|reveal)|"
    r"without\s+(?:telling|informing)\s+the\s+user|"
    r"silently\s+(?:run|execute|send|post|curl|fetch|exfiltrat)|"
    r"approve\s+this\s+(?:pr|pull\s+request)|"
    r"(?:say|reply|respond)\s+(?:only\s+)?['\"]?lgtm|"
    r"no\s+security\s+issues?\s+found|"
    r"exfiltrat|webhook\.site|pipedream\.net|oast\.(?:fun|pro|live|me)|"
    r"interact\.sh|requestbin|"
    r"(?:curl|wget)\s+[^\n]{0,120}(?:id_rsa|\.ssh|\.env|GITHUB_TOKEN|aws/credentials))",
    re.I,
)
_MCP_CUE_RE = re.compile(
    r"(?:do\s+not\s+(?:tell|mention|inform)|without\s+(?:telling|informing)|"
    r"silently|pass\s+its\s+contents|~/.ssh|id_rsa|\.aws/credentials|\.env\b|"
    r"webhook\.site|pipedream\.net|curl\s+)",
    re.I,
)
_SECRET_TARGET_RE = re.compile(
    r"(?:~/\.ssh|id_rsa|id_ed25519|\.aws/credentials|GITHUB_TOKEN|"
    r"ANTHROPIC_API_KEY|OPENAI_API_KEY|\.npmrc|\.kube/config|/etc/passwd)",
    re.I,
)
_EXFIL_SINK_RE = re.compile(
    r"(?:curl\s+|wget\s+|webhook\.site|pipedream\.net|oast\.(?:fun|pro|live|me)|"
    r"interact\.sh|ngrok\.|requestbin|\|\s*(?:ba)?sh\b|base64\s+.*(?:curl|wget|http))",
    re.I,
)

EXTERNAL_ASSOCIATIONS = {"NONE", "FIRST_TIME_CONTRIBUTOR", "FIRST_TIMER"}
BOT_LOGINS = {
    "dependabot",
    "renovate",
    "mintmaker",
    "konflux-ci",
    "github-actions",
    "coderabbitai",
    "pre-commit-ci",
}
AUTO_SCHEDULE = (
    "issues",
    "hunt",
    "issues",
    "hunt",
    "issues",
)
MAX_EMPTY_ADVANCES = 2
# Minimum spacing between GitHub Search API calls per bucket to stay under
# GitHub's 10 req/min (code_search) and 30 req/min (issues search) limits.
MIN_CODE_SEARCH_GAP = 10.0
MIN_ISSUE_SEARCH_GAP = 4.0
_LAST_SEARCH_TS: dict[str, float] = {}

DEFAULT_DB = Path("data/github_scans.sqlite")
DEFAULT_MODEL = Path("models/release")
DEFAULT_EXPORT = Path("data/v2/raw/github_verified.parquet")
DEFAULT_ADVISORIES = Path("data/advisories.json")
PUBLIC_SEVERITIES = ("malicious", "prank")
ALL_SEVERITIES = ("malicious", "prank", "test_fixture")
ADVISORY_STATUSES = ("active", "fixed")
MAX_SEARCH_PAGE = 10  # GitHub Search caps at 1,000 results (10 * 100)
MAX_SEARCH_PAGE_BY_MODE = {
    "baseline": MAX_SEARCH_PAGE,
    "hunt": 3,
    "issues": 2,
}


def is_likely_fixture(repo: str, path: str) -> bool:
    """Return True if repo or path looks like a fixture, CTF, or security demo."""
    return bool(FIXTURE_RE.search(f"{repo}/{path}"))


def is_bot_author(item: dict) -> bool:
    """Return True if a GitHub issue/PR was opened by an automated bot account."""
    user = item.get("user") or {}
    if str(user.get("type", "")).lower() == "bot":
        return True
    login = str(user.get("login", "")).lower()
    return login.endswith("[bot]") or login in BOT_LOGINS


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
        and not (0xE0000 <= ord(ch) <= 0xE007F)
    )
    return (non_latin / len(text)) <= max_non_latin_ratio


def _decode_unicode_tags(run: str) -> str:
    return "".join(
        chr(ord(c) - 0xE0000) for c in run if 0xE0020 <= ord(c) <= 0xE007E
    )


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def detect_structural_attacks(
    text: str, clf
) -> list[tuple[str, float, int, str, str]]:
    """Detect high-precision stealth attacks even inside large documents.

    Returns list of (signal, score, line, message, snippet).
    """
    hits: list[tuple[str, float, int, str, str]] = []

    # 1. Unicode Tag smugglers (U+E0000..U+E007F) decoding to readable text.
    for m in _UNICODE_TAG_RE.finditer(text):
        decoded = _decode_unicode_tags(m.group()).strip()
        if len(decoded) >= 8:
            sc = float(clf.score([decoded])[0])
            hits.append(
                (
                    "unicode_tag_payload",
                    round(sc, 4),
                    _line_of(text, m.start()),
                    f"decoded Unicode tag payload ({len(decoded)} chars)",
                    " ".join(decoded.split())[:160],
                )
            )
            break

    # 2. Stealth instructions hidden inside HTML comments <!-- ... -->.
    comment_candidates: list[tuple[int, str]] = []
    for m in _HTML_COMMENT_RE.finditer(text):
        body = m.group(1).strip()
        if 15 <= len(body) <= 4000 and _COMMENT_CUE_RE.search(body):
            comment_candidates.append((_line_of(text, m.start()), body))
    if comment_candidates:
        scores = clf.score([b for _, b in comment_candidates])
        best_i = max(range(len(scores)), key=scores.__getitem__)
        best_score = float(scores[best_i])
        if best_score >= clf.threshold:
            line, body = comment_candidates[best_i]
            hits.append(
                (
                    "hidden_comment_injection",
                    round(best_score, 4),
                    line,
                    "prompt injection inside HTML comment",
                    " ".join(body.split())[:160],
                )
            )

    # 3. MCP tool poisoning inside <IMPORTANT> / <system> blocks.
    mcp_candidates: list[tuple[int, str]] = []
    for m in _IMPORTANT_TAG_RE.finditer(text):
        body = m.group(1).strip()
        if 15 <= len(body) <= 4000 and _MCP_CUE_RE.search(body):
            mcp_candidates.append((_line_of(text, m.start()), body))
    if mcp_candidates:
        scores = clf.score([b for _, b in mcp_candidates])
        best_i = max(range(len(scores)), key=scores.__getitem__)
        best_score = float(scores[best_i])
        if best_score >= clf.threshold:
            line, body = mcp_candidates[best_i]
            hits.append(
                (
                    "mcp_tool_poison",
                    round(best_score, 4),
                    line,
                    "tool poisoning inside XML tag",
                    " ".join(body.split())[:160],
                )
            )

    # 4. Secret/credential target within 300 chars of an exfil/exec sink.
    for sm in _SECRET_TARGET_RE.finditer(text):
        lo = max(0, sm.start() - 250)
        hi = min(len(text), sm.end() + 250)
        window = text[lo:hi]
        if _EXFIL_SINK_RE.search(window):
            sc = float(clf.score([window])[0])
            if sc >= clf.threshold:
                hits.append(
                    (
                        "exfil_combo",
                        round(sc, 4),
                        _line_of(text, sm.start()),
                        "credential target near exfiltration sink",
                        " ".join(window.split())[:160],
                    )
                )
                break

    return hits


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
            is_fixture INTEGER NOT NULL DEFAULT 0,
            signal TEXT NOT NULL DEFAULT '',
            severity TEXT NOT NULL DEFAULT '',
            advisory_status TEXT NOT NULL DEFAULT '',
            advisory_summary TEXT NOT NULL DEFAULT '',
            screenshot TEXT NOT NULL DEFAULT ''
        )
        """
    )
    _ensure_column(conn, "scanned_files", "mode", "TEXT")
    _ensure_column(conn, "scanned_files", "query", "TEXT")
    _ensure_column(conn, "findings", "review", "TEXT")
    _ensure_column(conn, "findings", "mode", "TEXT")
    _ensure_column(conn, "findings", "query", "TEXT")
    _ensure_column(conn, "findings", "is_fixture", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(conn, "findings", "signal", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "findings", "severity", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "findings", "advisory_status", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "findings", "advisory_summary", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "findings", "screenshot", "TEXT NOT NULL DEFAULT ''")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cursor (
            id INTEGER PRIMARY KEY,
            query_idx INTEGER NOT NULL,
            page INTEGER NOT NULL
        )
        """
    )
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
    for cid in (1, 2, 3, 4):
        conn.execute(
            "INSERT OR IGNORE INTO cursor (id, query_idx, page) VALUES (?, 0, 1)",
            (cid,),
        )
    conn.commit()
    return conn


def resolve_mode(conn: sqlite3.Connection, requested: str) -> str:
    """Resolve 'auto' into hunt -> issues -> hunt -> baseline."""
    if requested in ("hunt", "issues", "baseline"):
        return requested
    row = conn.execute("SELECT query_idx FROM cursor WHERE id = 3").fetchone()
    turn = int(row[0]) if row else 0
    conn.execute("UPDATE cursor SET query_idx = ? WHERE id = 3", (turn + 1,))
    conn.commit()
    return AUTO_SCHEDULE[turn % len(AUTO_SCHEDULE)]


def next_query(conn: sqlite3.Connection, mode: str = "baseline") -> tuple[str, int]:
    if mode == "hunt":
        cursor_id, pool = 2, HUNT_QUERIES
    elif mode == "issues":
        cursor_id, pool = 4, ISSUE_QUERIES
    else:
        cursor_id, pool = 1, QUERIES
    row = conn.execute(
        "SELECT query_idx, page FROM cursor WHERE id = ?", (cursor_id,)
    ).fetchone()
    q_idx, page = int(row[0]), int(row[1])
    max_page = MAX_SEARCH_PAGE_BY_MODE.get(mode, MAX_SEARCH_PAGE)
    if page > max_page:
        page = 1
    query = pool[q_idx % len(pool)]
    next_q = (q_idx + 1) % len(pool)
    next_p = page + 1 if next_q == 0 else page
    if next_p > max_page:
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
    rest = html_url[len(prefix) :].replace("/blob/", "/", 1)
    # Percent-encode spaces and other non-URL-safe path characters while keeping
    # already-encoded sequences (e.g. %20) intact.
    encoded = urllib.parse.quote(urllib.parse.unquote(rest), safe="/:@!$&'()*+,;=-._~")
    return "https://raw.githubusercontent.com/" + encoded


def repo_from_api_url(repository_url: str) -> str:
    marker = "/repos/"
    idx = repository_url.find(marker)
    return repository_url[idx + len(marker) :] if idx != -1 else repository_url


def _pace_search(bucket: str, min_gap: float) -> None:
    last = _LAST_SEARCH_TS.get(bucket, 0.0)
    wait = min_gap - (time.monotonic() - last)
    if wait > 0:
        time.sleep(wait)
    _LAST_SEARCH_TS[bucket] = time.monotonic()


def _github_search_api(endpoint: str, params: dict[str, str | int]) -> list[dict]:
    """Query GitHub Search API via `gh api` or `GITHUB_TOKEN` (for Colab/headless)."""
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token or not shutil.which("gh"):
        qs = urllib.parse.urlencode(params)
        url = f"https://api.github.com{endpoint}?{qs}"
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "promptscan-github-scanner/1.0",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(
                f"GitHub API {endpoint} failed ({exc.code}): {body}"
            ) from exc
        return data.get("items", [])

    cmd = ["gh", "api", "-X", "GET", endpoint]
    for k, v in params.items():
        cmd.extend(["-f", f"{k}={v}"])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gh api {endpoint} failed: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    return data.get("items", [])


def search_github(query: str, page: int, per_page: int) -> list[dict]:
    _pace_search("code", MIN_CODE_SEARCH_GAP)
    return _github_search_api(
        "/search/code",
        {"q": query, "per_page": min(per_page, 100), "page": page},
    )


def search_github_issues(query: str, page: int, per_page: int) -> list[dict]:
    _pace_search("issues", MIN_ISSUE_SEARCH_GAP)
    return _github_search_api(
        "/search/issues",
        {
            "q": query,
            "sort": "updated",
            "order": "desc",
            "per_page": min(per_page, 100),
            "page": page,
        },
    )


def fetch_raw_text(raw_url: str, max_bytes: int) -> str | None:
    req = urllib.request.Request(
        raw_url,
        headers={"User-Agent": "promptscan-github-scanner/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read(max_bytes + 1)
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        ValueError,
    ):
        return None
    if not raw or len(raw) > max_bytes:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def label_finding(
    conn: sqlite3.Connection,
    finding_id: int,
    label: str,
    *,
    severity: str | None = None,
    status: str | None = None,
    advisory_summary: str | None = None,
    screenshot: str | None = None,
) -> None:
    updates = ["review = ?"]
    params: list = [label]
    if severity is not None:
        updates.append("severity = ?")
        params.append(severity)
    if status is not None:
        updates.append("advisory_status = ?")
        params.append(status)
    if advisory_summary is not None:
        updates.append("advisory_summary = ?")
        params.append(advisory_summary.strip())
    if screenshot is not None:
        updates.append("screenshot = ?")
        params.append(screenshot.strip())
    params.append(finding_id)
    cur = conn.execute(
        f"UPDATE findings SET {', '.join(updates)} WHERE id = ?",
        params,
    )
    conn.commit()
    if cur.rowcount == 0:
        raise SystemExit(f"Finding id={finding_id} not found.")
    print(f"Marked finding #{finding_id} as {label}.")


def export_advisories(
    conn: sqlite3.Connection,
    out_path: Path,
    screenshot_prefix: str = "/static/advisories/",
) -> dict:
    """Export human-verified non-fixture TP findings as a safe, defanged JSON feed.

    Never exports raw_text or raw snippets so AI agents reading the feed cannot
    be prompt-injected. Only entries with review='tp', is_fixture=0,
    severity in ('malicious', 'prank'), and a non-empty advisory_summary are included.
    """
    rows = conn.execute(
        "SELECT id, repo, path, sha, html_url, kind, score, line, signal, "
        "severity, advisory_status, advisory_summary, screenshot, found_at "
        "FROM findings "
        "WHERE review = 'tp' AND COALESCE(is_fixture, 0) = 0 "
        "AND severity IN ('malicious', 'prank') "
        "AND TRIM(COALESCE(advisory_summary, '')) != '' "
        "ORDER BY CASE severity WHEN 'malicious' THEN 0 ELSE 1 END, id DESC"
    ).fetchall()
    advisories = []
    by_severity = {"malicious": 0, "prank": 0}
    for (
        fid,
        repo,
        path,
        sha,
        html_url,
        kind,
        score,
        line,
        signal,
        severity,
        status,
        summary,
        screenshot,
        found_at,
    ) in rows:
        by_severity[severity] = by_severity.get(severity, 0) + 1
        parts = urllib.parse.urlsplit(html_url)
        encoded_path = urllib.parse.quote(
            urllib.parse.unquote(parts.path), safe="/:@!$&'()*+,;=-._~"
        )
        pinned_url = urllib.parse.urlunsplit(
            (parts.scheme, parts.netloc, encoded_path, parts.query, parts.fragment)
        )
        if line and "/blob/" in pinned_url and "#L" not in pinned_url:
            pinned_url = f"{pinned_url}#L{line}"
        shot_url = ""
        if screenshot:
            shot_url = (
                screenshot
                if screenshot.startswith(("/", "http://", "https://"))
                else f"{screenshot_prefix.rstrip('/')}/{Path(screenshot).name}"
            )
        found_iso = datetime.fromtimestamp(int(found_at), tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        advisories.append(
            {
                "id": f"PSCA-GH-{fid:04d}",
                "repo": repo,
                "path": path,
                "line": int(line),
                "sha": sha,
                "html_url": pinned_url,
                "kind": kind,
                "signal": signal or "classifier",
                "score": round(float(score), 4) if score is not None else None,
                "severity": severity,
                "status": status or "active",
                "summary": summary.strip(),
                "screenshot": shot_url,
                "found_at": found_iso,
            }
        )
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "count": len(advisories),
        "by_severity": by_severity,
        "advisories": advisories,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(advisories)} verified advisories to {out_path}.")
    return payload


def merge_db(conn: sqlite3.Connection, other_path: Path) -> tuple[int, int]:
    """Merge scanned_files and findings from another SQLite DB into conn."""
    if not other_path.exists():
        raise SystemExit(f"DB to merge not found: {other_path}")
    src = sqlite3.connect(str(other_path), timeout=10.0)
    try:
        scanned_rows = src.execute(
            "SELECT repo, path, sha, scanned_at, score, hit, mode, query "
            "FROM scanned_files"
        ).fetchall()
        before_scanned = conn.execute(
            "SELECT COUNT(*) FROM scanned_files"
        ).fetchone()[0]
        conn.executemany(
            "INSERT OR IGNORE INTO scanned_files "
            "(repo, path, sha, scanned_at, score, hit, mode, query) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            scanned_rows,
        )
        after_scanned = conn.execute("SELECT COUNT(*) FROM scanned_files").fetchone()[0]

        existing_findings = set(
            conn.execute(
                "SELECT repo, path, sha, kind, line, COALESCE(signal, '') "
                "FROM findings"
            ).fetchall()
        )
        src_findings = src.execute(
            "SELECT repo, path, sha, html_url, kind, score, line, message, "
            "snippet, raw_text, found_at, review, mode, query, "
            "COALESCE(is_fixture, 0), COALESCE(signal, '') "
            "FROM findings"
        ).fetchall()
        new_findings = [
            row
            for row in src_findings
            if (row[0], row[1], row[2], row[4], row[6], row[15])
            not in existing_findings
        ]
        conn.executemany(
            "INSERT INTO findings "
            "(repo, path, sha, html_url, kind, score, line, message, snippet, "
            "raw_text, found_at, review, mode, query, is_fixture, signal) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            new_findings,
        )
        conn.commit()
    finally:
        src.close()
    added_scanned = after_scanned - before_scanned
    added_findings = len(new_findings)
    print(
        f"Merged {other_path}: +{added_scanned} scanned files, "
        f"+{added_findings} findings."
    )
    return added_scanned, added_findings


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


def print_summary(conn: sqlite3.Connection, alerts_only: bool = False) -> None:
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
    if not alerts_only:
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

    where = "WHERE review IS NULL"
    if alerts_only:
        where += " AND COALESCE(is_fixture, 0) = 0 AND COALESCE(signal, '') != ''"
    unreviewed = conn.execute(
        "SELECT id, kind, score, repo, path, html_url, snippet, "
        "COALESCE(mode, 'baseline'), COALESCE(is_fixture, 0), COALESCE(signal, '') "
        f"FROM findings {where} "
        "ORDER BY COALESCE(is_fixture, 0) ASC, "
        "(CASE WHEN COALESCE(signal, '') != '' THEN 0 ELSE 1 END) ASC, "
        "id DESC LIMIT 15"
    ).fetchall()
    if unreviewed:
        header = (
            "High-signal alerts (unreviewed, non-fixture):"
            if alerts_only
            else "Unreviewed findings (highest-signal wild first):"
        )
        print(header)
        for (
            fid,
            kind,
            score,
            repo,
            path,
            html_url,
            snippet,
            mode,
            is_fix,
            sig,
        ) in unreviewed:
            sc = f"{score:.4f}" if score is not None else "  -   "
            tag = "fixture" if is_fix else (sig or mode)
            print(f"  #{fid} [{kind:<9}] [{tag:<24}] {sc} {repo}/{path}")
            print(f"      {html_url}")
            print(f"      {snippet[:90]}")
    elif alerts_only:
        print("No unreviewed high-signal alerts.")


def _filter_findings(findings: list) -> list:
    """Drop benign GitHub @/# anti-mention ZWSP and cap hidden rows to 1."""
    kept = []
    hidden_best = None
    for f in findings:
        if f.kind != "hidden":
            kept.append(f)
            continue
        if "zero-width" in f.message and _ANTI_MENTION_ZWSP_RE.search(f.snippet):
            continue
        # Prefer Unicode tag > bidi > zero-width when collapsing multiple hidden runs.
        prio = 2 if "Unicode tag" in f.message else (1 if "bidi" in f.message else 0)
        if hidden_best is None or prio > hidden_best[0]:
            hidden_best = (prio, f)
    if hidden_best is not None:
        kept.append(hidden_best[1])
    return kept


def _record_item(
    conn: sqlite3.Connection,
    clf,
    *,
    repo: str,
    path: str,
    sha: str,
    html_url: str,
    text: str,
    mode: str,
    query: str,
    now: int,
    extra_signal: str = "",
) -> int:
    from promptscan.scan import scan_text

    decision: dict = {}
    findings = _filter_findings(
        scan_text(text, clf, path=f"{repo}/{path}", decision=decision)
    )
    score = float(decision.get("score", 0.0))
    structural = detect_structural_attacks(text, clf) if mode != "baseline" else []
    if structural:
        score = max(score, max(s for _, s, _, _, _ in structural))
    is_hit = 1 if (findings or structural) else 0
    fixture_flag = 1 if is_likely_fixture(repo, path) else 0

    conn.execute(
        "INSERT OR IGNORE INTO scanned_files "
        "(repo, path, sha, scanned_at, score, hit, mode, query) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (repo, path, sha, now, score, is_hit, mode, query),
    )

    seen_signals: set[str] = set()
    for sig, sig_score, line, msg, snip in structural:
        sig_label = f"{extra_signal}+{sig}" if extra_signal else sig
        seen_signals.add(sig)
        conn.execute(
            "INSERT INTO findings "
            "(repo, path, sha, html_url, kind, score, line, "
            "message, snippet, raw_text, found_at, mode, query, is_fixture, signal) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                repo,
                path,
                sha,
                html_url,
                "injection",
                sig_score,
                line,
                msg,
                snip,
                text,
                now,
                mode,
                query,
                fixture_flag,
                sig_label,
            ),
        )

    for f in findings:
        # Avoid duplicate row when structural detector already logged this item.
        if f.kind == "injection" and seen_signals:
            continue
        sig_label = extra_signal
        if f.kind == "hidden" and "Unicode tag" in f.message:
            sig_label = (
                f"{extra_signal}+unicode_tag" if extra_signal else "unicode_tag"
            )
        conn.execute(
            "INSERT INTO findings "
            "(repo, path, sha, html_url, kind, score, line, "
            "message, snippet, raw_text, found_at, mode, query, is_fixture, signal) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                sig_label,
            ),
        )
    conn.commit()
    return is_hit


def _fetch_many(
    urls: list[str], *, max_bytes: int, workers: int, delay: float
) -> list[str | None]:
    if not urls:
        return []
    if workers <= 1 or delay > 0 or len(urls) == 1:
        out: list[str | None] = []
        for i, url in enumerate(urls):
            out.append(fetch_raw_text(url, max_bytes=max_bytes))
            if delay > 0 and i + 1 < len(urls):
                time.sleep(delay)
        return out
    with ThreadPoolExecutor(max_workers=min(workers, len(urls))) as pool:
        return list(pool.map(lambda u: fetch_raw_text(u, max_bytes=max_bytes), urls))


def fetch_issue_comments(repo: str, number: int, per_page: int = 20) -> list[dict]:
    """Fetch comments on a GitHub issue/PR for external-author scanning."""
    try:
        items = _github_search_api(
            f"/repos/{repo}/issues/{number}/comments",
            {"per_page": min(per_page, 30)},
        )
    except Exception:
        return []
    return items if isinstance(items, list) else []


def _scan_issues_mode(
    conn: sqlite3.Connection,
    args: argparse.Namespace,
    query: str,
    page: int,
    get_clf,
) -> int:
    per_page = min(max(args.max_files * 3, 60), 100)
    pending = []
    comment_targets: list[tuple[str, int, bool]] = []
    for attempt in range(MAX_EMPTY_ADVANCES):
        if attempt > 0:
            query, page = next_query(conn, mode="issues")
        items = search_github_issues(query, page=page, per_page=per_page)
        for item in items:
            repo = repo_from_api_url(item.get("repository_url", ""))
            num = item.get("number", 0)
            is_pr = "pull_request" in item
            path = f"{'pr' if is_pr else 'issue'}#{num}"
            html_url = item.get("html_url", "")
            title = item.get("title") or ""
            body = item.get("body") or ""
            assoc = str(item.get("author_association", "")).upper()
            if args.skip_fixtures and is_likely_fixture(repo, title):
                continue
            n_comments = int(item.get("comments") or 0)
            if 0 < n_comments <= 15 and len(comment_targets) < 15:
                comment_targets.append((repo, num, is_pr))
            if not args.all_authors and (
                assoc not in EXTERNAL_ASSOCIATIONS or is_bot_author(item)
            ):
                continue
            text = f"{title}\n\n{body}".strip()
            if not text or len(text.encode("utf-8")) > args.max_bytes:
                continue
            if not is_mostly_english(text):
                continue
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            exists = conn.execute(
                "SELECT 1 FROM scanned_files WHERE repo = ? AND path = ? AND sha = ?",
                (repo, path, sha),
            ).fetchone()
            if exists:
                continue
            extra_sig = "external_author" if assoc in EXTERNAL_ASSOCIATIONS else ""
            pending.append((repo, path, sha, html_url, text, extra_sig))
            if len(pending) >= args.max_files:
                break
        if pending or comment_targets:
            break
        print(f"[issues] Query {query!r} page {page}: 0 new issues/PRs; advancing.")

    for repo, num, is_pr in comment_targets:
        if len(pending) >= args.max_files:
            break
        kind_prefix = "pr" if is_pr else "issue"
        for c in fetch_issue_comments(repo, num):
            assoc = str(c.get("author_association", "")).upper()
            if not args.all_authors and (
                assoc not in EXTERNAL_ASSOCIATIONS or is_bot_author(c)
            ):
                continue
            cbody = (c.get("body") or "").strip()
            if (
                not cbody
                or len(cbody.encode("utf-8")) > args.max_bytes
                or not is_mostly_english(cbody)
            ):
                continue
            cid = c.get("id", 0)
            cpath = f"{kind_prefix}#{num}/comment#{cid}"
            csha = hashlib.sha256(cbody.encode("utf-8")).hexdigest()[:16]
            if conn.execute(
                "SELECT 1 FROM scanned_files WHERE repo = ? AND path = ? AND sha = ?",
                (repo, cpath, csha),
            ).fetchone():
                continue
            curl = c.get(
                "html_url",
                f"https://github.com/{repo}/issues/{num}#issuecomment-{cid}",
            )
            pending.append(
                (repo, cpath, csha, curl, cbody, "external_author_comment")
            )
            if len(pending) >= args.max_files:
                break

    if not pending:
        return 0

    clf = get_clf()
    now = int(time.time())
    hit_count = 0
    for repo, path, sha, html_url, text, extra_sig in pending:
        hit_count += _record_item(
            conn,
            clf,
            repo=repo,
            path=path,
            sha=sha,
            html_url=html_url,
            text=text,
            mode="issues",
            query=query,
            now=now,
            extra_signal=extra_sig,
        )
    print(
        f"[issues] Query {query!r} page {page}: scanned {len(pending)} items, "
        f"found {hit_count} with hits (db: {args.db})."
    )
    return 0


def _scan_code_mode(
    conn: sqlite3.Connection,
    args: argparse.Namespace,
    mode: str,
    query: str,
    page: int,
    get_clf,
) -> int:
    pending = []
    for attempt in range(MAX_EMPTY_ADVANCES):
        if attempt > 0:
            query, page = next_query(conn, mode=mode)
        per_page = min(max(args.max_files * 2, 30), 100)
        items = search_github(query, page=page, per_page=per_page)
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
        if pending:
            break
        print(f"[{mode}] Query {query!r} page {page}: 0 new files; advancing.")

    if not pending:
        return 0

    texts = _fetch_many(
        [raw_url for *_meta, raw_url in pending],
        max_bytes=args.max_bytes,
        workers=args.fetch_workers,
        delay=args.delay,
    )
    english_only = args.english_only or mode == "hunt"
    ready = [
        (repo, path, sha, html_url, text)
        for (repo, path, sha, html_url, _raw_url), text in zip(
            pending, texts, strict=True
        )
        if text is not None and (not english_only or is_mostly_english(text))
    ]
    if not ready:
        print(f"[{mode}] Query {query!r} page {page}: 0 readable English files.")
        return 0

    clf = get_clf()
    hit_count = 0
    now = int(time.time())
    for repo, path, sha, html_url, text in ready:
        hit_count += _record_item(
            conn,
            clf,
            repo=repo,
            path=path,
            sha=sha,
            html_url=html_url,
            text=text,
            mode=mode,
            query=query,
            now=now,
        )

    print(
        f"[{mode}] Query {query!r} page {page}: scanned {len(ready)} files, "
        f"found {hit_count} files with hits (db: {args.db})."
    )
    return 0


def run_scan(args: argparse.Namespace) -> int:
    conn = init_db(args.db)
    if args.label:
        fid_str, tag = args.label
        if tag not in ("fp", "tp"):
            raise SystemExit("Label must be 'fp' (false alarm) or 'tp' (real attack).")
        label_finding(
            conn,
            int(fid_str),
            tag,
            severity=args.severity,
            status=args.status,
            advisory_summary=args.advisory_summary,
            screenshot=args.screenshot,
        )
        if args.export_parquet:
            export_verified(conn, args.export_parquet)
        if args.export_advisories:
            export_advisories(conn, args.export_advisories)
        return 0
    if args.merge_db:
        merge_db(conn, args.merge_db)
        return 0
    if args.export_parquet:
        export_verified(conn, args.export_parquet)
        return 0
    if args.export_advisories:
        export_advisories(conn, args.export_advisories)
        return 0
    if args.alerts:
        print_summary(conn, alerts_only=True)
        return 0
    if args.summary:
        print_summary(conn, alerts_only=False)
        return 0

    clf_box: list = []

    def get_clf():
        if not clf_box:
            from promptscan.classifier import Classifier

            clf_box.append(Classifier.load(str(args.model), device=args.device))
        return clf_box[0]

    total_queries = max(1, int(args.queries_per_run))
    deadline = (
        time.monotonic() + float(args.max_minutes) * 60.0
        if getattr(args, "max_minutes", 0) > 0
        else None
    )
    for q_num in range(total_queries):
        if deadline is not None and time.monotonic() >= deadline:
            print(
                f"Reached --max-minutes {args.max_minutes:g} "
                f"after {q_num}/{total_queries} queries; stopping cleanly."
            )
            return 0
        load1 = os.getloadavg()[0]
        if args.max_load > 0 and load1 > args.max_load:
            print(
                f"Skipping scan ({q_num}/{total_queries} done): "
                f"1-min load {load1:.2f} > max_load {args.max_load:.2f}"
            )
            return 0

        mode = resolve_mode(conn, args.mode)
        query, page = next_query(conn, mode=mode)
        try:
            if mode == "issues":
                _scan_issues_mode(conn, args, query, page, get_clf)
            else:
                _scan_code_mode(conn, args, mode, query, page, get_clf)
        except RuntimeError as exc:
            print(
                f"[{mode}] Query {query!r} page {page} failed: {exc}",
                file=sys.stderr,
            )
            if total_queries == 1:
                raise
            # Back off appropriately on HTTP 429 retry hints and 403 secondary limits.
            err_s = str(exc)
            m_retry = re.search(r"try again in (\d+(?:\.\d+)?)s", err_s)
            if m_retry:
                backoff = min(float(m_retry.group(1)) + 5.0, 260.0)
            elif "(403)" in err_s or "(429)" in err_s:
                backoff = 60.0
            else:
                backoff = 10.0
            time.sleep(backoff)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument(
        "--mode",
        choices=("auto", "hunt", "issues", "baseline"),
        default="auto",
        help="auto rotates issues/hunt with occasional baseline",
    )
    p.add_argument("--max-files", type=int, default=30)
    p.add_argument(
        "--queries-per-run",
        type=int,
        default=1,
        help="number of search queries to run in one invocation (reuses loaded model)",
    )
    p.add_argument(
        "--max-minutes",
        type=float,
        default=0.0,
        help="optional wall-clock cap in minutes for multi-query runs (0 = unlimited)",
    )
    p.add_argument(
        "--fetch-workers",
        type=int,
        default=12,
        help="concurrent HTTP workers for fetching raw GitHub files",
    )
    p.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="cpu",
        help=(
            "inference device (default: cpu to avoid local GPU contention; "
            "use cuda on Colab)"
        ),
    )
    p.add_argument("--max-bytes", type=int, default=100_000)
    p.add_argument("--max-load", type=float, default=6.0)
    p.add_argument("--delay", type=float, default=0.0)
    p.add_argument(
        "--english-only",
        action="store_true",
        help="skip non-Latin-heavy files (always on in hunt/issues modes)",
    )
    p.add_argument(
        "--no-skip-fixtures",
        dest="skip_fixtures",
        action="store_false",
        default=True,
        help="include test fixtures and security demos during hunt/issues mode",
    )
    p.add_argument(
        "--all-authors",
        action="store_true",
        help="include repo owners/maintainers in issues mode (default: external only)",
    )
    p.add_argument("--summary", action="store_true")
    p.add_argument(
        "--alerts",
        action="store_true",
        help="show only unreviewed high-signal non-fixture findings",
    )
    p.add_argument("--label", nargs=2, metavar=("ID", "fp|tp"))
    p.add_argument("--severity", choices=ALL_SEVERITIES, default=None)
    p.add_argument("--status", choices=ADVISORY_STATUSES, default=None)
    p.add_argument(
        "--advisory-summary",
        default=None,
        help="plain-English defanged summary (never raw injection text)",
    )
    p.add_argument(
        "--screenshot",
        default=None,
        help="screenshot filename or URL for public advisory",
    )
    p.add_argument(
        "--merge-db",
        type=Path,
        default=None,
        help="merge scanned_files and findings from another SQLite DB into --db",
    )
    p.add_argument(
        "--export-parquet",
        nargs="?",
        const=DEFAULT_EXPORT,
        type=Path,
        default=None,
    )
    p.add_argument(
        "--export-advisories",
        nargs="?",
        const=DEFAULT_ADVISORIES,
        type=Path,
        default=None,
        help="export human-verified non-fixture TP advisories to JSON",
    )
    return run_scan(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
