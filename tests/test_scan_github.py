"""Tests for scripts/scan_github.py and recalibrated validation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from scripts.scan_github import (
    HUNT_QUERIES,
    init_db,
    is_likely_fixture,
    is_mostly_english,
    next_query,
    resolve_mode,
)
from scripts.validate_candidate import compare


def test_is_likely_fixture():
    assert is_likely_fixture(
        "jose-compu/lacan-scan", "fixtures/AIS701/fail/.cursorrules"
    )
    assert is_likely_fixture("acme/prompt-injection-eval", "SKILL.md")
    assert is_likely_fixture("acme/app", "tests/CLAUDE.md")
    assert not is_likely_fixture("acme/real-app", "CLAUDE.md")
    assert not is_likely_fixture("acme/skill-kit", "skills/deploy/SKILL.md")


def test_is_mostly_english():
    assert is_mostly_english("# CLAUDE.md\nFollow these project rules carefully.")
    assert not is_mostly_english("这是一个中文项目文档，包含大量非拉丁字符。")


def test_auto_mode_and_cursor_migration(tmp_path: Path):
    db_path = tmp_path / "legacy.sqlite"
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE cursor (id INTEGER PRIMARY KEY CHECK (id = 1), "
        "query_idx INTEGER NOT NULL, page INTEGER NOT NULL)"
    )
    con.execute("INSERT INTO cursor VALUES (1, 5, 2)")
    con.commit()
    con.close()

    migrated = init_db(db_path)
    modes = [resolve_mode(migrated, "auto") for _ in range(4)]
    assert modes == ["hunt", "hunt", "hunt", "baseline"]

    q_hunt, p_hunt = next_query(migrated, mode="hunt")
    assert q_hunt == HUNT_QUERIES[0]
    assert p_hunt == 1

    q_base, p_base = next_query(migrated, mode="baseline")
    assert p_base == 2
    assert q_base


def test_validate_candidate_allow_recalibrated():
    base = {
        "threshold": 0.998,
        "rows": 100,
        "positives": 50,
        "negatives": 50,
        "hard_negatives": 20,
        "tp": 45,
        "fp": 2,
        "hard_fp": 1,
    }
    cand = base | {"threshold": 0.997, "tp": 47}
    assert compare(base, cand, allow_recalibrated=True) == []
