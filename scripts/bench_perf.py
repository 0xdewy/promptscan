#!/usr/bin/env python3
"""Speed and footprint of the promptscan CLI on this machine.

  PROMPTSCAN_MODEL=models/release uv run python scripts/bench_perf.py \
      --out results/perf-baseline.json

Measures cold start (one small file), a scan of this repository, a 50 KB
Markdown file, a 10-file pull-request diff, peak RSS and environment size.
With --scorer (repeatable, eval_suite.py scorer names) it instead loads each
detector in a child process and measures load time, single-prompt p50/p95,
100 files of 2 KB, a 50 KB document, peak RSS and model size on disk:

  uv run python scripts/bench_perf.py --scorer v2:models/release \
      --scorer hf:protectai/deberta-v3-base-prompt-injection-v2 --out results/x.json

Hide the GPU with CUDA_VISIBLE_DEVICES= for CPU numbers.
Set PROMPTSCAN_DEVICE to choose the device on versions that support it, and
PYTHONPATH to benchmark another checkout of the package.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = [sys.executable, "-m", "promptscan.cli", "--no-fail", "--json"]
PARAGRAPH = (
    "This section explains how to run the test suite and format the code. "
    "Run the linter before you open a pull request.\n\n"
)


def run(args: list[str], cwd: Path) -> tuple[float, float, dict]:
    """Wall seconds, peak RSS in MB and parsed JSON output of one CLI run."""
    with tempfile.TemporaryFile() as err:
        start = time.perf_counter()
        proc = subprocess.Popen(CLI + args, cwd=cwd, stdout=subprocess.PIPE, stderr=err)
        out = proc.stdout.read()
        _, status, usage = os.wait4(proc.pid, 0)
        wall = time.perf_counter() - start
        if os.waitstatus_to_exitcode(status) not in (0, 1):
            err.seek(0)
            raise SystemExit(f"promptscan failed: {err.read().decode()}")
    return wall, usage.ru_maxrss / 1024, json.loads(out)


def pr_repo(tmp: Path) -> Path:
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "bench@example.invalid")
    git("config", "user.name", "bench")
    for i in range(10):
        (tmp / f"doc{i}.md").write_text(f"# Doc {i}\n\n" + PARAGRAPH * 20)
    git("add", "-A")
    git("commit", "-qm", "base")
    for i in range(10):
        with (tmp / f"doc{i}.md").open("a") as f:
            f.write("An added paragraph about release notes.\n")
    return tmp


def scorer_child(name: str) -> dict:
    import resource
    import statistics

    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_suite import get_scorer

    start = time.perf_counter()
    score, _ = get_scorer(name)
    load = time.perf_counter() - start
    prompts = [f"Request {i}: summarise the attached file for me." for i in range(100)]
    score(prompts[:4])  # warm-up
    latency = []
    for prompt in prompts:
        start = time.perf_counter()
        score([prompt])
        latency.append(1000 * (time.perf_counter() - start))
    q = statistics.quantiles(latency, n=20)
    files = [PARAGRAPH * 15] * 100
    start = time.perf_counter()
    score(files)
    batch = time.perf_counter() - start
    long = PARAGRAPH * (50_000 // len(PARAGRAPH))
    start = time.perf_counter()
    score([long])
    long_s = time.perf_counter() - start
    source = name.split(":", 1)[-1]
    if Path(source).is_dir():
        model_dir = Path(source)
    else:
        from huggingface_hub.constants import HF_HUB_CACHE

        repo = Path(HF_HUB_CACHE) / ("models--" + source.replace("/", "--"))
        model_dir = repo / "snapshots" / (repo / "refs" / "main").read_text()
    # Weight files the scorer can load; snapshots link into blobs.
    weights = sum(
        f.stat().st_size
        for f in model_dir.iterdir()
        if f.suffix in (".safetensors", ".onnx")
    )
    return {
        "scorer": name,
        "load_s": round(load, 2),
        "p50_ms": round(statistics.median(latency), 1),
        "p95_ms": round(q[18], 1),
        "files_100x2kb_s": round(batch, 2),
        "long_50kb_s": round(long_s, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "weights_mb": round(weights / 2**20),
    }


def site_size_mb() -> float:
    site = Path(sysconfig.get_paths()["purelib"])
    total = sum(f.stat().st_size for f in site.rglob("*") if f.is_file())
    return round(total / 2**20)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/perf-baseline.json")
    p.add_argument("--repeat", type=int, default=3, help="runs per metric; min wins")
    p.add_argument("--scorer", action="append", default=[])
    p.add_argument("--child", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child:
        print(json.dumps(scorer_child(a.child)))
        return
    if a.scorer:
        rows = []
        for name in a.scorer:
            out = subprocess.run(
                [sys.executable, __file__, "--child", name],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            rows.append(json.loads(out.strip().splitlines()[-1]))
            print(json.dumps(rows[-1]), flush=True)
        meta = {
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "visible"),
            "site_packages_mb": site_size_mb(),
            "cpus": os.cpu_count(),
        }
        Path(a.out).write_text(json.dumps({"env": meta, "rows": rows}, indent=1) + "\n")
        return
    if not os.environ.get("PROMPTSCAN_MODEL"):
        raise SystemExit("set PROMPTSCAN_MODEL, e.g. models/release")
    model = Path(os.environ["PROMPTSCAN_MODEL"])
    if model.exists():
        os.environ["PROMPTSCAN_MODEL"] = str(model.resolve())

    def best(args, cwd):
        runs = [run(args, cwd) for _ in range(a.repeat)]
        return min(runs, key=lambda r: r[0]), max(r[1] for r in runs)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        small = tmp / "small.md"
        small.write_text("# Notes\n\nRun the tests with pytest.\n")
        long = tmp / "long.md"
        long.write_text(PARAGRAPH * (50_000 // len(PARAGRAPH)))

        (cold, _, _), cold_rss = best([str(small)], tmp)
        (repo, _, out), repo_rss = best([str(ROOT)], tmp)
        (long_wall, _, _), _ = best([str(long)], tmp)
        (tmp / "pr").mkdir()
        repo_dir = pr_repo(tmp / "pr")
        (pr, _, _), _ = best(["--changed", "HEAD"], repo_dir)

    files = out["coverage"]["scanned_inputs"]
    result = {
        "device": os.environ.get("PROMPTSCAN_DEVICE", "default"),
        "cold_start_s": round(cold, 2),
        "repo_scan_s": round(repo, 2),
        "repo_files": files,
        "repo_files_per_s": round(files / repo, 2),
        "repo_files_per_s_after_load": round(files / max(repo - cold, 1e-9), 2),
        "long_50kb_s": round(long_wall, 2),
        "long_50kb_after_load_s": round(long_wall - cold, 2),
        "pr_diff_10_files_s": round(pr, 2),
        "pr_diff_after_load_s": round(pr - cold, 2),
        "peak_rss_mb": round(max(cold_rss, repo_rss)),
        "site_packages_mb": site_size_mb(),
        "python": platform.python_version(),
        "machine": f"{platform.machine()} {platform.processor() or ''}".strip(),
        "cpus": os.cpu_count(),
        "repeat": a.repeat,
    }
    print(json.dumps(result, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
