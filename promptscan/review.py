"""Compare a PR with its base using one scanner and the base's ignore policy."""

from __future__ import annotations

import difflib
import subprocess
from collections import Counter, deque
from pathlib import Path

from . import scan as S

MAX_RESCANS = 20  # masked whole-file rescans per file before failing closed


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def _base_text(commit: str, path: str) -> str | None:
    spec = f"{commit}:{path}"
    try:
        if int(git("cat-file", "-s", spec)) > S.MAX_BYTES:
            return None
        data = git("show", spec)
    except subprocess.CalledProcessError:
        return None
    return None if b"\0" in data[:8192] else data.decode("utf-8", errors="replace")


class Blobs:
    """Read files from git objects through one ``git cat-file`` process."""

    def __init__(self):
        self.proc: subprocess.Popen | None = subprocess.Popen(
            ["git", "cat-file", "--batch-command", "-Z"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def _read_header(self) -> bytes | None:
        buf = bytearray()
        while chunk := self.proc.stdout.read(1):
            if chunk == b"\0":
                return bytes(buf)
            buf.extend(chunk)
        return None

    def _ask(self, command: str, spec: str) -> list[bytes] | None:
        line = f"{command} {spec}\0".encode("utf-8", "surrogateescape")
        try:
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
        except OSError:
            self.close()
            raise
        raw = self._read_header()
        if raw is None:
            self.close()
            raise OSError("git cat-file exited unexpectedly")
        header = raw.split()
        return header if len(header) == 3 and header[2].isdigit() else None

    def text(self, commit: str, path: str) -> str | None:
        """File contents at ``commit``, or None for missing, binary or oversized."""
        if self.proc is None:
            return _base_text(commit, path)
        spec = f"{commit}:{path}"
        try:
            info = self._ask("info", spec)
            if info is None or info[1] != b"blob" or int(info[2]) > S.MAX_BYTES:
                return None
            contents = self._ask("contents", spec)
            if contents is None:
                return None
            size = int(contents[2])
            data = self.proc.stdout.read(size + 1)
            if len(data) < size + 1:
                self.close()
                return _base_text(commit, path)
        except OSError:
            return _base_text(commit, path)
        data = data[:-1]
        return None if b"\0" in data[:8192] else data.decode("utf-8", errors="replace")

    def close(self):
        if self.proc is None:
            return
        proc, self.proc = self.proc, None
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        proc.wait()


def key(finding):
    return finding.kind, finding.fingerprint or S.fingerprint(
        finding.kind, finding.snippet
    )


def changes(commit: str, root: Path | None = None):
    fields = (
        git(
            "-C",
            str(root or Path.cwd()),
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--name-status",
            "-z",
            "--find-renames",
            "--diff-filter=AMR",
            commit,
            "--",
        )
        .decode("utf-8", errors="surrogateescape")
        .split("\0")
    )
    fields = iter(fields[:-1])
    for status in fields:
        old = next(fields)
        if status.startswith("R"):
            yield next(fields), old
        else:
            yield old, old if status != "A" else None


def scan_changes(base, clf, include=(), exclude=(), paths=(), all_findings=False):
    root = Path(git("rev-parse", "--show-toplevel").decode().strip())
    scopes = [Path(path).absolute() for path in paths]
    commit = git("rev-parse", "--verify", "--end-of-options", base + "^{commit}")
    commit = commit.decode().strip()
    blobs = Blobs()
    try:
        ignore = blobs.text(commit, S.IGNORE_FILE) or ""
        patterns = list(exclude) + [
            line.strip()
            for line in ignore.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        skipped = []
        files = _changed_texts(root, scopes, include, patterns, skipped, commit)
        scanned, findings, existing = _compare(files, commit, blobs, clf, all_findings)
    finally:
        blobs.close()
    unique = {(f.path, f.line, *key(f)): f for f in findings}
    return (
        scanned,
        list(unique.values()),
        {
            "base_commit": commit,
            "existing_findings": existing,
            "skipped": skipped,
            "ignore_policy": "base branch",
        },
    )


def _changed_texts(root, scopes, include, patterns, skipped, commit):
    """Yield (name, old_name, head text) for each scannable changed file."""
    for name, old_name in changes(commit, root):
        path = root / name
        if scopes and not any(
            path == scope or scope in path.parents for scope in scopes
        ):
            skipped.append({"path": name, "reason": "outside_requested_paths"})
            continue
        reason = (
            "symlink"
            if path.is_symlink()
            else "generated_directory"
            if any(part in S.SKIP_DIRS for part in Path(name).parts[:-1])
            else "excluded_by_base_policy"
            if S._ignored(name, patterns)
            else "unsupported_type"
            if not S.is_text_file(path, include)
            else None
        )
        if reason:
            skipped.append({"path": name, "reason": reason})
            continue
        head = S.read_text(path)
        if head is None or not head.strip():
            skipped.append({"path": name, "reason": "binary_oversized_or_empty"})
            continue
        yield name, old_name, head


def _compare(files, commit, blobs, clf, all_findings):
    """Score head files in batches; fetch and score base only when head is flagged."""
    pending = deque()

    def head_texts():
        for name, old_name, head in files:
            pending.append((name, old_name, head))
            yield name, head

    findings, existing, scanned = [], 0, 0
    flagged = []
    for head_findings, _ in S.scan_texts(head_texts(), clf):
        name, old_name, head = pending.popleft()
        scanned += 1
        if not head_findings:
            continue
        if all_findings:
            findings.extend(head_findings)
            continue
        # A previously unscannable blob is not a clean baseline.
        before = (blobs.text(commit, old_name) if old_name else "") or ""
        flagged.append((name, before, head, head_findings))

    need_model = [
        (i, name, before)
        for i, (name, before, _, hf) in enumerate(flagged)
        if before.strip() and any(f.kind == "injection" for f in hf)
    ]
    old_by_idx: dict[int, list[S.Finding]] = {}
    if need_model:
        base_results = S.scan_texts(((name, b) for _, name, b in need_model), clf)
        for (i, _, _), (old_findings, _) in zip(need_model, base_results, strict=True):
            old_by_idx[i] = old_findings

    for i, (name, before, head, head_findings) in enumerate(flagged):
        if i in old_by_idx:
            old_findings = old_by_idx[i]
        elif before.strip():
            old_findings = S.hidden_text(before, name)
        else:
            old_findings = []
        known = Counter(key(f) for f in old_findings)
        new_injection = False
        for finding in head_findings:
            if known[key(finding)]:
                known[key(finding)] -= 1
                existing += 1
            else:
                findings.append(finding)
                new_injection |= finding.kind == "injection"

        # A clear whole-file verdict must not be overturned by a fragment that
        # lost its fixture context. Supplement only a known finding shadowing edits.
        if new_injection or not any(f.kind == "injection" for f in old_findings):
            continue
        if not any(f.kind == "injection" for f in head_findings):
            continue
        findings.extend(_shadowed(name, before, head, old_findings, clf))
    return scanned, findings, existing


def _shadowed(name, before, head, old_findings, clf):
    """Findings in edited lines that a known, stronger finding would hide."""
    old_lines, lines = before.splitlines(keepends=True), head.splitlines(True)
    edits = [
        (a, b)
        for tag, _, _, a, b in difflib.SequenceMatcher(
            None, old_lines, lines, autojunk=False
        ).get_opcodes()
        if tag != "equal" and a != b
    ]
    if not edits:
        return []
    # A new lower-scoring payload must not be hidden by a known, stronger
    # finding elsewhere in the file. Mask unchanged evidence in a complete
    # document view, keeping its fixture/syntax context and source line numbers.
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    masked = list(head)
    old_keys = Counter(key(f) for f in old_findings if f.kind == "injection")
    for start, paragraph in S._spans(head):
        ident = ("injection", S.fingerprint("injection", paragraph))
        end = start + len(paragraph)
        edited = any(start < offsets[b] and end > offsets[a] for a, b in edits)
        if not edited and old_keys[ident]:
            old_keys[ident] -= 1
            masked[start:end] = ["\n" if c == "\n" else " " for c in paragraph]
    masked = "".join(masked)
    found = []
    cache = {}  # unchanged paragraphs keep their standalone scores across rescans
    for _ in range(MAX_RESCANS):
        if not masked.strip():
            return found
        extra, _ = next(S.scan_texts([(name, masked)], clf, paragraph_scores=cache))
        edited_findings = [
            f
            for f in extra
            if any(first + 1 <= f.line <= last for first, last in edits)
        ]
        found.extend(edited_findings)
        if any(f.kind == "injection" for f in edited_findings):
            return found
        remaining = next((f for f in extra if f.kind == "injection"), None)
        if remaining is None:
            return found
        previous = masked
        for start, paragraph in S._spans(masked):
            first = S._line_of(masked, start)
            if first <= remaining.line <= first + paragraph.count("\n"):
                end = start + len(paragraph)
                if any(start < offsets[b] and end > offsets[a] for a, b in edits):
                    found.append(remaining)
                else:
                    blank = "".join("\n" if c == "\n" else " " for c in paragraph)
                    masked = masked[:start] + blank + masked[end:]
                break
        if masked == previous:
            return found
    # Too many unchanged findings to clear one by one: fail closed.
    found.append(remaining)
    return found
