"""Harness resolution and execution: git plumbing, worktrees, the
content digest, and the bounded-run machinery.

The bot never writes into a developer checkout: every fetch and worktree
lives in a dedicated bare repository (ci-refs.git) under the worktree
root. PR heads come from the upstream's refs/merge-requests/<n>/head —
never the contributor's fork, whose URL can demand credentials an
anonymous fetch cannot give — and are shallow (--depth 1 — nothing in the
pipeline walks history) with their grafts confined to that throwaway
repo; the trusted master ref is a full fetch.

The harness identity is content-based: a SHA-256 over the harness file
set's (path, content) pairs — every text file under `.gitcode`
recursively except the `[harness] digest_exclude` list (this package's
own files are deploy-keyed, not digest-keyed), plus the
`digest_include` entries kept outside `.gitcode`. Paths and names
matter, the combination is order-independent, symlinked entries resolve
to the real file, and a binary in the set is an error. The harness
anchor (the newest commit at or below master that touched the harness
files) stacks PR-harness trust on top of the current master harness.

Every subprocess runs through run_cmd's bounded contract
(start_new_session + killpg), and the per-PR watchdog (PER_PR_TIMEOUT)
abandons a wedged run so one PR cannot stall the whole scan.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tomllib
from pathlib import Path

from ci_client import log

HARNESS_RELATIVE_PATH = ".gitcode/run_ci_checks.py"
HARNESS_TIMEOUT = 10800  # static + mypy + build + accuracy + pytest, with slack


def env_int(name: str, default: int) -> int:
    """An integer environment override with a readable startup error: a
    malformed value must fail the bot's start with a message, not its
    import, and a non-positive one must be rejected, not silently
    disarm the watchdog (setitimer treats 0 as cancel)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise SystemExit(f"{name} must be an integer number of seconds, got {raw!r}")
    if value < 1:
        raise SystemExit(f"{name} must be >= 1 second, got {value}")
    return value


# The per-PR watchdog: one wedged PR (a jammed proxy read, a hung git,
# the harness) must not stall the whole scan. Past the budget the run is
# abandoned with a timeout comment and retried next scan — warm caches
# from the abandoned round usually let the retry finish in budget.
PER_PR_TIMEOUT = env_int("XLITE_CI_PER_PR_TIMEOUT", 600)


class PrTimeout(Exception):
    """The per-PR watchdog fired; process_pr posts the timeout comment
    and moves on."""


def raise_pr_timeout(signum, frame):
    raise PrTimeout()


class Check:
    def __init__(self, name: str, status: str, output: str = "", note: str = ""):
        self.name = name
        self.status = status  # passed | failed | skipped
        self.output = output
        self.note = note


def run_cmd(
    args: list[str], cwd: Path, timeout: int, env: dict | None = None
) -> tuple[str, int]:
    # start_new_session + killpg: the harness tree spawns grandchildren
    # (pre-commit → hooks → cmake/clang-tidy, torchrun → NPU workers) that
    # a plain child-kill would orphan — a timed-out accuracy run would leave
    # workers holding the NPU long after the check gave up.
    try:
        proc = subprocess.Popen(
            args,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError as e:
        return f"failed to run {args[0]}: {e}", 1
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        out, err = proc.communicate()
        return f"timed out after {timeout}s\n{out or ''}", 1
    except BaseException:
        # The scan watchdog (PrTimeout) or a Ctrl-C interrupts the wait
        # too; the tree must not survive either.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        raise
    output = out or ""
    if err:
        output += "\n" + err
    return output, proc.returncode


def load_digest_config(master_wt: Path) -> tuple[set[str], list[str]]:
    """Digest sets — read from the master copy only, so a PR cannot edit the
    exclusion or inclusion lists to hide its own harness edits."""
    config = master_wt / ".gitcode" / "ci.toml"
    if not config.exists():
        return {"CODEOWNERS"}, []
    with open(config, "rb") as f:
        harness = tomllib.load(f).get("harness", {})
        return set(harness.get("digest_exclude", ["CODEOWNERS"])), list(
            harness.get("digest_include", [])
        )


def _digest_bytes(path: Path, rel: str) -> bytes:
    data = path.read_bytes()
    if b"\0" in data[:8192]:
        raise RuntimeError(
            f"binary file in the harness digest set: {rel} — only text scripts/configs belong there"
        )
    return data


def gitcode_digest(tree: Path, exclude: set[str], include_outside: list[str]) -> str:
    """SHA-256 over the harness files' (path, content) pairs — the
    content-based harness version key. The set is every file under
    <tree>/.gitcode (recursively — nested directories included) except the
    exclude list, plus the root-relative include_outside entries (harness
    files kept outside .gitcode, e.g. xlite/.pre-commit-config.yaml;
    symlinked entries resolve to the real file). Paths and names matter;
    the combination is order-independent; identical content stays fresh
    across rebases and compares without resolving any commit."""

    def entry_hash(rel: str, data: bytes) -> str:
        return hashlib.sha256(
            rel.encode() + b"\0" + hashlib.sha256(data).digest()
        ).hexdigest()

    entries: dict[str, str] = {}
    root = tree / ".gitcode"
    if root.is_dir():
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = path.relative_to(root).as_posix()
            if rel in exclude or path.name in exclude:
                continue
            if "__pycache__" in path.parts:
                continue  # bytecode caches are derived, not harness content
            entries[rel] = entry_hash(rel, _digest_bytes(path, rel))
    for rel in include_outside:
        resolved = (tree / rel).resolve()  # symlinks: hash the real file
        entries[rel] = entry_hash(rel, _digest_bytes(resolved, rel))
    return hashlib.sha256("".join(sorted(entries.values())).encode()).hexdigest()


def gitcode_owners(master_wt: Path) -> set[str]:
    """Owners of the CI harness — read from the master worktree only, never
    from a PR tree (a PR must not grant its own harness trust)."""
    owners_file = master_wt / ".gitcode" / "CODEOWNERS"
    if not owners_file.exists():
        return set()
    for line in owners_file.read_text().splitlines():
        if line.strip().startswith("/.gitcode"):
            return set(re.findall(r"@([\w.-]+)", line))
    return set()


def newest_harness_commit(
    wt: Path, master_sha: str, include_outside: list[str]
) -> str | None:
    """The newest commit at or below master_sha that changed the harness
    files — `.gitcode` plus the digest's outside includes — the harness
    anchor: everything after it on master is harness-clean, so a PR head
    containing it carries the current harness and one that does not is
    stacked on an outdated harness base. Excluded digest files (e.g.
    CODEOWNERS) count here but not in the digest: a rarer, milder
    over-trigger — the PR falls back to master's identical-content
    harness copy plus the rebase note. None when no harness commit exists
    (nothing to be stacked on)."""
    out = git(
        wt, ["log", "-1", "--format=%H", master_sha, "--", ".gitcode", *include_outside]
    )
    return out or None


def git(repo_dir: Path, args: list[str], timeout: int = 300) -> str:
    result = subprocess.run(
        ["git", *args],
        check=False,
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout.strip()


def ensure_refs_repo(worktree_root: Path) -> Path:
    """Dedicated bare repository for every fetch and worktree the bot
    performs — the bot never writes into any developer checkout. PR-head
    fetches are shallow and their grafts stay confined here."""
    worktree_root.mkdir(parents=True, exist_ok=True)
    refs_repo = worktree_root / "ci-refs.git"
    if not refs_repo.is_dir():
        git(worktree_root, ["init", "--bare", str(refs_repo)])
    return refs_repo


def fetch_ref(
    repo_dir: Path, url: str, ref: str, local_ref: str, shallow: bool = False
) -> str:
    """Fetch a remote ref into a bot-owned ref of the dedicated refs repo
    (race-free) and return its sha. PR-head fetches use --depth 1: nothing
    in the pipeline walks history (freshness and the digest are
    content-based), so this bounds the transfer and the object growth in
    the throwaway repo; the trusted master ref stays a full fetch."""
    args = ["fetch", "--no-tags", "--force"]
    if shallow:
        args += ["--depth", "1"]
    git(repo_dir, [*args, url, f"+{ref}:{local_ref}"])
    return git(repo_dir, ["rev-parse", local_ref])


def ref_contains(
    repo_dir: Path, url: str, ref: str, local_ref: str, commit: str
) -> bool | None:
    """Whether the remote ref's history contains `commit`, from a bounded
    deeper re-fetch of the bot-owned ref — the depth-1 head fetch grafts
    the tip parentless, so ancestry needs history. True/False is the
    answer within the fetched window; None when it could not be
    established (fetch or git failure) — callers treat None
    conservatively, like base_is_stale's 'old beyond the bound'."""
    try:
        git(
            repo_dir,
            [
                "fetch",
                "--no-tags",
                "--force",
                "--depth",
                "301",
                url,
                f"+{ref}:{local_ref}",
            ],
            timeout=120,
        )
        result = subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, local_ref],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if result.returncode == 0:
            return True
        if result.returncode == 1:
            return False
        raise RuntimeError(result.stderr.strip())
    except (RuntimeError, subprocess.TimeoutExpired):
        return None


def base_is_stale(
    repo_dir: Path, url: str, ref: str, local_ref: str, master_sha: str
) -> bool:
    """Whether the PR branched from a master older than the current tip.
    Failed PRs only, the extra objects ride the rebase nudge, which never
    blocks; an unestablishable answer (or a history too shallow after the
    fetch) counts as stale by any measure."""
    return ref_contains(repo_dir, url, ref, local_ref, master_sha) is not True


def prepare_worktree(repo_dir: Path, sha: str, worktree_root: Path, name: str) -> Path:
    worktree_root.mkdir(parents=True, exist_ok=True)
    wt = worktree_root / name
    if wt.exists():
        shutil.rmtree(wt)
        git(repo_dir, ["worktree", "prune"])
    git(repo_dir, ["worktree", "add", "--detach", str(wt), sha])
    return wt


def remove_worktree(repo_dir: Path, wt: Path) -> None:
    try:
        git(repo_dir, ["worktree", "remove", "--force", str(wt)], timeout=60)
    except (RuntimeError, subprocess.TimeoutExpired):
        shutil.rmtree(wt, ignore_errors=True)
        with contextlib.suppress(RuntimeError, subprocess.TimeoutExpired):
            git(repo_dir, ["worktree", "prune"], timeout=60)


def ensure_master_worktree(repo_dir: Path, worktree_root: Path, sha: str) -> Path:
    """Persistent worktree at the latest master head: the trusted source of
    the harness and of CODEOWNERS. A probe that fails — the directory
    exists but is no longer a valid worktree — falls into the same
    remove-and-rebuild branch as a failed checkout, so a broken worktree
    heals instead of aborting every scan."""
    wt = worktree_root / "master"
    if not wt.exists():
        worktree_root.mkdir(parents=True, exist_ok=True)
        git(repo_dir, ["worktree", "add", "--detach", str(wt), sha])
    else:
        try:
            stale = git(wt, ["rev-parse", "HEAD"]) != sha
        except RuntimeError:
            stale = True
        if stale:
            try:
                git(wt, ["checkout", "--detach", sha])
            except RuntimeError:
                remove_worktree(repo_dir, wt)
                git(repo_dir, ["worktree", "add", "--detach", str(wt), sha])
    return wt


def run_harness(
    script: Path, wt: Path, args: argparse.Namespace, with_pytest: bool = False
) -> list[Check]:
    # Bot-side results path, never inside the PR-controlled worktree: a PR
    # could pre-plant a forged all-passed file that a harness run dying
    # before its own write would then leave behind. Unlinked first, so the
    # file can only hold this run's results.
    json_out = Path(args.worktree_root) / "ci-results" / f"{wt.name}.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.unlink(missing_ok=True)
    # Runner-local vllm paths live in the harness's ci.toml [integration]
    # section; explicit flags (or CI-machine CLI overrides) win over it.
    # The pytest phase joins the default set only for a /pytest-requested
    # run, so a default verdict's table lists only the checks that ran.
    checks = ["static", "integration", "accuracy"]
    if with_pytest:
        checks.append("pytest")
    cmd = [
        sys.executable,
        str(script),
        "--worktree",
        str(wt),
        "--checks",
        ",".join(checks),
    ]
    if args.vllm_ascend_dir:
        cmd += ["--vllm-ascend-dir", args.vllm_ascend_dir]
    if args.vllm_dir:
        cmd += ["--vllm-dir", args.vllm_dir]
    cmd += ["--json-out", str(json_out)]
    output, returncode = run_cmd(cmd, wt, HARNESS_TIMEOUT)
    with contextlib.suppress(
        OSError, json.JSONDecodeError, KeyError, TypeError, ValueError
    ):
        results = json.loads(json_out.read_text())["checks"]
        if not results:
            # A harness that ran zero checks did not produce results —
            # an empty checks list would render as a green table.
            raise ValueError("harness produced no checks")
        json_out.unlink(missing_ok=True)  # consumed; don't accumulate per-sha files
        return [
            Check(c["name"], c["status"], c.get("output", ""), c.get("note", ""))
            for c in results
        ]
    log(f"harness produced no results (exit {returncode})")
    return [
        Check("ci harness", "failed", output, note="harness did not produce results")
    ]
