#!/usr/bin/env python3
"""GitCode PR CI bot for GVirt — the entry skeleton.

For every open non-draft PR: choose the CI harness copy to trust — the
PR's own `.gitcode/run_ci_checks.py` when the PR author is a `.gitcode`
owner or an owner commented `/ci` on the PR, otherwise the latest
master copy — run it against a per-PR worktree, and post one comment
with per-check statuses and every check's log in collapsible sections.
A `/pytest` comment from a `.gitcode` owner or the PR author adds the
kernel pytest suite (tests/kernels) to the PR's next check — one shot
per comment, recorded in the verdict marker like `/rerun`.
This file is the stable skeleton: argument parsing, the scan loop, and
the per-PR orchestration. The mechanics live in the sibling modules and
change there instead — ci_client (the API surface and logging),
ci_harness (git plumbing, worktrees, the harness digest, subprocess and
watchdog bounds) and ci_comments (the comment protocol: markers,
freshness, command acks, delivery). The version marker in every posted
comment hashes all four files together — deploy them together.

The API token never leaves this process: every secret-shaped
environment variable (including GITCODE_TOKEN) is removed before any
subprocess runs, so git fetches, the harness, and the PR's build and
test steps cannot see or print it — even when rc startup files export
it for every shell.

Usage:
  python .gitcode/pr_ci_bot.py [--token <token>] [--pr <number>] [--dry-run]
  # local harness + drafts, before .gitcode is on master:
  python .gitcode/pr_ci_bot.py --local-test --dry-run --pr <number>

Prefer GITCODE_TOKEN over --token: a command-line argument is readable from
/proc/<pid>/cmdline by anything running as the same user — including the
PR code that the harness executes during device tests. Deployment should
export the token in the (scrubbed) service environment instead, and keep
/proc hardened (hidepid) where the token-bearing process runs.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import requests
from ci_client import REPO_NAME, REPO_OWNER, GitCodeClient, log
from ci_comments import (
    BOT_VERSION,
    ack_commands,
    all_suite_requested,
    build_comment,
    build_fetch_error_comment,
    build_timeout_comment,
    ci_requested,
    commit_link,
    find_bot_comments,
    find_fresh_comment,
    fresh_ci_request,
    latest_pytest_request,
    latest_rerun_request,
    post_comment,
    pytest_request_consumed,
    request_consumed,
    stale_reason,
    touches_gitcode,
    tree_link,
)
from ci_harness import (
    HARNESS_RELATIVE_PATH,
    HARNESS_TIMEOUT,
    PER_PR_TIMEOUT,
    PrTimeout,
    base_is_stale,
    ensure_master_worktree,
    ensure_refs_repo,
    fetch_ref,
    git,
    gitcode_digest,
    gitcode_owners,
    load_digest_config,
    newest_harness_commit,
    prepare_worktree,
    raise_pr_timeout,
    ref_contains,
    remove_worktree,
    run_harness,
)

DEFAULT_XLITE_DIR = "/workspaces/code/opencode/GVirt"
DEFAULT_MASTER_URL = f"https://gitcode.com/{REPO_OWNER}/{REPO_NAME}.git"
# Neutral default root for the CI machine; any writable root is accepted.
DEFAULT_WORKTREE_ROOT = "/workspaces/gvirt-ci-worktrees"

# The bot removes every secret-shaped variable from its own environment
# before spawning anything, so no subprocess — git fetch, harness, build or
# test step — can read or print them, even when rc startup files export the
# token for every shell.
SECRET_ENV_RE = re.compile(
    r"(TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|API_?KEY)", re.IGNORECASE
)


def acquire_instance_lock(root: Path):
    """One scan at a time. Two concurrent scans both judge a PR not-fresh
    before either posts (the comment-listing propagation race that
    burst-posted duplicates with the old bot) — the lock makes overlapping
    instances structurally impossible. flock releases on process death, so a
    killed scan never leaves a stale lock. Returns the held file handle, or
    None when another instance holds it."""
    root.mkdir(parents=True, exist_ok=True)
    lock_file = (root / "bot.lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_file.close()
        return None
    return lock_file


def configure_shared_caches(root: Path) -> dict[str, str]:
    """Bot-side cache locations, shared across PR runs (env overridable):
    one content-keyed directory each for the tidy verdicts, the compiler
    cache and mypy — no per-PR storage to cap or evict. Set in this
    process's environment so the harness and every check inherit them."""
    caches = {
        "XLITE_CI_TIDY_CACHE": str(root / "tidy-cache"),
        "CCACHE_DIR": str(root / "ccache"),
        "MYPY_CACHE_DIR": str(root / "mypy-cache"),
    }
    for var, value in caches.items():
        os.environ.setdefault(var, value)
    return caches


def scrub_env() -> int:
    """Remove every secret-shaped variable from this process's environment
    so the whole subprocess tree — git fetches, the harness, the PR's build
    and test steps — inherits a clean environment. The token is visible only
    to this process, via the arg/env parsing above."""
    secrets = [k for k in os.environ if SECRET_ENV_RE.search(k)]
    for key in secrets:
        os.environ.pop(key, None)
    return len(secrets)


def refresh_master(args: argparse.Namespace, master: dict) -> None:
    """Re-resolve the trusted master before each PR: a sweep can outlast a
    master update, and every per-PR judgment — the harness digest and
    anchor, the owners, the stale-base nudge — reads this snapshot. A
    failed re-fetch keeps the current snapshot; the next scan re-tries.
    --local-test re-reads the working tree every time, since uncommitted
    harness edits change it without moving HEAD."""
    if args.local_test:
        new_sha = git(Path(args.xlite_dir), ["rev-parse", "HEAD"])
        wt = Path(args.xlite_dir)
    else:
        new_sha = _fetch_master_sha(args)
        if new_sha is None or new_sha == master["sha"]:
            return
        wt = ensure_master_worktree(
            Path(args.refs_repo), Path(args.worktree_root), new_sha
        )
    advanced = new_sha != master["sha"]
    digest_exclude, digest_include = load_digest_config(wt)
    master.update(
        sha=new_sha,
        wt=wt,
        digest=gitcode_digest(wt, digest_exclude, digest_include),
        harness_anchor=newest_harness_commit(wt, new_sha, digest_include),
        digest_exclude=digest_exclude,
        digest_include=digest_include,
        owners=gitcode_owners(wt),
        script=wt / HARNESS_RELATIVE_PATH,
    )
    if advanced:
        log(f"master advanced to {commit_link(new_sha)} mid-sweep")


def _fetch_master_sha(args: argparse.Namespace) -> str | None:
    try:
        return fetch_ref(
            Path(args.refs_repo), args.master_url, args.master_ref, "refs/prbot/master"
        )
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        log(f"master refresh failed ({e}); keeping {args.master_ref}")
        return None


def process_pr(
    client: GitCodeClient, pr: dict, args: argparse.Namespace, master: dict
) -> None:
    pr_number = pr["number"]
    log(f"--- PR #{pr_number}: {pr['title']}")

    if pr.get("draft", False) and not args.local_test:
        log(f"PR #{pr_number}: draft, skipping")
        return

    head = client.get_pr_head(pr_number)
    if head is None:
        log(f"PR #{pr_number}: no commits found, skipping")
        return
    head_sha = head.get("sha", "")

    # The per-PR watchdog: whatever jams (proxy, git, the harness), the
    # itimer raise unwinds the run — run_cmd kills the harness tree, the
    # worktree finally cleans up — and the notice below is all that is
    # left; the loop moves to the next PR and this one retries next scan.
    ctx: dict = {}
    signal.signal(signal.SIGALRM, raise_pr_timeout)
    signal.setitimer(signal.ITIMER_REAL, PER_PR_TIMEOUT)
    try:
        _process_pr(client, pr, args, master, head_sha, ctx)
    except PrTimeout:
        log(
            f"PR #{pr_number}: run exceeded {PER_PR_TIMEOUT}s, abandoning "
            "— retry next scan"
        )
        body = build_timeout_comment(
            head_sha,
            ctx.get("request", 0),
            ctx.get("suite", "ci"),
            ctx.get("pytest_request", 0),
        )
        if args.dry_run:
            log(f"PR #{pr_number}: dry run, timeout comment would be:\n{body}")
        else:
            posted = post_comment(
                client,
                pr_number,
                find_bot_comments(ctx.get("comments", [])),
                body,
                args.comment_mode,
                head_sha,
            )
            if posted:
                ack_commands(
                    client,
                    pr_number,
                    ctx.get("comments", []),
                    master["owners"],
                    ctx.get("author", ""),
                    posted[0],
                    bool(posted[1]),
                    False,
                    True,
                    posted[2],
                )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def _process_pr(
    client: GitCodeClient,
    pr: dict,
    args: argparse.Namespace,
    master: dict,
    head_sha: str,
    ctx: dict,
) -> None:
    pr_number = pr["number"]
    comments = client.get_pr_comments(pr_number)
    author = (pr.get("user") or {}).get("login") or ""
    ci_approved = any(
        (c.get("user") or {}).get("login") in master["owners"]
        and ci_requested(c.get("body") or "")
        for c in comments
    )
    rerun = latest_rerun_request(comments, master["owners"] | {author})
    request = rerun[0] if rerun else 0
    pytest_req = latest_pytest_request(comments, master["owners"] | {author})
    pytest_request = pytest_req[0] if pytest_req else 0
    # A served /pytest is recorded in the marker of the verdict that ran
    # (or accounted for) it; only an unconsumed request runs the phase.
    run_pytest = bool(pytest_req) and not pytest_request_consumed(
        comments, pytest_request
    )
    notes = []
    rerun_pending = bool(rerun) and not request_consumed(comments, request)
    if rerun_pending:
        notes.append(f"Re-check requested by @{rerun[1]} (comment {request}).")
    if run_pytest:
        notes.append(
            f"Pytest run requested by @{pytest_req[1]} (comment {pytest_request})."
        )
    trusted = author in master["owners"] or ci_approved
    fresh_ci = fresh_ci_request(comments, master["owners"])
    suite = "all" if all_suite_requested(comments, master["owners"]) else "ci"
    ctx.update(
        comments=comments,
        author=author,
        request=request,
        suite=suite,
        pytest_request=pytest_request,
    )
    log(
        f"PR #{pr_number}: author {author!r}, harness trust: {'PR copy' if trusted else 'master copy'}"
        + (f", re-check requested in comment {request}" if rerun_pending else "")
        + (f", fresh /ci grant in comment {fresh_ci}" if fresh_ci else "")
        + (", whole suite requested" if suite == "all" else "")
        + (f", pytest requested in comment {pytest_request}" if run_pytest else "")
    )

    if not trusted and find_fresh_comment(
        comments, head_sha, master["digest"], request, suite, pytest_request
    ):
        log(
            f"PR #{pr_number}: CI comment already covers this commit and harness, skipping"
        )
        ack_commands(
            client,
            pr_number,
            comments,
            master["owners"],
            author,
            0,
            False,
            args.dry_run,
        )
        return

    refs_repo = Path(args.refs_repo)
    # The head comes from the upstream's own merge-request ref, never the
    # contributor's fork: an anonymous fetch of a private fork's URL blocks
    # on a credential prompt, while refs/merge-requests/<n>/head is served
    # by the same repository the bot already fetches master from.
    head_ref = f"refs/merge-requests/{pr_number}/head"
    head_local = f"refs/prbot/pr-{pr_number}"
    try:
        sha = fetch_ref(refs_repo, args.master_url, head_ref, head_local, shallow=True)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        log(f"PR #{pr_number}: failed to fetch head: {e}")
        body = build_fetch_error_comment(
            head_sha, request, suite, str(e), pytest_request
        )
        if args.dry_run:
            log(f"PR #{pr_number}: dry run, fetch-error comment would be:\n{body}")
        else:
            post_comment(
                client,
                pr_number,
                find_bot_comments(comments),
                body,
                args.comment_mode,
                head_sha,
            )
        return

    wt = prepare_worktree(
        refs_repo, sha, Path(args.worktree_root), f"pr-{pr_number}-{sha[:8]}"
    )
    log(f"PR #{pr_number}: checking out {sha[:8]} in {wt}")
    try:
        pr_script = wt / HARNESS_RELATIVE_PATH
        # The PR's own harness only counts when stacked on master's: an
        # identical digest (same content), or the head contains master's
        # newest harness commit (the PR's own harness changes, if any, sit
        # on top of master's current harness). A stale-based harness PR
        # would otherwise test its changes on an outdated base. An
        # unconsumed /ci or /ci all re-approves the PR's copy anyway.
        pr_digest = None
        stacked = None
        if pr_script.exists():
            pr_digest = gitcode_digest(
                wt, master["digest_exclude"], master["digest_include"]
            )
            stacked = (
                True
                if not master["harness_anchor"]
                else pr_digest == master["digest"]
                or bool(
                    ref_contains(
                        refs_repo,
                        args.master_url,
                        head_ref,
                        head_local,
                        master["harness_anchor"],
                    )
                )
            )
        if pr_script.exists() and trusted and (stacked or fresh_ci):
            script, source, digest = pr_script, sha, pr_digest
            harness = f"this PR's `.gitcode` @ {tree_link(sha)} (codeowner-approved)"
        else:
            script, source, digest = master["script"], master["sha"], master["digest"]
            harness = f"master `.gitcode` @ {tree_link(master['sha'])}"
        if stacked is False and not (trusted and fresh_ci):
            notes.append(
                f"This PR's harness base predates the newest harness change on master "
                f"({commit_link(master['harness_anchor'])}); the checks ran master's current harness. "
                "Rebase onto the latest master to pick it up, or have a `.gitcode` owner "
                "comment `/ci` to re-check with this PR's harness."
            )
        log(
            f"PR #{pr_number}: harness: {'PR copy' if script == pr_script else 'master copy'}"
            + (
                f" (base behind anchor {master['harness_anchor'][:8]})"
                if stacked is False
                else ""
            )
        )
        if find_fresh_comment(comments, sha, digest, request, suite, pytest_request):
            log(
                f"PR #{pr_number}: CI comment already covers this commit and harness, skipping"
            )
            ack_commands(
                client,
                pr_number,
                comments,
                master["owners"],
                author,
                0,
                False,
                args.dry_run,
            )
            return
        reason = stale_reason(
            comments, sha, BOT_VERSION, digest, request, suite, pytest_request
        )
        if reason:
            log(f"PR #{pr_number}: re-checking {sha[:8]} (stale comment: {reason})")

        # The harness runs under its own bounded contract — run_cmd's
        # HARNESS_TIMEOUT, whose expiry is a normal failed verdict with
        # diagnosable output. The watchdog polices jams, not legitimate
        # work, so it steps aside for that window and re-takes the
        # per-PR budget afterwards; run_cmd's BaseException cleanup
        # still kills the tree if the (long) watchdog does fire.
        signal.setitimer(signal.ITIMER_REAL, PER_PR_TIMEOUT + HARNESS_TIMEOUT)
        checks = run_harness(script, wt, args, run_pytest)
        signal.setitimer(signal.ITIMER_REAL, PER_PR_TIMEOUT)
        if script == master["script"] and touches_gitcode(
            client.get_pr_files(pr_number)
        ):
            notes.append(
                f"This PR updates `.gitcode`, but the checks ran the trusted master copy at {tree_link(master['sha'])}. "
                "Ask a `.gitcode` owner to comment `/ci` to re-check with this PR's harness."
            )
        if any(check.status == "failed" for check in checks) and base_is_stale(
            refs_repo, args.master_url, head_ref, head_local, master["sha"]
        ):
            notes.append(
                f"This PR branched from a master older than the current tip ({master['sha'][:8]}) — "
                "the failing findings may come from the base rather than this PR's changes. "
                "Rebase onto the latest master and push to clear them."
            )

        body = build_comment(
            sha,
            checks,
            harness,
            notes,
            digest,
            source,
            request,
            suite,
            pytest_request,
        )
        if args.dry_run:
            log(f"PR #{pr_number}: dry run, comment would be:\n{body}")
            ack_commands(
                client, pr_number, comments, master["owners"], author, 0, False, True
            )
        else:
            posted = post_comment(
                client,
                pr_number,
                find_bot_comments(comments),
                body,
                args.comment_mode,
                sha,
            )
            ack_commands(
                client,
                pr_number,
                comments,
                master["owners"],
                author,
                posted[0] if posted else 0,
                bool(posted and posted[1]),
                False,
                posted is not None,
                posted[2] if posted else None,
            )
    finally:
        if args.keep_worktrees:
            log(f"PR #{pr_number}: keeping worktree {wt}")
        else:
            remove_worktree(refs_repo, wt)


def main() -> int:
    parser = argparse.ArgumentParser(description="GVirt PR CI bot")
    parser.add_argument(
        "--token",
        "-t",
        default=os.environ.get("GITCODE_TOKEN"),
        help="GitCode API token (or GITCODE_TOKEN)",
    )
    parser.add_argument(
        "--login",
        default=None,
        help="The account this token posts as, for tokens whose GET /user is "
        "blocked by scope (fine-grained PATs often exclude the user-info "
        "scope) — used only to target this account's own comments in "
        "replace mode",
    )
    parser.add_argument(
        "--comment-mode",
        choices=("advance", "post", "replace"),
        default=os.environ.get("XLITE_CI_COMMENT_MODE", "advance"),
        help="advance: one comment per head sha — the first check for a head "
        "posts, later re-checks of the same head (harness update, /rerun) "
        "overwrite it in place (default). post: a fresh comment per check. "
        "replace: always edit this account's own newest comment in place — "
        "for the placeholder flow, where a watcher posts a placeholder on "
        "PR creation so the results sit right under the PR description "
        "(or XLITE_CI_COMMENT_MODE)",
    )
    parser.add_argument(
        "--xlite-dir",
        "-x",
        default=DEFAULT_XLITE_DIR,
        help="Local GVirt checkout, read-only and only used by --local-test",
    )
    parser.add_argument(
        "--vllm-ascend-dir",
        "-a",
        default=None,
        help="Path to the vllm-ascend checkout (default: the harness's ci.toml [integration])",
    )
    parser.add_argument(
        "--vllm-dir",
        "-v",
        default=None,
        help="Path to the vllm checkout (default: the harness's ci.toml [integration])",
    )
    parser.add_argument(
        "--master-url",
        "-m",
        default=DEFAULT_MASTER_URL,
        help="Repository URL to fetch the trusted master head from",
    )
    parser.add_argument(
        "--master-ref", default="master", help="Ref to track as the trusted master head"
    )
    parser.add_argument(
        "--local-test",
        "-l",
        action="store_true",
        help="Use the local checkout's .gitcode as the trusted harness (no master "
        "fetch — reads the working tree, so uncommitted harness edits are tested "
        "too) and include draft PRs. For testing and pre-merge operation; the "
        "worktree-root guards still apply",
    )
    parser.add_argument(
        "--pr",
        "-p",
        type=int,
        nargs="+",
        help="Process specific PR number(s) instead of all open PRs",
    )
    parser.add_argument(
        "--dry-run",
        "-d",
        action="store_true",
        help="Print comments instead of posting them",
    )
    parser.add_argument(
        "--keep-worktrees",
        "-k",
        action="store_true",
        help="Keep PR worktrees after processing (debugging)",
    )
    parser.add_argument(
        "--worktree-root",
        "-w",
        default=None,
        help="Directory for bot worktrees and the shared check caches (tidy verdicts, "
        "ccache, mypy). Keep it on local disk: the caches are small-file IO-heavy "
        "and per-PR build trees go through it (default: <xlite-dir>/../gvirt-ci-worktrees)",
    )
    args = parser.parse_args()

    if not args.token:
        parser.error("--token or GITCODE_TOKEN is required")
    log(f"Scrubbed {scrub_env()} secret-shaped environment variable(s)")
    # No fetch may ever block on an interactive credential prompt — a URL
    # that wants authentication would ask for it on the controlling tty.
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    if args.worktree_root is None:
        if args.local_test:
            # Local scratch next to the checkout; the neutral-root default
            # (/workspaces) is a CI-machine assumption.
            args.worktree_root = str(Path(args.xlite_dir).parent / "gvirt-ci-worktrees")
        else:
            # Neutral default for the CI machine; any writable root works.
            # Also NOT a dot-directory: CANN's recompile_binary.py installs
            # objs mirrored under the build path and globs them with
            # glob("**/*.o"), which skips dot-prefixed components — a hidden
            # worktree path makes every kernel-library link fail with
            # TooFewObj and no compiler error.
            args.worktree_root = DEFAULT_WORKTREE_ROOT
    root = Path(args.worktree_root).resolve()
    if any(part.startswith(".") for part in root.parts[1:]):
        parser.error(
            "--worktree-root must not contain dot-prefixed path components "
            f"(CANN's recompile_binary.py glob skips hidden dirs): {args.worktree_root}"
        )
    # Absolute from here on: the bot runs from any working directory, and a
    # relative --worktree-root would otherwise be mkdir'd against the shell
    # cwd but resolved by git against the repo dir.
    args.worktree_root = str(root)
    lock = acquire_instance_lock(root)
    if lock is None:
        log(f"another scan holds {root / 'bot.lock'}; exiting")
        return 0
    configure_shared_caches(root)

    client = GitCodeClient(args.token, login=args.login)
    if client.login is None:
        log(
            "WARNING: cannot resolve this token's own login "
            f"({client.login_error or 'no login in the GET /user response'}) — "
            "freshness acknowledges any bot account's comment, but replace-mode "
            "delivery degrades to posting; pass --login <account> to name it"
        )
    log(f"Repository: {REPO_OWNER}/{REPO_NAME}")

    # Every fetch and worktree happens in a dedicated bare repository under
    # the worktree root — the bot never writes into a developer checkout.
    args.refs_repo = str(ensure_refs_repo(Path(args.worktree_root)))
    if args.local_test:
        # The local checkout IS the trusted harness source: reads the
        # working tree (rev-parse below is its only git use, read-only), so
        # uncommitted harness edits are exercised too.
        master_sha = git(Path(args.xlite_dir), ["rev-parse", "HEAD"])
        master_wt = Path(args.xlite_dir)
    else:
        master_sha = fetch_ref(
            Path(args.refs_repo), args.master_url, args.master_ref, "refs/prbot/master"
        )
        master_wt = ensure_master_worktree(
            Path(args.refs_repo), Path(args.worktree_root), master_sha
        )
    digest_exclude, digest_include = load_digest_config(master_wt)
    master = {
        "sha": master_sha,
        "wt": master_wt,
        "digest": gitcode_digest(master_wt, digest_exclude, digest_include),
        "harness_anchor": newest_harness_commit(master_wt, master_sha, digest_include),
        "digest_exclude": digest_exclude,
        "digest_include": digest_include,
        "owners": gitcode_owners(master_wt),
        "script": master_wt / HARNESS_RELATIVE_PATH,
    }
    if not master["script"].exists():
        log(
            f"the trusted source ({master_wt}) has no {HARNESS_RELATIVE_PATH} — "
            "merge and deploy the .gitcode CI harness first, or pass --local-test "
            "to use this checkout's copy"
        )
        return 1
    log(
        f"Trusted master: {commit_link(master_sha)}, harness owners: {len(master['owners'])}"
    )

    if args.pr is not None:
        for number in args.pr:
            started = time.monotonic()
            try:
                pr = client.get(f"/repos/{REPO_OWNER}/{REPO_NAME}/pulls/{number}")
            except requests.HTTPError as e:
                log(
                    f"PR #{number}: not found or inaccessible ({e.response.status_code}), skipping"
                )
                continue
            try:
                refresh_master(args, master)
                process_pr(client, pr, args, master)
            except Exception as e:  # noqa: BLE001 — one bad PR must not stop the rest
                log(f"PR #{number}: unexpected error: {e}\n{traceback.format_exc()}")
            log(f"PR #{number}: done in {time.monotonic() - started:.1f}s")
        return 0

    prs = client.get_open_prs()
    log(f"Found {len(prs)} open PR(s)")
    for pr in prs:
        started = time.monotonic()
        try:
            refresh_master(args, master)
            process_pr(client, pr, args, master)
        except Exception as e:  # noqa: BLE001 — keep the loop alive for the remaining PRs
            log(
                f"PR #{pr.get('number')}: unexpected error: {e}\n{traceback.format_exc()}"
            )
        log(f"PR #{pr.get('number')}: done in {time.monotonic() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
