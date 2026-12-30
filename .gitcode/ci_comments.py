"""The PR-comment protocol: markers, freshness, command handling, acks
and comment delivery.

Bot comments record the checked head sha, the harness digest, the
harness commit, the /rerun comment id consumed by that check, the suite
that ran, the /pytest comment id accounted for by that check — and the
bot package's version. A comment is fresh when head
sha and digest match the current target, whatever bot account posted
it: a second instance acknowledges the first's verdict instead of
duplicating it (the accepted tradeoff: a forged marker, built entirely
from public fields, would also suppress the check — /rerun re-verifies
on demand). When only the recorded commit moved (identical content),
the results still hold and the next real change posts a new comment.

Comment delivery: one comment per head sha by default (advance) — the
first check for a head posts, every later re-check of the same head
overwrites that comment in place, so a thread shows one advancing
verdict per commit; a new head posts a new comment. In-place edits
notify nobody, so the /rerun ack reply links the verdict it updated.
The post mode posts a fresh comment per check; replace always edits
this account's own newest comment (the placeholder flow).

Command acks: a consumed `/rerun`, `/ci`, `/ci all` or `/pytest` is
answered by a
short reply nested into the command comment's own thread, carrying an
HTML marker naming the served command id — any account's ack counts, so
two instances converge instead of duplicating.

Posted output is vetted: proxy settings, URL credentials and
secret-shaped variable assignments are redacted; every check's log goes
into a collapsible section — failed checks first and open, passed ones
collapsed — capped to a tail of lines.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path

from ci_client import REPO_NAME, REPO_OWNER, GitCodeClient, log
from ci_harness import PER_PR_TIMEOUT, Check

COMMIT_URL = f"https://atomgit.com/{REPO_OWNER}/{REPO_NAME}/commit/"
TREE_URL = f"https://atomgit.com/{REPO_OWNER}/{REPO_NAME}/tree/"

COMMENT_MAX_LINES = 120
STATUS_EMOJI = {"passed": "✅", "failed": "❌", "skipped": "⏭️"}

# The deployed bot package: the entry skeleton plus the sibling modules
# it imports. The version marker hashes exactly these files — the
# running deployment's identity — so any change to any of them re-checks
# every open PR on the next scan, and a deploy that updates only some of
# them still yields a version that matches what actually runs. Deploy
# them together.
BOT_PACKAGE_FILES = (
    "ci_client.py",
    "ci_comments.py",
    "ci_harness.py",
    "pr_ci_bot.py",
)
BOT_VERSION = hashlib.sha256(
    b"".join(
        (Path(__file__).resolve().parent / name).read_bytes()
        for name in BOT_PACKAGE_FILES
    )
).hexdigest()[:12]

# The timeout comment's sentinel digest: never a real harness digest, so
# it never reads as fresh, the next scan always retries, and advance mode
# overwrites the same comment in place — one slot per head, no spam.
TIMEOUT_DIGEST = "0" * 64

BOT_TAG_RE = re.compile(
    r"<!-- gvirt-ci-bot:(?P<version>[0-9a-f]{12}):(?P<sha>[0-9a-f]{40}):"
    r"(?P<digest>[0-9a-f]{64}):(?P<source>[0-9a-f]{40}):(?P<request>[0-9]+):"
    r"(?P<suite>ci|all):(?P<pytest_request>[0-9]+) -->"
)

# What check logs must never post: URL credentials (proxies, mirrors,
# private indexes), secret-shaped or proxy variable assignments, and the
# auth header shapes a tool may echo (authorization, bearer, cookie —
# hyphenated key names included, e.g. x-api-key).
URL_USERINFO_RE = re.compile(
    r"([a-z][a-z0-9+.-]*://)[^/@\s:]+:[^/@\s]+@", re.IGNORECASE
)
ASSIGNMENT_RE = re.compile(
    r"\b((?:https?|all|no)_proxy|proxy|authorization|bearer|cookie"
    r"|[a-z0-9_-]*(?:token|secret|password|passwd|credential|api[-_]?key)[a-z0-9_-]*)"
    r"\s*[:=]\s*\S+",
    re.IGNORECASE,
)
# An auth header's value is a scheme plus the credential ("Bearer xyz",
# "Basic xyz") — the assignment form would only redact the scheme word,
# so the whole value goes instead.
AUTH_HEADER_RE = re.compile(r"\b((?:proxy-)?authorization)\s*:\s*\S.*", re.IGNORECASE)

CI_REQUEST_RE = re.compile(r"/ci\b")
PYTEST_REQUEST_RE = re.compile(r"/pytest\b")
ACK_TAG_RE = re.compile(r"<!-- gvirt-ci-ack:(?P<id>\d+) -->")


def commit_link(sha: str) -> str:
    return f"[{sha[:8]}]({COMMIT_URL}{sha})"


def tree_link(sha: str, path: str = ".gitcode") -> str:
    """Link into the tree view (directory content at that exact state) —
    the right reference for what the harness ran, while commit links
    stay for commit/diff references."""
    return f"[{sha[:8]}]({TREE_URL}{sha}/{path})"


def vet_output(text: str) -> str:
    """Redact proxy settings, URL credentials, and secret-shaped variable
    assignments from check output before it lands in a posted comment,
    and break HTML-comment syntax: the output is PR-influenced text that
    lands above the real marker, and an injected `<!-- gvirt-ci-bot:...
    -->` line would otherwise sit ahead of it in every marker
    consumer's first-match search."""
    text = URL_USERINFO_RE.sub(r"\1***:***@", text)
    text = AUTH_HEADER_RE.sub(r"\1: ***", text)
    text = ASSIGNMENT_RE.sub(r"\1=***", text)
    return text.replace("<!--", "&lt;!--")


def bot_marker(body: str):
    """The comment's own marker — the LAST match in the body, never the
    first: check output precedes the marker in a posted comment, and
    PR-influenced output must never shadow it (vet_output breaks the
    syntax at write time; this is the reader-side half of the same
    rule)."""
    matches = list(BOT_TAG_RE.finditer(body))
    return matches[-1] if matches else None


def tail(text: str, max_lines: int = COMMENT_MAX_LINES) -> str:
    lines = text.rstrip().splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return f"... (truncated, showing last {max_lines} lines) ...\n" + "\n".join(
        lines[-max_lines:]
    )


def build_timeout_comment(
    sha: str, request: int, suite: str, pytest_request: int = 0
) -> str:
    """The abandoned-run notice — a verdict-shaped comment with the
    sentinel digest, so freshness machinery treats it as stale and the
    next scan re-checks; advance mode patches the eventual results into
    this same comment."""
    body = (
        f"### CI results for [`{sha[:8]}`]({COMMIT_URL}{sha})\n"
        "\n| Check | Result |\n| --- | --- |\n"
        "| xlite CI | ⏱️ Timed out — the run exceeded the per-PR budget "
        f"({PER_PR_TIMEOUT}s) and was abandoned; it re-runs next scan |\n"
    )
    body += (
        f"\n<!-- gvirt-ci-bot:{BOT_VERSION}:{sha}:{TIMEOUT_DIGEST}:"
        f"{'0' * 40}:{request}:{suite}:{pytest_request} -->\n"
    )
    body += (
        "*Posted automatically by the GVirt CI bot; it reruns on every new "
        "commit, bot update, CI harness update, or a `/rerun` comment from "
        "a codeowner or the PR author.*\n"
    )
    return body


def build_fetch_error_comment(
    sha: str, request: int, suite: str, reason: str, pytest_request: int = 0
) -> str:
    """The unfetchable-head notice — the same contract as the timeout
    notice: verdict-shaped with the sentinel digest, never fresh, so the
    next scan retries and advance mode patches the eventual results into
    this same comment."""
    # The reason lands in a table cell: strip pipes like build_comment
    # strips them from every cell-bound text, so the row stays well-formed.
    reason = " ".join(vet_output(reason).replace("|", " ").split())
    body = (
        f"### CI results for [`{sha[:8]}`]({COMMIT_URL}{sha})\n"
        "\n| Check | Result |\n| --- | --- |\n"
        "| xlite CI | ❌ Head fetch failed — the bot could not fetch this "
        f"PR's head from the upstream merge-request ref: {reason}; it retries "
        "next scan |\n"
    )
    body += f"\n<!-- gvirt-ci-bot:{BOT_VERSION}:{sha}:{TIMEOUT_DIGEST}:{'0' * 40}:{request}:{suite}:{pytest_request} -->\n"
    body += (
        "*Posted automatically by the GVirt CI bot; it reruns on every new "
        "commit, bot update, CI harness update, or a `/rerun` comment from "
        "a codeowner or the PR author.*\n"
    )
    return body


def build_comment(
    sha: str,
    checks: list[Check],
    harness: str,
    notes: list[str],
    digest: str,
    source: str,
    request: int,
    suite: str,
    pytest_request: int = 0,
) -> str:
    # A status outside the known trio can only come from a corrupted harness
    # result; failing closed beats a KeyError on the emoji lookup below.
    for check in checks:
        if check.status not in STATUS_EMOJI:
            check.status = "failed"
    lines = [
        f"### CI results for [`{sha[:8]}`]({COMMIT_URL}{sha})",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for check in checks:
        # Notes and names come from harness output (pre-commit hook names
        # included), so they are vetted like any other posted text,
        # flattened to one line, and stripped of pipes to keep the table
        # well-formed.
        result = f"{STATUS_EMOJI[check.status]} {check.status.capitalize()}"
        if check.note:
            note = " ".join(vet_output(check.note).replace("|", " ").split())
            result += f" — {note}"
        name = " ".join(vet_output(check.name).replace("|", " ").split())
        lines.append(f"| {name} | {result} |")
    lines.append("")
    lines.append(f"Check harness: {harness}")
    # Standing reminder of what the bot reacts to, collapsed to stay out of
    # the way: the table and check sections above are what reviewers read.
    lines.append("")
    lines.append(
        "<details>\n<summary>CI commands</summary>\n\n"
        "- `/ci` — a `.gitcode` owner: check this PR with its own harness copy\n"
        "- `/ci all` — mark the PR for the whole suite (reserved for slow extras; sticky for the PR)\n"
        "- `/pytest` — a `.gitcode` owner or the PR author: additionally run the "
        "kernel pytest suite (`tests/kernels`) on this PR's next check\n"
        "- `/rerun` — a `.gitcode` owner or the PR author: force one re-check even when this comment is fresh\n"
        "\n</details>"
    )
    if any(check.status == "failed" for check in checks):
        notes = [
            "Fix the findings, then push a new commit or comment `/rerun` to re-check.",
            *notes,
        ]
    for note in notes:
        lines.append(f"\n> {note}")
    body = "\n".join(lines)

    # Verbose per-check output: every check gets a collapsible section with
    # its (vetted) log — failed checks first and open, passed ones collapsed.
    ordered = [c for c in checks if c.status == "failed"] + [
        c for c in checks if c.status != "failed"
    ]
    for check in ordered:
        out = tail(vet_output(check.output)) if check.output else ""
        if not out:
            continue
        # The output may itself contain triple-backtick fences (e.g. diffs of
        # markdown files); out-fence it so the comment stays well-formed.
        longest_run = max((len(m.group(0)) for m in re.finditer(r"`+", out)), default=0)
        fence = "`" * max(3, longest_run + 1)
        open_attr = " open" if check.status == "failed" else ""
        summary = (
            f"{STATUS_EMOJI[check.status]} "
            f"{' '.join(vet_output(check.name).replace('|', ' ').split())}"
        )
        body += f"\n\n<details{open_attr}>\n<summary>{summary}</summary>\n\n{fence}text\n{out}\n{fence}\n\n</details>"

    body += (
        f"\n\n<!-- gvirt-ci-bot:{BOT_VERSION}:{sha}:{digest}:{source}:"
        f"{request}:{suite}:{pytest_request} -->\n"
        "*Posted automatically by the GVirt CI bot; it reruns on every new "
        "commit, bot update, CI harness update, or a `/rerun` comment from "
        "a codeowner or the PR author.*\n"
    )
    return body


def find_bot_comments(comments: list) -> list:
    """All comments authored by any bot generation, in API order."""
    return [c for c in comments if "<!-- gvirt-ci-bot:" in (c.get("body") or "")]


def find_fresh_comment(
    comments: list,
    head_sha: str,
    digest: str,
    request: int,
    suite: str,
    pytest_request: int = 0,
):
    """The bot comment that already covers this head sha, harness digest,
    /rerun request, suite and /pytest request — an `all` run also covers
    a `ci` request, never the other way around — with its parsed marker;
    None when the PR needs a re-check. Any bot account's comment counts,
    so a second instance (another deployment or token) acknowledges the
    first's verdict instead of duplicating it. Comments from earlier bot
    generations (no marker or a marker without the newer fields) never
    match, so the next check posts a new comment rather than treating
    them as current."""
    for comment in comments:
        # `or ""`: a body of null (an emptied or placeholder comment) must
        # read as no marker, not crash the search — the same guard every
        # sibling site uses.
        m = bot_marker(comment.get("body") or "")
        if (
            m
            and m.group("version") == BOT_VERSION
            and m.group("sha") == head_sha
            and m.group("digest") == digest
            and m.group("request") == str(request)
            and m.group("pytest_request") == str(pytest_request)
            and (m.group("suite") == suite or m.group("suite") == "all")
        ):
            return comment, m
    return None


def find_sha_comment(comments: list, sha: str, login: str):
    """This account's newest comment whose marker records `sha` — the
    advance mode's overwrite target. Another account's same-sha comment is
    never a target: the platform allows only a comment's author to edit
    it, so a re-check by a second account falls back to posting."""
    own = []
    for c in comments:
        m = bot_marker(c.get("body") or "")
        if m and m.group("sha") == sha and (c.get("user") or {}).get("login") == login:
            own.append(c)
    return max(own, key=lambda c: c["id"]) if own else None


def latest_rerun_request(comments: list, allowed: set[str]):
    """The (comment id, author) of the newest `/rerun` comment from a
    harness owner or the PR author, if any — one re-check per such
    comment: the posted CI comment records the id it consumed, and only a
    newer /rerun counts again, so the request can never loop. Newest is
    the greatest comment id — the API's ordering is not relied upon."""
    latest = None
    for comment in comments:
        author = (comment.get("user") or {}).get("login")
        is_rerun = author in allowed and (comment.get("body") or "").strip().startswith(
            "/rerun"
        )
        if is_rerun and (latest is None or comment["id"] > latest[0]):
            latest = (comment["id"], author)
    return latest


def latest_pytest_request(comments: list, allowed: set[str]):
    """The (comment id, author) of the newest `/pytest` comment from a
    harness owner or the PR author, if any — one kernel-pytest run per
    such comment: the posted CI comment records the id it served, and
    only a newer /pytest counts again, the same one-shot contract as
    latest_rerun_request. Newest is the greatest comment id."""
    latest = None
    for comment in comments:
        author = (comment.get("user") or {}).get("login")
        is_request = author in allowed and PYTEST_REQUEST_RE.match(
            (comment.get("body") or "").strip()
        )
        if is_request and (latest is None or comment["id"] > latest[0]):
            latest = (comment["id"], author)
    return latest


def request_consumed(comments: list, request: int) -> bool:
    """Whether a posted CI comment already covers `request`: the greatest
    request id recorded in any account's marker — cross-instance
    convergence, same as freshness. Markers from earlier generations
    never parse, so they record nothing. A request at or below the
    recorded id was served by a check that already ran; the request note
    and the acks then leave it alone instead of re-announcing it on every
    later run."""
    consumed = 0
    for c in comments:
        m = bot_marker(c.get("body") or "")
        # An abandoned run is not an answer: a timeout notice carries the
        # request it was meant to serve, but that command was not served —
        # the retry's verdict is what consumes it (same rule as
        # fresh_ci_request).
        if m and m.group("digest") != TIMEOUT_DIGEST:
            consumed = max(consumed, int(m.group("request")))
    return request <= consumed


def pytest_request_consumed(comments: list, request: int) -> bool:
    """Whether a posted CI comment already accounts for the /pytest
    `request`: the greatest pytest-request id recorded in any account's
    marker — cross-instance convergence and the timeout-notice rule,
    exactly as request_consumed. A verdict that ran no pytest still
    records the current request level, so a served request stays served
    while later checks of other heads run without pytest."""
    consumed = 0
    for c in comments:
        m = bot_marker(c.get("body") or "")
        # An abandoned run is not an answer: a timeout notice carries the
        # request it was meant to serve, but the pytest phase never ran —
        # the retry's verdict is what consumes it.
        if m and m.group("digest") != TIMEOUT_DIGEST:
            consumed = max(consumed, int(m.group("pytest_request")))
    return request <= consumed


def comment_time(comment: dict, field: str):
    """A comment's created/updated timestamp as a datetime, or None —
    advance-mode delivery overwrites results comments in place, so their
    id never advances: whether a delivery FOLLOWED a command is judged by
    time, not id (a patch moves updated_at while the id stands still)."""
    raw = comment.get(field)
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def fresh_ci_request(comments: list, owners: set[str]) -> int | None:
    """The newest owner `/ci` or `/ci all` comment that no delivery has
    answered yet — posted after every CI results comment was last
    delivered (created or in-place updated). The one-shot escape that
    re-approves this PR's own harness even when its harness base is not
    stacked on master's; a consumed grant stays consumed until a fresh
    command. Id ordering cannot decide this: an advance-mode re-check of
    an unchanged head patches the verdict in place without moving its
    id — only the comment's updated_at records that a delivery followed.
    Comments without parsable times never count as fresh."""
    last_delivery = None
    for c in find_bot_comments(comments):
        m = bot_marker(c.get("body") or "")
        if m and m.group("digest") == TIMEOUT_DIGEST:
            # An abandoned run is not an answer: the /ci it was meant to
            # trigger never happened, so the notice must not consume it.
            continue
        when = comment_time(c, "updated_at") or comment_time(c, "created_at")
        if when and (last_delivery is None or when > last_delivery):
            last_delivery = when
    latest = None
    for c in comments:
        body = (c.get("body") or "").strip()
        posted = comment_time(c, "created_at")
        if (
            (c.get("user") or {}).get("login") in owners
            and (ci_requested(body) or re.match(r"/ci\s+all\b", body))
            and posted is not None
            and (last_delivery is None or posted > last_delivery)
        ):
            # The greatest comment id, never the last in iteration order —
            # the API's ordering is not relied upon (same rule as
            # latest_rerun_request and find_sha_comment).
            latest = c["id"] if latest is None else max(latest, c["id"])
    return latest


def command_label(body: str) -> str | None:
    """The CI command a comment starts with — most specific first, so
    `/ci all` is not also counted as plain `/ci` — or None for a
    non-command. Mirrors the detectors the bot honors
    (latest_rerun_request, latest_pytest_request, ci_requested,
    all_suite_requested)."""
    text = (body or "").strip()
    if re.match(r"/ci\s+all\b", text):
        return "/ci all"
    if CI_REQUEST_RE.match(text):
        return "/ci"
    if PYTEST_REQUEST_RE.match(text):
        return "/pytest"
    if text.startswith("/rerun"):
        return "/rerun"
    return None


def ci_requested(body: str) -> bool:
    """A `/ci` command at the comment's start — word-bounded, so `/cider`
    or `/closing` never grants harness trust."""
    return bool(CI_REQUEST_RE.match(body.strip()))


def all_suite_requested(comments: list, owners: set[str]) -> bool:
    """Whether a harness owner commented `/ci all`: mark the PR for the
    whole suite — slow extras beyond the default set, when any exist.
    Plain `/ci` and `/ci all` both grant PR-harness trust via ci_requested
    in process_pr."""
    return any(
        (c.get("user") or {}).get("login") in owners
        and re.match(r"/ci\s+all\b", (c.get("body") or "").strip())
        for c in comments
    )


def touches_gitcode(files: list) -> bool:
    """Whether the PR's cumulative diff changes anything under .gitcode/."""
    return any(f.get("filename", "").startswith(".gitcode/") for f in files)


def stale_reason(
    comments: list,
    sha: str,
    version: str,
    digest: str,
    request: int,
    suite: str,
    pytest_request: int = 0,
) -> str | None:
    """The operator-facing reason the newest bot comment on this very head
    does not count as fresh — None when there is no comment to explain.
    Answers 'it re-checked despite its comment': a differing version is a
    new bot build re-verifying by design, a differing digest a harness
    update, a differing request a fresh /rerun, a differing pytest
    request a fresh /pytest."""
    newest = None
    for c in comments:
        m = bot_marker(c.get("body") or "")
        if (
            m
            and m.group("sha") == sha
            and (newest is None or c.get("id", 0) > newest[0])
        ):
            newest = (c.get("id", 0), m)
    if newest is None:
        return None
    m = newest[1]
    fields = []
    if m.group("version") != version:
        fields.append(f"version {m.group('version')}!={version}")
    if m.group("digest") != digest:
        fields.append("harness digest")
    if m.group("request") != str(request):
        fields.append(f"request {m.group('request')}!={request}")
    if not (m.group("suite") == suite or m.group("suite") == "all"):
        fields.append(f"suite {m.group('suite')}!={suite}")
    if m.group("pytest_request") != str(pytest_request):
        fields.append(f"pytest request {m.group('pytest_request')}!={pytest_request}")
    return ", ".join(fields) if fields else None


def post_comment(
    client: GitCodeClient,
    pr_number: int,
    bot_comments: list,
    body: str,
    mode: str,
    sha: str,
) -> tuple[int, bool, str | None] | None:
    """Deliver the CI results, returning (comment id, updated in place,
    discussion id) — the id anchors the command acks; None when delivery
    failed. The default (advance) keeps one comment per head sha: the
    first check for a head posts, and every later re-check of the SAME
    head — a harness or bot update, a /rerun — overwrites that comment in
    place, so the thread shows one advancing verdict per commit instead
    of a new comment per re-check. A new head posts a new comment. The
    post mode posts a fresh comment per check. The replace mode is the
    placeholder flow: a watcher posts a placeholder immediately on PR
    creation — before any other bot or reviewer comments — so it sits
    right under the PR description, and every check edits that account's
    own newest comment (falls back to posting when the account owns none
    or the edit fails). An advance-mode edit that fails also falls back
    to posting: a second same-sha comment beats a lost verdict, and the
    next same-sha delivery targets the newest one, so the invariant
    self-heals. Duplicate delivery for an unchanged, still-fresh head is
    prevented by find_fresh_comment before any check runs, in every
    mode."""
    target = None
    if mode == "replace":
        own = [
            c
            for c in bot_comments
            if (c.get("user") or {}).get("login") == client.login
        ]
        if own:
            target = max(own, key=lambda c: c["id"])
    elif mode == "advance":
        target = find_sha_comment(bot_comments, sha, client.login)
    if target and client.patch_pr_comment(target["id"], body):
        log(f"PR #{pr_number}: updated CI comment {target['id']} in place")
        return target["id"], True, target.get("discussion_id")
    created = client.post_pr_comment(pr_number, body)
    if not created:
        return None
    # The posting response names the discussion under "id" and the comment
    # under "note_id" — the reverse of the listing's shapes.
    cid = created.get("note_id") if isinstance(created, dict) else None
    if cid:
        log(f"PR #{pr_number}: posted CI comment {cid}")
    else:
        log(f"PR #{pr_number}: posted CI comment")
    return (
        cid,
        False,
        created.get("id") if isinstance(created, dict) else None,
    )


def ack_commands(
    client: GitCodeClient,
    pr_number: int,
    comments: list,
    owners: set[str],
    author: str,
    posted_id: int = 0,
    edited: bool = False,
    dry_run: bool = False,
    delivered: bool = False,
    posted_discussion: str | None = None,
) -> None:
    """Ack the command comments the checks already served, so a thread
    reader can tell a consumed `/rerun` (or `/ci`, `/ci all`) from one
    still waiting — under advance delivery the ack is also the only
    notification, since an in-place overwrite notifies nobody. Served has
    two readings. Right after this run delivers (delivered=True): every
    un-acked command in the fetched comments predates the check that
    just ran, so all of it is served regardless of ids — an in-place
    overwrite never moves the verdict comment's id, so ordering alone
    cannot tell. On a back-fill scan (delivered=False): a command is
    served when a results comment with a greater id exists, or when it
    is a /rerun at or below the greatest request any marker recorded
    (an overwritten verdict keeps its id but records the request it
    consumed), and a /pytest at or below the greatest pytest request —
    the two one-shot dimensions never consume each other's commands.
    Each ack is one short reply nested into the command
    comment's own discussion thread — right where the reader asked —
    linking the verdict it served, saying the results were updated in
    place when this run's delivery overwrote the same-sha comment, and
    carrying an HTML marker naming the served command's id. The link
    uses the platform's comment URL form (atomgit pull page,
    ?did=<discussion>#tid-<id>; the just-delivered comment's discussion
    comes from the posting response, a back-fill anchor's from the
    fetched comment object). A missing thread id or a failed reply falls
    back to a top-level comment — a plain ack beats a lost one. Any
    account's ack counts, so two instances converge instead of
    duplicating — and a forged ack marker only suppresses an ack
    comment, never a check. Best-effort: a posting failure logs and
    moves on. Runs on every scan — fresh or skipped — so a missing ack
    back-fills on the next pass."""
    results_ids = [c["id"] for c in find_bot_comments(comments)]
    anchor = posted_id or (max(results_ids) if results_ids else 0)
    if not anchor:
        return
    max_request = 0
    max_pytest_request = 0
    for c in comments:
        m = bot_marker(c.get("body") or "")
        # Timeout notices record the request they were meant to serve but
        # never served it — the retry's verdict does; only that counts
        # here (same rule as fresh_ci_request and request_consumed).
        if m and m.group("digest") != TIMEOUT_DIGEST:
            max_request = max(max_request, int(m.group("request")))
            max_pytest_request = max(max_pytest_request, int(m.group("pytest_request")))
    acked = set()
    for c in comments:
        m = ACK_TAG_RE.search(c.get("body") or "")
        if m:
            acked.add(int(m.group("id")))
    for c in sorted(comments, key=lambda c: c["id"]):
        cid = c["id"]
        label = command_label(c.get("body") or "")
        login = (c.get("user") or {}).get("login")
        authorized = login in owners or (
            label in ("/rerun", "/pytest") and login == author
        )
        served = (
            delivered
            or cid < anchor
            or cid <= (max_pytest_request if label == "/pytest" else max_request)
        )
        if cid in acked or not served or not label or not authorized:
            continue
        anchor_comment = next((c for c in comments if c["id"] == anchor), {})
        discussion = posted_discussion or anchor_comment.get("discussion_id")
        note_url = f"https://atomgit.com/{REPO_OWNER}/{REPO_NAME}/pull/{pr_number}"
        if discussion:
            note_url += f"?did={discussion}"
        note_url += f"#tid-{anchor}"
        where = "updated in place in" if edited else "in"
        body = (
            f"✅ `{label}` (comment {cid}) consumed — CI results {where} "
            f"[comment {anchor}]({note_url})."
            f"\n<!-- gvirt-ci-ack:{cid} -->"
        )
        if dry_run:
            log(f"PR #{pr_number}: dry run, would ack `{label}` comment {cid}")
        elif not c.get("discussion_id") or not client.reply_pr_comment(
            pr_number, c["discussion_id"], body
        ):
            # A thread id the API shape lacks, or a failed reply: a
            # top-level ack beats a lost one.
            if client.post_pr_comment(pr_number, body):
                log(f"PR #{pr_number}: acked `{label}` comment {cid} (top level)")
        else:
            log(f"PR #{pr_number}: acked `{label}` comment {cid} in thread")
