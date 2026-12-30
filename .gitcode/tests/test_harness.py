"""Logic tests for the .gitcode CI harness.

Pure functions plus local scratch git repositories where the behavior under
test is git itself — no network, no NPU — covering the digest,
marker/freshness/suite, comment lifecycle, env scrubbing, output vetting,
derived-config rewriting and definition-drift detection. Run with:
pytest .gitcode/tests
"""

import argparse
import os
import signal
import subprocess
import sys
from pathlib import Path

import ci_client
import ci_comments
import ci_harness
import pr_ci_bot
import pytest
import run_ci_checks
import run_static_checks
from hooks import check_definition_drift

EXC = {"CODEOWNERS", "pr_ci_bot.py"}
INC = ["xlite/.pre-commit-config.yaml"]


def digest_tree(tmp_path, name="a", config="repos: []\n"):
    tree = tmp_path / name
    (tree / ".gitcode/hooks").mkdir(parents=True)
    (tree / ".gitcode/CODEOWNERS").write_text("/.gitcode @x\n")
    (tree / "xlite").mkdir()
    (tree / "xlite/.pre-commit-config.yaml").write_text(config)
    return tree


def sample_checks():
    return [
        ci_harness.Check(
            "xlite static checks", "passed", "hook-a....Passed\nhook-b....Passed"
        ),
        ci_harness.Check("accuracy tests", "failed", "boom\n```diff\n-x\n```", "note"),
    ]


class FakeClient:
    login = "bot"

    def __init__(self, patch_ok=True, reply_ok=True):
        self.patched, self.posted, self.replies = [], [], []
        self.patch_ok = patch_ok
        self.reply_ok = reply_ok
        self.next_id = 900

    def patch_pr_comment(self, comment_id, body):
        self.patched.append((comment_id, body))
        return self.patch_ok

    def post_pr_comment(self, pr_number, body):
        self.posted.append((pr_number, body))
        self.next_id += 1
        # The real response names the discussion under "id" and the
        # comment under "note_id".
        return {"id": f"d{self.next_id}", "note_id": self.next_id}

    def reply_pr_comment(self, pr_number, discussion_id, body):
        if not self.reply_ok:
            return None
        self.replies.append((pr_number, discussion_id, body))
        self.next_id += 1
        return {"id": discussion_id, "note_id": self.next_id}


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def request(self, method, url, params=None, json=None, timeout=None):
        self.calls.append(params)
        return FakeResponse(self.pages[int(params["page"]) - 1])


# --- digest ---------------------------------------------------------------


def test_digest_bumps_on_gitcode_change(tmp_path):
    tree = digest_tree(tmp_path)
    before = ci_harness.gitcode_digest(tree, EXC, INC)
    (tree / ".gitcode/run_ci_checks.py").write_text("print(1)\n")
    (tree / ".gitcode/hooks/x.py").write_text("h\n")
    assert ci_harness.gitcode_digest(tree, EXC, INC) != before


def test_digest_excluded_file_change_does_not_bump(tmp_path):
    tree = digest_tree(tmp_path)
    (tree / ".gitcode/run_ci_checks.py").write_text("print(1)\n")
    (tree / ".gitcode/hooks/x.py").write_text("h\n")
    before = ci_harness.gitcode_digest(tree, EXC, INC)
    (tree / ".gitcode/CODEOWNERS").write_text("/.gitcode @y @z\n")
    assert ci_harness.gitcode_digest(tree, EXC, INC) == before


def test_digest_outside_include_change_bumps(tmp_path):
    tree = digest_tree(tmp_path)
    (tree / ".gitcode/run_ci_checks.py").write_text("print(1)\n")
    (tree / ".gitcode/hooks/x.py").write_text("h\n")
    before = ci_harness.gitcode_digest(tree, EXC, INC)
    (tree / "xlite/.pre-commit-config.yaml").write_text("repos: [x]\n")
    assert ci_harness.gitcode_digest(tree, EXC, INC) != before
    (tree / "xlite/.pre-commit-config.yaml").write_text("repos: []\n")
    assert ci_harness.gitcode_digest(tree, EXC, INC) == before


def test_digest_order_independent(tmp_path):
    tree = digest_tree(tmp_path)
    (tree / ".gitcode/run_ci_checks.py").write_text("print(1)\n")
    (tree / ".gitcode/hooks/x.py").write_text("h\n")
    same = digest_tree(tmp_path, "b")
    (same / ".gitcode/run_ci_checks.py").write_text("print(1)\n")
    (same / ".gitcode/hooks/x.py").write_text("h\n")
    (same / ".gitcode/CODEOWNERS").write_text("whatever\n")
    assert ci_harness.gitcode_digest(same, EXC, INC) == ci_harness.gitcode_digest(
        tree, EXC, INC
    )


def test_digest_symlink_include_resolves_to_real_content(tmp_path):
    linked = tmp_path / "c"
    (linked / "xlite").mkdir(parents=True)
    (linked / ".real-config.yaml").write_text("repos: []\n")
    (linked / "xlite/.pre-commit-config.yaml").symlink_to("../.real-config.yaml")
    plain = tmp_path / "d"
    (plain / "xlite").mkdir(parents=True)
    (plain / ".gitcode").mkdir()
    (plain / "xlite/.pre-commit-config.yaml").write_text("repos: []\n")
    assert ci_harness.gitcode_digest(linked, EXC, INC) == ci_harness.gitcode_digest(
        plain, EXC, INC
    )


def test_digest_binary_file_raises(tmp_path):
    tree = tmp_path / "e"
    (tree / ".gitcode").mkdir(parents=True)
    (tree / ".gitcode/logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00binary")
    with pytest.raises(RuntimeError, match="binary"):
        ci_harness.gitcode_digest(tree, EXC, [])


def test_digest_entry_script_excluded(tmp_path):
    tree = tmp_path / "f"
    (tree / ".gitcode").mkdir(parents=True)
    (tree / ".gitcode/run_ci_checks.py").write_text("v1\n")
    before = ci_harness.gitcode_digest(tree, EXC, [])
    (tree / ".gitcode/pr_ci_bot.py").write_text("print(2)\n")
    assert ci_harness.gitcode_digest(tree, EXC, []) == before


def test_digest_config_sets_parsed(tmp_path):
    tree = tmp_path / "m"
    (tree / ".gitcode").mkdir(parents=True)
    (tree / ".gitcode/ci.toml").write_text(
        '[harness]\ndigest_exclude = ["CODEOWNERS", "NOTES.md"]\ndigest_include = ["xlite/.pre-commit-config.yaml"]\n'
    )
    assert ci_harness.load_digest_config(tree) == (
        {"CODEOWNERS", "NOTES.md"},
        ["xlite/.pre-commit-config.yaml"],
    )


def test_digest_config_defaults_without_toml(tmp_path):
    tree = tmp_path / "m2"
    tree.mkdir()
    assert ci_harness.load_digest_config(tree) == ({"CODEOWNERS"}, [])


# --- environment hygiene ---------------------------------------------------


def test_shared_cache_locations_defaults_and_overrides(monkeypatch, tmp_path):
    """One bot-side directory per cache, shared across PR runs; an explicit
    environment value wins (CI machine layout override)."""
    for var in ("XLITE_CI_TIDY_CACHE", "CCACHE_DIR", "MYPY_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    caches = pr_ci_bot.configure_shared_caches(tmp_path)
    assert caches == {
        "XLITE_CI_TIDY_CACHE": str(tmp_path / "tidy-cache"),
        "CCACHE_DIR": str(tmp_path / "ccache"),
        "MYPY_CACHE_DIR": str(tmp_path / "mypy-cache"),
    }
    assert os.environ["CCACHE_DIR"] == str(tmp_path / "ccache")
    monkeypatch.setenv("MYPY_CACHE_DIR", "/custom-mypy")
    pr_ci_bot.configure_shared_caches(tmp_path)
    assert os.environ["MYPY_CACHE_DIR"] == "/custom-mypy"


def test_harness_env_sets_ccache_launcher_only_when_installed(monkeypatch):
    """The compiler cache is presence-gated: a machine without ccache must
    not get a launcher cmake cannot resolve."""
    monkeypatch.setattr(
        run_ci_checks.shutil,
        "which",
        lambda name: "/usr/bin/ccache" if name == "ccache" else None,
    )
    assert run_ci_checks.check_env()["CMAKE_CXX_COMPILER_LAUNCHER"] == "ccache"
    monkeypatch.setattr(run_ci_checks.shutil, "which", lambda name: None)
    assert "CMAKE_CXX_COMPILER_LAUNCHER" not in run_ci_checks.check_env()


def test_scrub_env_removes_secret_shaped_vars(monkeypatch):
    monkeypatch.setenv("GITCODE_TOKEN", "secret")
    monkeypatch.setenv("FOO_API_KEY", "secret")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/lib")
    removed = pr_ci_bot.scrub_env()
    assert "GITCODE_TOKEN" not in os.environ
    assert "FOO_API_KEY" not in os.environ
    assert removed >= 2
    assert os.environ.get("LD_LIBRARY_PATH") == "/lib"


def test_harness_env_filters_secrets_and_anchors_paths(monkeypatch):
    monkeypatch.setenv("GITCODE_TOKEN", "secret")
    env = run_ci_checks.check_env()
    assert "GITCODE_TOKEN" not in env
    assert env["PATH"].split(os.pathsep)[0] == str(Path(sys.prefix) / "bin")
    assert "pybind11" in env["CMAKE_PREFIX_PATH"]


# --- owners, trust, suite ---------------------------------------------------


def test_owners_parsed(tmp_path):
    tree = tmp_path / "m"
    (tree / ".gitcode").mkdir(parents=True)
    (tree / ".gitcode/CODEOWNERS").write_text(
        "# comment\n/.gitcode @fusijie @duyiwei7w @sinever\n"
    )
    assert ci_harness.gitcode_owners(tree) == {"fusijie", "duyiwei7w", "sinever"}


def test_ci_request_word_boundary():
    assert ci_comments.ci_requested("/ci")
    assert ci_comments.ci_requested("/ci all")
    assert ci_comments.ci_requested("  /ci  ")
    # A word boundary only: lookalikes never grant harness trust.
    assert not ci_comments.ci_requested("/cider")
    assert not ci_comments.ci_requested("/closing the PR")
    assert not ci_comments.ci_requested("please /ci")
    assert not ci_comments.ci_requested("nice PR")


def test_owner_ci_grants_trust():
    comments = [
        {"user": {"login": "someone"}, "body": "nice PR"},
        {"user": {"login": "fusijie"}, "body": "/ci"},
        {"user": {"login": "rando"}, "body": "/ci please"},
    ]
    owners = {"fusijie"}
    assert any(
        (c.get("user") or {}).get("login") in owners
        and ci_comments.ci_requested(c.get("body") or "")
        for c in comments
    )
    assert not any(
        (c.get("user") or {}).get("login") in owners
        and ci_comments.ci_requested(c.get("body") or "")
        for c in [comments[0], comments[2]]
    )


def test_all_suite_requested_owner_only():
    comments = [
        {"user": {"login": "someone"}, "body": "/ci all"},
        {"user": {"login": "fusijie"}, "body": "/ci all please"},
        {"user": {"login": "fusijie"}, "body": "/ci"},
        {"user": {"login": "fusijie"}, "body": "/rerun"},
    ]
    assert ci_comments.all_suite_requested(comments[1:], {"fusijie"})
    assert not ci_comments.all_suite_requested(comments[2:], {"fusijie"})
    assert not ci_comments.all_suite_requested(comments[:1], {"fusijie"})
    assert not ci_comments.all_suite_requested(comments[3:], {"fusijie"})


def test_rerun_latest_request_wins():
    comments = [
        {"id": 50, "user": {"login": "someone"}, "body": "/rerun"},
        {"id": 51, "user": {"login": "fusijie"}, "body": "/rerun"},
        {"id": 52, "user": {"login": "duyiwei7w"}, "body": "/rerun please"},
    ]
    owners = {"fusijie", "duyiwei7w"}
    assert ci_comments.latest_rerun_request(comments, owners) == (52, "duyiwei7w")
    assert ci_comments.latest_rerun_request(comments[:1], owners) is None
    assert ci_comments.latest_rerun_request(comments[:1], owners | {"someone"}) == (
        50,
        "someone",
    )


def test_pytest_request_latest_wins_and_word_boundary():
    """A `/pytest` command counts from a harness owner or the PR author,
    newest (greatest id) wins, and only a word-bounded command at the
    comment's start — the same shape rules as /rerun and /ci."""
    comments = [
        {"id": 50, "user": {"login": "someone"}, "body": "/pytest"},
        {"id": 51, "user": {"login": "fusijie"}, "body": "/pytest please"},
        {"id": 52, "user": {"login": "duyiwei7w"}, "body": "/pytests are loud"},
        {"id": 53, "user": {"login": "rando"}, "body": "please /pytest"},
    ]
    owners = {"fusijie", "duyiwei7w"}
    allowed = owners | {"author"}
    assert ci_comments.latest_pytest_request(comments, allowed) == (51, "fusijie")
    assert ci_comments.latest_pytest_request(comments[:1], allowed) is None
    assert ci_comments.latest_pytest_request(comments[:1], owners | {"someone"}) == (
        50,
        "someone",
    )
    author_only = [{"id": 60, "user": {"login": "author"}, "body": "/pytest"}]
    assert ci_comments.latest_pytest_request(author_only, allowed) == (60, "author")
    assert ci_comments.latest_pytest_request(author_only, owners) is None


def test_rerun_newest_is_greatest_id_not_list_position():
    """The comments API's ordering must not decide which /rerun counts —
    descending listings (newest first) pick the same id as ascending ones."""
    descending = [
        {"id": 52, "user": {"login": "duyiwei7w"}, "body": "/rerun"},
        {"id": 51, "user": {"login": "fusijie"}, "body": "/rerun"},
    ]
    ascending = list(reversed(descending))
    owners = {"fusijie", "duyiwei7w"}
    assert ci_comments.latest_rerun_request(descending, owners) == (52, "duyiwei7w")
    assert ci_comments.latest_rerun_request(ascending, owners) == (52, "duyiwei7w")


def test_touches_gitcode():
    files = [
        {"filename": "xlite/csrc/op.cpp"},
        {"filename": ".gitcode/run_ci_checks.py"},
        {"filename": ".gitcode/hooks/run_clang_tidy.py"},
    ]
    assert ci_comments.touches_gitcode(files)
    assert not ci_comments.touches_gitcode(files[:1])


# --- marker, freshness, suite ----------------------------------------------


def test_marker_roundtrip_and_staleness():
    body = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 0, "ci"
    )
    own = [{"id": 1, "user": {"login": "bot"}, "body": body}]
    assert ci_comments.find_fresh_comment(own, "a" * 40, "b" * 64, 0, "ci")
    assert not ci_comments.find_fresh_comment(own, "d" * 40, "b" * 64, 0, "ci")
    legacy = [
        {"id": 1, "user": {"login": "bot"}, "body": "old <!-- gvirt-ci-bot:abc:sha -->"}
    ]
    assert not ci_comments.find_fresh_comment(legacy, "a" * 40, "b" * 64, 0, "ci")


def test_freshness_tradeoff_forged_markers_count():
    """The six marker fields are all publicly derivable, and freshness counts
    any account's comment for cross-instance convergence — so a forged
    marker suppresses the check. Deliberate tradeoff: a reviewer can see
    which account posted the verdict, and /rerun re-verifies on demand."""
    body = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 0, "ci"
    )
    forged = [{"id": 7, "user": {"login": "pr-author"}, "body": body}]
    assert ci_comments.find_fresh_comment(forged, "a" * 40, "b" * 64, 0, "ci")


def test_marker_records_suite_and_all_covers_ci():
    ci_body = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 0, "ci"
    )
    all_body = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 0, "all"
    )
    assert ":ci:0 -->" in ci_body and ":all:0 -->" in all_body
    all_comment = [{"id": 1, "user": {"login": "bot"}, "body": all_body}]
    assert ci_comments.find_fresh_comment(all_comment, "a" * 40, "b" * 64, 0, "ci")
    assert ci_comments.find_fresh_comment(all_comment, "a" * 40, "b" * 64, 0, "all")
    assert not ci_comments.find_fresh_comment(
        [{"id": 1, "user": {"login": "bot"}, "body": ci_body}],
        "a" * 40,
        "b" * 64,
        0,
        "all",
    )


def test_rerun_one_shot_semantics():
    body_r0 = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 0, "ci"
    )
    body_r1 = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 51, "ci"
    )
    cs0 = [{"id": 1, "user": {"login": "bot"}, "body": body_r0}]
    cs1 = [{"id": 1, "user": {"login": "bot"}, "body": body_r1}]
    assert ci_comments.find_fresh_comment(cs0, "a" * 40, "b" * 64, 0, "ci")
    assert not ci_comments.find_fresh_comment(cs0, "a" * 40, "b" * 64, 51, "ci")
    assert ci_comments.find_fresh_comment(cs1, "a" * 40, "b" * 64, 51, "ci")
    assert not ci_comments.find_fresh_comment(cs1, "a" * 40, "b" * 64, 52, "ci")


def test_pytest_request_one_shot_semantics():
    """A /pytest request re-checks exactly once: the verdict records the
    request level it accounts for, so the next scan is fresh — and a
    verdict without pytest still records the level, which keeps a served
    request served on later heads (no re-check loop)."""
    body_p0 = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 0, "ci"
    )
    body_p40 = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 0, "ci", 40
    )
    cs0 = [{"id": 1, "user": {"login": "bot"}, "body": body_p0}]
    cs40 = [{"id": 1, "user": {"login": "bot"}, "body": body_p40}]
    assert ci_comments.find_fresh_comment(cs0, "a" * 40, "b" * 64, 0, "ci", 40) is None
    assert ci_comments.find_fresh_comment(cs40, "a" * 40, "b" * 64, 0, "ci", 40)
    assert not ci_comments.pytest_request_consumed(cs0, 40)
    assert ci_comments.pytest_request_consumed(cs40, 40)
    # A newer /pytest counts again; an older one does not.
    assert not ci_comments.pytest_request_consumed(cs40, 41)
    assert ci_comments.pytest_request_consumed(cs40, 39)
    # A verdict on a later head (new comment, no pytest run) carrying the
    # same level is fresh — the request stays accounted for.
    later = ci_comments.build_comment(
        "d" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 0, "ci", 40
    )
    assert ci_comments.find_fresh_comment(
        [{"id": 2, "user": {"login": "bot"}, "body": later}],
        "d" * 40,
        "b" * 64,
        0,
        "ci",
        40,
    )


def test_pytest_request_consumed_ignores_timeout_notices():
    """An abandoned run never served the /pytest it was meant to run: the
    notice carries the level but only the retry's verdict consumes it."""
    notice = {
        "id": 30,
        "user": {"login": "bot"},
        "body": ci_comments.build_timeout_comment("c" * 40, 0, "ci", 20),
    }
    assert not ci_comments.pytest_request_consumed([notice], 20)
    verdict = [
        {
            "id": 31,
            "user": {},
            "body": marker_comment(31, 0, "c" * 40, pytest_request=20)["body"],
        }
    ]
    assert ci_comments.pytest_request_consumed([notice, *verdict], 20)


# --- comment shaping, vetting, links ----------------------------------------


def test_comment_layout():
    body = ci_comments.build_comment(
        "a" * 40,
        sample_checks(),
        "master `.gitcode` @ [11111111](u)",
        [],
        "b" * 64,
        "c" * 40,
        0,
        "ci",
    )
    assert (
        f"### CI results for [`{'a' * 8}`]({ci_comments.COMMIT_URL}{'a' * 40})" in body
    )
    assert "comment `/rerun` to re-check" in body
    failed_pos, passed_pos = body.find("<details open>"), body.find("<summary>✅")
    assert 0 < failed_pos < passed_pos
    assert "hook-a....Passed" in body and "````text" in body
    assert "Check harness: master `.gitcode` @ [11111111](u)" in body


def test_comment_gitcode_note_uses_tree_link():
    note = (
        f"This PR updates `.gitcode`, but the checks ran the trusted master copy at "
        f"{ci_comments.tree_link('f' * 40)}. "
        "Ask a `.gitcode` owner to comment `/ci` to re-check with this PR's harness."
    )
    body = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [note], "b" * 64, "c" * 40, 0, "ci"
    )
    assert note in body and f"{ci_comments.TREE_URL}{'f' * 40}/.gitcode" in body


def test_vet_output_redactions():
    vetted = ci_comments.vet_output(
        "pip install x\n"
        "http_proxy=http://proxy.corp.example:8080\n"
        "MY_API_KEY=supersecret\n"
        "fetch http://user:pass@mirror.internal/repo.git\n"
        "clean line stays"
    )
    assert "proxy.corp.example" not in vetted and "http_proxy=***" in vetted
    assert "supersecret" not in vetted and "MY_API_KEY=***" in vetted
    assert "user:pass" not in vetted and "***:***@mirror.internal" in vetted
    assert "pip install x" in vetted and "clean line stays" in vetted


def test_tree_vs_commit_link_forms():
    assert (
        ci_comments.tree_link("d" * 40)
        == f"[{'d' * 8}]({ci_comments.TREE_URL}{'d' * 40}/.gitcode)"
    )
    assert (
        ci_comments.commit_link("e" * 40)
        == f"[{'e' * 8}]({ci_comments.COMMIT_URL}{'e' * 40})"
    )


# --- comment lifecycle --------------------------------------------------------


def bot_comment(cid, login, body):
    return {"id": cid, "user": {"login": login}, "body": body}


def test_ci_results_post_fresh_by_default():
    """The default mode posts a fresh comment and never edits: the platform
    offers no comment pinning, so an in-place update would leave the results
    folded away in a long thread with no notification."""
    client = FakeClient()
    own = bot_comment(11, "bot", "<!-- gvirt-ci-bot:v:sha -->")
    ci_comments.post_comment(client, 653, [own], "RESULTS", "post", "a" * 40)
    assert client.posted == [(653, "RESULTS")] and not client.patched


def test_replace_mode_edits_own_newest_comment_in_place():
    """The placeholder flow: the placeholder (posted on PR creation, so it
    sits right under the description) is this account's own newest comment;
    each check edits the results into it. Greatest id wins, and another
    account's newer comment never becomes the target (author-only edits)."""
    client = FakeClient()
    older = bot_comment(11, "bot", "<!-- gvirt-ci-bot:v:sha -->")
    newer = bot_comment(12, "bot", "<!-- gvirt-ci-bot:w:sha -->")
    alien = bot_comment(44, "svc-bot", "<!-- gvirt-ci-bot:x:sha -->")
    ci_comments.post_comment(
        client, 653, [newer, alien, older], "NEW", "replace", "a" * 40
    )
    assert client.patched == [(12, "NEW")] and not client.posted


def test_replace_mode_posts_when_account_owns_no_comment():
    client = FakeClient()
    alien = bot_comment(44, "svc-bot", "<!-- gvirt-ci-bot:x:sha -->")
    ci_comments.post_comment(client, 653, [alien], "NEW", "replace", "a" * 40)
    assert client.posted == [(653, "NEW")] and not client.patched


def test_replace_mode_falls_back_to_posting_when_edit_fails():
    """The platform lets only a comment's author edit it, and the edit can
    fail (a race with a concurrent delete, say): the results must still be
    delivered, not lost."""
    client = FakeClient(patch_ok=False)
    own = bot_comment(11, "bot", "<!-- gvirt-ci-bot:v:sha -->")
    ci_comments.post_comment(client, 653, [own], "NEW", "replace", "a" * 40)
    assert client.posted == [(653, "NEW")]


def test_find_bot_comments_across_generations():
    """The replace target is picked only from marker-bearing comments, so
    human comments never enter the candidate set and any bot generation's
    marker comment does."""
    plain = {"id": 33, "user": {"login": "human"}, "body": "human review comment"}
    legacy = bot_comment(
        11, "bot", "### CI results ...\n<!-- gvirt-ci-bot:oldver:oldsha -->"
    )
    newest = bot_comment(22, "bot", "<!-- gvirt-ci-bot:another:sha -->")
    assert ci_comments.find_bot_comments([plain, legacy, newest]) == [legacy, newest]


def test_instance_lock_admits_one_scan_at_a_time(tmp_path):
    """Two overlapping scans both judge a PR not-fresh before either posts
    (the comment-listing race that burst-posted duplicates with the old
    bot) — the lock must admit exactly one holder and release on close."""
    first = pr_ci_bot.acquire_instance_lock(tmp_path)
    assert first is not None
    assert pr_ci_bot.acquire_instance_lock(tmp_path) is None
    first.close()
    third = pr_ci_bot.acquire_instance_lock(tmp_path)
    assert third is not None
    third.close()


def test_base_is_stale(tmp_path):
    """A failed check plus an old base earns the author a rebase nudge: the
    depth-1 head fetch grafts the tip parentless, so the helper re-fetches
    bounded-deeper and asks ancestry — old bases are stale, bases carrying
    the current master tip are not."""
    import subprocess

    def sh(*cmd, cwd=None):
        subprocess.run(cmd, cwd=cwd, check=True, capture_output=True)

    def rev(cwd):
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    fork = tmp_path / "fork"
    fork.mkdir()
    sh("git", "init", "-q", "-b", "master", str(fork))
    sh("git", "config", "user.email", "t@t", cwd=fork)
    sh("git", "config", "user.name", "t", cwd=fork)
    (fork / "f").write_text("base\n")
    sh("git", "add", ".", cwd=fork)
    sh("git", "commit", "-qm", "base", cwd=fork)
    sh("git", "checkout", "-qb", "old", cwd=fork)
    (fork / "g").write_text("pr\n")
    sh("git", "add", ".", cwd=fork)
    sh("git", "commit", "-qm", "pr", cwd=fork)
    sh("git", "checkout", "-q", "master", cwd=fork)
    (fork / "f").write_text("master-moved\n")
    sh("git", "commit", "-qam", "master moved", cwd=fork)
    master_sha = rev(fork)
    sh("git", "checkout", "-qb", "fresh", "master", cwd=fork)
    (fork / "h").write_text("pr2\n")
    sh("git", "add", ".", cwd=fork)
    sh("git", "commit", "-qm", "pr2", cwd=fork)

    refs = tmp_path / "ci-refs.git"
    subprocess.run(
        ["git", "init", "-q", "--bare", str(refs)], check=True, capture_output=True
    )
    for ref in ("old", "fresh"):
        ci_harness.fetch_ref(refs, str(fork), ref, f"refs/prbot/pr-{ref}", shallow=True)
    assert (
        ci_harness.base_is_stale(
            refs, str(fork), "old", "refs/prbot/pr-old", master_sha
        )
        is True
    )
    assert (
        ci_harness.base_is_stale(
            refs, str(fork), "fresh", "refs/prbot/pr-fresh", master_sha
        )
        is False
    )


def test_stale_reason_names_the_mismatched_marker_fields():
    """The re-check diagnostic: a same-head comment whose version differs
    (a new bot build re-verifying by design) must be named as such, not
    left to look like a fresh PR head."""
    body = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 0, "ci"
    )
    own = bot_comment(11, "bot", body)
    version = ci_comments.BOT_TAG_RE.search(body).group("version")
    assert version != "deadbeef1234"
    reason = ci_comments.stale_reason(
        [own], "a" * 40, "deadbeef1234", "b" * 64, 0, "ci"
    )
    assert reason and f"version {version}!=deadbeef1234" in reason
    assert ci_comments.stale_reason([own], "z" * 40, version, "b" * 64, 0, "ci") is None
    assert ci_comments.stale_reason([], "a" * 40, version, "b" * 64, 0, "ci") is None


def test_freshness_acknowledges_another_bot_account():
    """Cross-instance convergence: a fresh verdict posted by one bot account
    is acknowledged by any other instance, instead of every account
    re-checking and duplicating the results."""
    body = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 0, "ci"
    )
    other = bot_comment(11, "cibot1", body)
    assert (
        ci_comments.find_fresh_comment([other], "a" * 40, "b" * 64, 0, "ci") is not None
    )
    # A differing version still re-verifies: the other instance runs a
    # different build, and the marker records which one checked.
    stale = bot_comment(12, "cibot1", body.replace(ci_comments.BOT_VERSION, "a" * 12))
    assert ci_comments.find_fresh_comment([stale], "a" * 40, "b" * 64, 0, "ci") is None


def test_client_login_override_and_resolution_failure(monkeypatch):
    """--login supplies the account for tokens whose GET /user is
    scope-blocked; a failed resolution records why, so the startup warning
    can tell the operator exactly what to fix instead of silently degrading
    replace mode."""
    monkeypatch.setattr(
        ci_client.GitCodeClient, "get", lambda self, path: {"login": "from-api"}
    )
    assert ci_client.GitCodeClient("t").login == "from-api"
    assert ci_client.GitCodeClient("t", login="manual").login == "manual"

    def boom(self, path):
        raise ci_client.requests.HTTPError("403 Forbidden")

    monkeypatch.setattr(ci_client.GitCodeClient, "get", boom)
    failed = ci_client.GitCodeClient("t")
    assert failed.login is None and "403" in failed.login_error


def test_freshness_matches_the_recorded_715_marker(monkeypatch):
    """Regression pin with the exact marker the deployed bot recorded on
    !715 (head 2064002b, trusted run, harness digest f78dcfe7), carried
    forward through each marker-format extension (the /pytest request
    field): a run with the same version, digest, request, suite and
    pytest request must skip — if a manual rerun re-checks, one of those
    inputs differs, not the matching logic."""
    sha = "2064002bb2b477c95232f30c14d5a7d2e3b80a40"
    digest = "f78dcfe7ea910545f06a754dd7a0b787ca528b0d3cedd8c712d7daaee0f56e6a"
    marker = f"abffe439ca84:{sha}:{digest}:{sha}:0:ci:0"
    comment = {
        "id": 203164004,
        "user": {"login": "lulina2"},
        "body": f"### CI results for [`{sha[:8]}`]\n<!-- gvirt-ci-bot:{marker} -->",
    }
    monkeypatch.setattr(ci_comments, "BOT_VERSION", "abffe439ca84")
    assert ci_comments.find_fresh_comment([comment], sha, digest, 0, "ci") is not None
    assert ci_comments.find_fresh_comment([comment], sha, digest, 0, "ci", 1) is None
    assert (
        ci_comments.stale_reason([comment], sha, "abffe439ca84", digest, 0, "ci")
        is None
    )
    assert "pytest request 0!=1" in ci_comments.stale_reason(
        [comment], sha, "abffe439ca84", digest, 0, "ci", 1
    )


# --- derived config and definition drift -------------------------------------


def test_derive_config_absolutizes_relative_references(tmp_path):
    import yaml

    tree = tmp_path / "cfgtree"
    (tree / ".gitcode/hooks").mkdir(parents=True)
    (tree / "xlite").mkdir()
    (tree / ".gitcode/hooks/h.py").write_text("x\n")
    (tree / "xlite/pyproject.toml").write_text("[tool.ruff]\n")
    config = tree / "xlite/.pre-commit-config.yaml"
    config.write_text(
        "repos:\n"
        "  - repo: local\n"
        "    hooks:\n"
        "      - id: a\n"
        "        name: a\n"
        "        entry: python3 .gitcode/hooks/h.py --flag\n"
        "        args: [--config-file=xlite/pyproject.toml]\n"
        "        files: ^xlite/xlite/.+\\.py$\n"
        "  - repo: https://github.com/pre-commit/pre-commit-hooks\n"
        "    rev: v6.0.0\n"
        "    hooks:\n"
        "      - id: trailing-whitespace\n"
    )
    derived = yaml.safe_load(run_static_checks.derive_config(config).read_text())
    hook = derived["repos"][0]["hooks"][0]
    assert str((tree / ".gitcode/hooks/h.py").resolve()) in hook["entry"]
    assert "--flag" in hook["entry"]
    assert str((tree / "xlite/pyproject.toml").resolve()) in hook["args"][0]
    assert hook["files"] == "^xlite/xlite/.+\\.py$"
    assert derived["repos"][1]["repo"].endswith("pre-commit-hooks")


def definition_tree(
    tmp_path,
    name,
    pyproject="[project]\nname = 'x'\n\n[tool.ruff]\nline-length = 120\n\n[tool.mypy]\nignore_missing_imports = true\n",
):
    root = tmp_path / name
    (root / "xlite").mkdir(parents=True)
    (root / ".gitcode/hooks").mkdir(parents=True)
    (root / "xlite/.clang-format").write_text("base\n")
    (root / "xlite/pyproject.toml").write_text(pyproject)
    return root


def test_drift_identical_trees_clean(tmp_path):
    own = definition_tree(tmp_path, "own")
    checked = definition_tree(tmp_path, "checked")
    assert check_definition_drift.definition_drift(checked, own) == []


def test_drift_rule_file_change_detected(tmp_path):
    own = definition_tree(tmp_path, "own")
    checked = definition_tree(tmp_path, "checked")
    (checked / "xlite/.clang-format").write_text("relaxed\n")
    assert "xlite/.clang-format" in check_definition_drift.definition_drift(
        checked, own
    )


def test_drift_tool_section_change_detected(tmp_path):
    own = definition_tree(tmp_path, "own")
    checked = definition_tree(tmp_path, "checked")
    (checked / "xlite/pyproject.toml").write_text(
        "[project]\nname = 'x'\n\n[tool.ruff]\nline-length = 200\n\n[tool.mypy]\nignore_missing_imports = true\n"
    )
    assert (
        "xlite/pyproject.toml [tool.ruff]"
        in check_definition_drift.definition_drift(checked, own)
    )


NESTED_PYPROJECT = (
    "[project]\nname = 'x'\n\n[tool.ruff]\nline-length = 120\n\n"
    "[tool.ruff.lint]\nselect = ['E', 'F']\n\n"
    "[tool.ruff.lint.per-file-ignores]\n'tests/*' = ['F401']\n\n"
    "[tool.mypy]\nignore_missing_imports = true\n"
)


def test_drift_nested_subtable_change_detected(tmp_path):
    """The real rules live in [tool.ruff.lint] / [tool.ruff.lint.per-file-ignores];
    a nested header must not close the section collection."""
    own = definition_tree(tmp_path, "own", pyproject=NESTED_PYPROJECT)
    checked = definition_tree(tmp_path, "checked", pyproject=NESTED_PYPROJECT)
    (checked / "xlite/pyproject.toml").write_text(
        NESTED_PYPROJECT.replace(
            "select = ['E', 'F']", "select = ['E', 'F']\nignore = ['F401', 'E7']"
        )
    )
    assert check_definition_drift.definition_drift(checked, own) == [
        "xlite/pyproject.toml [tool.ruff]"
    ]


def test_drift_nested_subtable_identical_clean(tmp_path):
    own = definition_tree(tmp_path, "own", pyproject=NESTED_PYPROJECT)
    checked = definition_tree(tmp_path, "checked", pyproject=NESTED_PYPROJECT)
    assert check_definition_drift.definition_drift(checked, own) == []


def test_drift_foreign_section_unaffected_by_nested_collection(tmp_path):
    """Collecting nested subtables must not drag [tool.mypy] into the
    [tool.ruff] slice or vice versa."""
    own = definition_tree(tmp_path, "own", pyproject=NESTED_PYPROJECT)
    checked = definition_tree(tmp_path, "checked", pyproject=NESTED_PYPROJECT)
    (checked / "xlite/pyproject.toml").write_text(
        NESTED_PYPROJECT.replace(
            "ignore_missing_imports = true", "ignore_missing_imports = false"
        )
    )
    drift = check_definition_drift.definition_drift(checked, own)
    assert "xlite/pyproject.toml [tool.mypy]" in drift
    assert "xlite/pyproject.toml [tool.ruff]" not in drift


def test_drift_array_of_tables_header_collected(tmp_path):
    """[[tool.mypy.overrides]] array-of-tables headers are headers too —
    bracket-stripped matching keeps them inside the slice even when they
    sit flush against the previous section."""
    aot = (
        NESTED_PYPROJECT
        + "[[tool.mypy.overrides]]\nmodule = 'a.*'\nwarn_unused_ignores = true\n"
    )
    own = definition_tree(tmp_path, "own", pyproject=aot)
    checked = definition_tree(tmp_path, "checked", pyproject=aot)
    (checked / "xlite/pyproject.toml").write_text(
        aot.replace("warn_unused_ignores = true", "warn_unused_ignores = false")
    )
    assert (
        "xlite/pyproject.toml [tool.mypy]"
        in check_definition_drift.definition_drift(checked, own)
    )


def test_drift_array_of_tables_sibling_not_collected(tmp_path):
    """Content under a sibling [[tool.mypy_pack]] table lies outside the
    [tool.mypy] slice — editing it does not trip the [tool.mypy] freeze."""
    aot = NESTED_PYPROJECT + "[[tool.mypy_pack]]\nmodule = 'a.*'\n"
    own = definition_tree(tmp_path, "own", pyproject=aot)
    checked = definition_tree(tmp_path, "checked", pyproject=aot)
    (checked / "xlite/pyproject.toml").write_text(
        aot.replace("module = 'a.*'", "module = 'b.*'")
    )
    assert check_definition_drift.definition_drift(checked, own) == []


def test_drift_packaging_only_pyproject_edit_allowed(tmp_path):
    own = definition_tree(tmp_path, "own")
    checked = definition_tree(tmp_path, "checked")
    (checked / "xlite/pyproject.toml").write_text(
        "[project]\nname = 'y'\n\n[tool.ruff]\nline-length = 120\n\n[tool.mypy]\nignore_missing_imports = true\n"
    )
    assert (
        "xlite/pyproject.toml [tool.ruff]"
        not in check_definition_drift.definition_drift(checked, own)
    )


def test_drift_planted_ruff_toml_detected(tmp_path):
    own = definition_tree(tmp_path, "own")
    checked = definition_tree(tmp_path, "checked")
    (checked / "xlite/.ruff.toml").write_text("line-length = 80\n")
    assert "xlite/.ruff.toml" in check_definition_drift.definition_drift(checked, own)


def test_drift_planted_nested_configs_detected(tmp_path):
    """Discovery reads rule files nearest-up from each checked file, so any
    plantable path matters — not just the top-level ones."""
    own = definition_tree(tmp_path, "own")
    checked = definition_tree(tmp_path, "checked")
    (checked / "xlite/csrc").mkdir()
    (checked / "xlite/csrc/.clang-format").write_text("relaxed\n")
    (checked / "xlite/tests").mkdir()
    (checked / "xlite/tests/.ruff.toml").write_text("line-length = 80\n")
    (checked / "xlite/tests/pyproject.toml").write_text("[tool.ruff]\n")
    drift = check_definition_drift.definition_drift(checked, own)
    assert "xlite/csrc/.clang-format" in drift
    assert "xlite/tests/.ruff.toml" in drift
    assert "xlite/tests/pyproject.toml" in drift


def test_drift_nested_config_matching_trusted_copy_clean(tmp_path):
    own = definition_tree(tmp_path, "own")
    checked = definition_tree(tmp_path, "checked")
    (own / "xlite/csrc").mkdir()
    (checked / "xlite/csrc").mkdir()
    (own / "xlite/csrc/.clang-format").write_text("owner-approved\n")
    (checked / "xlite/csrc/.clang-format").write_text("owner-approved\n")
    assert check_definition_drift.definition_drift(checked, own) == []


def test_drift_nested_config_mismatched_with_trusted_copy_detected(tmp_path):
    own = definition_tree(tmp_path, "own")
    checked = definition_tree(tmp_path, "checked")
    (own / "xlite/csrc").mkdir()
    (checked / "xlite/csrc").mkdir()
    (own / "xlite/csrc/.clang-format").write_text("owner-approved\n")
    (checked / "xlite/csrc/.clang-format").write_text("relaxed\n")
    assert "xlite/csrc/.clang-format" in check_definition_drift.definition_drift(
        checked, own
    )


def test_drift_planted_clang_format_alt_name_and_codespellignore_detected(tmp_path):
    """clang-format also discovers _clang-format, and codespell gains
    per-directory codespellignore discovery in releases newer than the
    pinned 2.4.3 — both names are frozen so a tool bump cannot open the
    nearest-up hole."""
    own = definition_tree(tmp_path, "own")
    checked = definition_tree(tmp_path, "checked")
    (checked / "xlite/csrc").mkdir()
    (checked / "xlite/csrc/_clang-format").write_text("relaxed\n")
    (checked / "xlite/csrc/codespellignore").write_text("exampleword\n")
    drift = check_definition_drift.definition_drift(checked, own)
    assert "xlite/csrc/_clang-format" in drift
    assert "xlite/csrc/codespellignore" in drift


# --- client pagination -------------------------------------------------------


def test_pagination_pulls_every_page_and_preserves_params():
    client = ci_client.GitCodeClient.__new__(ci_client.GitCodeClient)
    client.session = FakeSession([[{"n": 1}, {"n": 2}], [{"n": 3}]])
    paged = client.get_paged("/pulls", params={"state": "open"}, per_page=2)
    assert [g["n"] for g in paged] == [1, 2, 3]
    assert all(c and c.get("state") == "open" for c in client.session.calls)


# --- harness output shaping ---------------------------------------------------


def test_static_output_shows_failed_sections_only():
    out = "trim trailing whitespace....Passed\nruff check....Failed\nb1\ngit check....Passed\n"
    assert run_ci_checks.static_output(out) == "b1"


def test_hook_names_sanitized_for_comment_tables():
    """A PR can shape pre-commit output lines; the hook names built from them
    must not carry backticks or pipes into a posted table row."""
    out = "evil` | forged | row....Failed\nboom\n"
    names = [name for name, _, _ in run_ci_checks.hook_sections(out)]
    assert names == ["evil forged row"]


def test_default_timeouts():
    assert run_ci_checks.timeout(run_ci_checks.DEFAULT_CONFIG, "static") == 1800
    assert run_ci_checks.timeout(run_ci_checks.DEFAULT_CONFIG, "pytest") == 1800
    assert "pytest" in run_ci_checks.ALL_CHECKS


def test_run_device_tests_pytest_phase(monkeypatch, tmp_path):
    """The /pytest-requested phase runs the repo's stable kernel gate
    (tests/kernels, one xdist worker per visible NPU) against the freshly
    built package, as its own check row after the accuracy tests."""
    wt = tmp_path / "wt"
    wt.mkdir()
    monkeypatch.setattr(run_ci_checks, "build_xlite", lambda *a: ("", 0))
    commands = []

    def fake_run_cmd(cmd, cwd, timeout, env=None):
        commands.append((cmd, cwd, timeout))
        if "-c" in cmd:  # the binding contract bootstrap
            return "contract wrappers probed", 0
        if "run_accuracy.sh" in str(cmd):
            return "All accuracy tests PASSED!", 0
        assert cmd == [sys.executable, "-m", "pytest", "tests/kernels", "-n", "auto"]
        return "12 passed in 30s", 0

    monkeypatch.setattr(run_ci_checks, "run_cmd", fake_run_cmd)
    checks = run_ci_checks.run_device_tests(
        wt, {}, run_ci_checks.DEFAULT_CONFIG, with_pytest=True
    )
    assert [(c["name"], c["status"]) for c in checks] == [
        ("binding contract", "passed"),
        ("accuracy tests", "passed"),
        ("pytest kernel tests", "passed"),
    ]
    _, pytest_cwd, pytest_timeout = commands[-1]
    assert pytest_cwd == wt / "xlite"
    assert pytest_timeout == 1800

    # Without the request the phase never launches (exact-element match:
    # a tmp_path under pytest-of- embeds "pytest" in the other commands'
    # path arguments).
    commands.clear()
    checks = run_ci_checks.run_device_tests(
        wt, {}, run_ci_checks.DEFAULT_CONFIG, with_pytest=False
    )
    assert [c["name"] for c in checks] == ["binding contract", "accuracy tests"]
    assert not any("pytest" in cmd for cmd, _, _ in commands)

    # A failed PR build fails every device check, pytest included.
    monkeypatch.setattr(run_ci_checks, "build_xlite", lambda *a: ("boom", 1))
    checks = run_ci_checks.run_device_tests(
        wt, {}, run_ci_checks.DEFAULT_CONFIG, with_pytest=True
    )
    assert [(c["name"], c["status"], c["note"]) for c in checks] == [
        ("binding contract", "failed", "PR build failed"),
        ("accuracy tests", "failed", "PR build failed"),
        ("pytest kernel tests", "failed", "PR build failed"),
    ]


# --- comment hardening --------------------------------------------------------


def test_comment_note_vetted_and_single_line():
    checks = [
        ci_harness.Check(
            "xlite static checks",
            "failed",
            "",
            "failed hooks: `x` | piped\nGITCODE_TOKEN=leaked\nmore",
        ),
    ]
    body = ci_comments.build_comment(
        "a" * 40, checks, "h", [], "b" * 64, "c" * 40, 0, "ci"
    )
    assert "leaked" not in body
    assert (
        "| xlite static checks | ❌ Failed — failed hooks: `x` piped GITCODE_TOKEN=*** more |"
        in body
    )


def test_comment_unknown_status_fails_closed():
    checks = [ci_harness.Check("mystery", "corrupted-json-status", "out", "")]
    body = ci_comments.build_comment(
        "a" * 40, checks, "h", [], "b" * 64, "c" * 40, 0, "ci"
    )
    assert "❌ Failed" in body  # rendered as failed, no KeyError
    assert "comment `/rerun` to re-check" in body  # counted as a failure for the tip


def test_comment_carries_collapsed_ci_commands_reminder():
    body = ci_comments.build_comment(
        "a" * 40, sample_checks(), "h", [], "b" * 64, "c" * 40, 0, "ci"
    )
    start = body.find("<summary>CI commands</summary>")
    assert 0 < start < body.find("<details open>")  # after the harness line
    block = body[start : body.find("</details>", start)]
    assert "`/ci`" in block and "`/ci all`" in block and "`/rerun`" in block
    assert "`/pytest`" in block and "tests/kernels" in block
    assert "<details open>" not in block  # the reminder stays collapsed


# --- clang-tidy verdict cache ------------------------------------------------


def tidy_hook(monkeypatch, root):
    """The hook bound to a fake checked tree; XLITE_ROOT/TIDY_CONFIG are
    module constants computed from cwd at import, so rebind them."""
    import hooks.run_clang_tidy as tidy

    monkeypatch.setattr(tidy, "XLITE_ROOT", root / "xlite")
    monkeypatch.setattr(tidy, "TIDY_CONFIG", root / "xlite" / ".clang-tidy")
    return tidy


def tidy_tree(tmp_path, name, csrc_body="int main() {}\n", config="Checks: -*\n"):
    root = tmp_path / name
    (root / "xlite" / "csrc" / "kernels").mkdir(parents=True)
    (root / "xlite" / "csrc" / "op.cpp").write_text(csrc_body)
    (root / "xlite" / "csrc" / "kernels" / "k.h").write_text("// skipped\n")
    (root / "xlite" / ".clang-tidy").write_text(config)
    (root / "xlite" / "build").mkdir()
    # Compile database as the build generates it: absolute per-tree paths.
    (root / "xlite" / "build" / "compile_commands.json").write_text(
        f'[{{"directory": "{root}/xlite", "command": "clang++ -I{root}/xlite/csrc op.cpp"}}]'
    )
    (root / "xlite" / "build" / "aclrtlaunch_all.h").write_text("// generated\n")
    return root


def test_tidy_cache_key_is_content_addressed(monkeypatch, tmp_path):
    """Identical content in two different worktrees (the cross-PR case) must
    share one verdict: absolute per-tree paths normalize away."""
    root_a = tidy_tree(tmp_path, "a")
    root_b = tidy_tree(tmp_path, "b")

    monkeypatch.chdir(root_a)
    tidy = tidy_hook(monkeypatch, root_a)
    key_a = tidy.cache_key("tidy 22.1.8")
    monkeypatch.chdir(root_b)
    tidy_hook(monkeypatch, root_b)
    key_b = tidy.cache_key("tidy 22.1.8")
    assert key_a and key_a == key_b


def test_tidy_cache_key_busts_on_content_config_and_version(monkeypatch, tmp_path):
    root = tidy_tree(tmp_path, "a")
    monkeypatch.chdir(root)
    tidy = tidy_hook(monkeypatch, root)
    base = tidy.cache_key("tidy 22.1.8")
    assert base

    (root / "xlite" / "csrc" / "op.cpp").write_text("int changed() {}\n")
    assert tidy.cache_key("tidy 22.1.8") != base
    assert tidy.cache_key("tidy 22.1.8") == tidy.cache_key("tidy 22.1.8")

    (root / "xlite" / "csrc" / "op.cpp").write_text("int main() {}\n")
    (root / "xlite" / ".clang-tidy").write_text("Checks: bugprone-*\n")
    assert tidy.cache_key("tidy 22.1.8") != base
    (root / "xlite" / ".clang-tidy").write_text("Checks: -*\n")
    assert tidy.cache_key("tidy 22.2.0") != base
    assert tidy.cache_key("tidy 22.1.8") == base


def test_tidy_analysis_files_skip_kernels(monkeypatch, tmp_path):
    root = tidy_tree(tmp_path, "a")
    tidy = tidy_hook(monkeypatch, root)
    names = [p.name for p in tidy.analysis_files()]
    assert "op.cpp" in names and "k.h" not in names


def test_tidy_analysis_files_match_hook_filter(monkeypatch, tmp_path):
    """The verdict-cache gate needs the exact file set pre-commit passes:
    every non-kernel csrc C/C++ file, headers included (a glob that missed
    .h files made every full run miss the cache)."""
    root = tidy_tree(tmp_path, "a")
    (root / "xlite" / "csrc" / "base.h").write_text("#pragma once\n")
    tidy = tidy_hook(monkeypatch, root)
    names = sorted(p.name for p in tidy.analysis_files())
    assert names == ["base.h", "op.cpp"]


def test_tidy_verdict_cache_roundtrip_and_lru(monkeypatch, tmp_path):
    import os

    tidy = tidy_hook(monkeypatch, tmp_path)
    store = tmp_path / "cache"
    store.mkdir()
    key = "k" * 64
    tidy.store_verdict(store, key, False, "findings text")
    entry = tidy.load_verdict(store, key)
    assert entry and entry["clean"] is False and entry["output"] == "findings text"

    tidy.store_verdict(store, "c" * 64, True, "")
    assert tidy.load_verdict(store, "c" * 64)["clean"] is True
    assert tidy.load_verdict(store, "x" * 64) is None

    # Distinct mtimes: the tmpfs the suite runs on ties same-second writes.
    for i in range(tidy.CACHE_CAP + 2):
        name = f"{i:064d}"
        tidy.store_verdict(store, name, True, "")
        os.utime(store / f"{name}.json", (1000 + i, 1000 + i))
    os.utime(store / f"{key}.json", (1, 1))  # oldest
    tidy.store_verdict(store, "z" * 64, True, "")
    assert len(list(store.glob("*.json"))) == tidy.CACHE_CAP
    assert tidy.load_verdict(store, key) is None  # oldest evicted


def test_tidy_verdict_store_gated_on_full_analysis_set(monkeypatch, tmp_path):
    """A run over a file subset must not store a verdict under the full-set
    key: it would answer for files it never analyzed on the next full run
    (round-2 review: the store lacked the load path's full-set gate)."""
    root = tidy_tree(tmp_path, "a")
    (root / "xlite" / "csrc" / "base.h").write_text("#pragma once\n")
    (root / "xlite" / "CMakeLists.txt").write_text("")
    monkeypatch.chdir(root)
    tidy = tidy_hook(monkeypatch, root)
    store = tmp_path / "cache"
    monkeypatch.setenv(tidy.TIDY_CACHE_ENV, str(store))
    monkeypatch.setattr(tidy, "ensure_build_tree", lambda: True)
    monkeypatch.setattr(tidy, "tidy_version", lambda: "tidy 22.1.8")
    monkeypatch.setattr(tidy, "cache_key", lambda version: "k" * 64)
    monkeypatch.setattr(tidy, "analyze", lambda files: (True, ""))
    full = [str(p) for p in tidy.analysis_files()]

    monkeypatch.setattr(sys, "argv", ["run_clang_tidy.py", *full[:1]])
    assert tidy.main() == 0
    assert tidy.load_verdict(store, "k" * 64) is None

    monkeypatch.setattr(sys, "argv", ["run_clang_tidy.py", *full])
    assert tidy.main() == 0
    assert tidy.load_verdict(store, "k" * 64)["clean"] is True


def test_tidy_findings_are_worktree_relative(monkeypatch, tmp_path):
    """clang-tidy prints the compile database's absolute paths; the verdict
    cache is shared across worktrees, so the findings text must never embed
    this worktree's path (a cache hit would post the populating worktree's
    paths under another head — seen live on PR !705)."""

    class FakeProc:
        returncode = 0
        stderr = ""

        def __init__(self, stdout):
            self.stdout = stdout

    root = tidy_tree(tmp_path, "a")
    monkeypatch.chdir(root)
    tidy = tidy_hook(monkeypatch, root)

    def fake_run(cmd, cwd=None, capture_output=True, text=True, check=False):
        # The real clang-tidy prints paths under this worktree's xlite root.
        return FakeProc(
            f"{tidy.XLITE_ROOT}/csrc/op.cpp:41:23: warning: C-style casts are "
            "discouraged; use static_cast [modernize-avoid-c-style-cast]\n"
        )

    monkeypatch.setattr(tidy.subprocess, "run", fake_run)
    clean_a, findings_a = tidy.analyze(tidy.analysis_files())
    assert not clean_a
    assert "csrc/op.cpp:41:23: warning" in findings_a
    assert f"{root}/xlite/" not in findings_a

    # Identical content in a second worktree produces byte-identical text:
    # the cache entry it stores carries no trace of either path.
    root_b = tidy_tree(tmp_path, "b")
    monkeypatch.chdir(root_b)
    monkeypatch.setattr(tidy, "XLITE_ROOT", root_b / "xlite")
    monkeypatch.setattr(tidy, "TIDY_CONFIG", root_b / "xlite" / ".clang-tidy")
    clean_b, findings_b = tidy.analyze(tidy.analysis_files())
    assert not clean_b and findings_b == findings_a


# --- process_pr integration -------------------------------------------------


def patch_log(monkeypatch, sink=None) -> None:
    """Point every module's log at the sink: the four bot modules each bind
    log by from-import, so patching one module's name misses the other
    modules' calls."""
    if sink is None:
        sink = lambda msg: None
    for module in (ci_client, ci_comments, ci_harness, pr_ci_bot):
        monkeypatch.setattr(module, "log", sink)


def run_process_pr(monkeypatch, tmp_path, comments, checks, stale_base=False):
    """Drive process_pr end-to-end with every heavyweight collaborator
    faked — no git, no network, no harness — for an untrusted author so
    the master-copy path runs. Returns the captured log lines."""
    logs = []
    patch_log(monkeypatch, logs.append)
    monkeypatch.setattr(pr_ci_bot, "fetch_ref", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(pr_ci_bot, "prepare_worktree", lambda *a, **k: tmp_path / "wt")
    monkeypatch.setattr(pr_ci_bot, "remove_worktree", lambda *a, **k: None)
    monkeypatch.setattr(
        pr_ci_bot, "run_harness", lambda script, wt, args, with_pytest=False: checks
    )
    monkeypatch.setattr(pr_ci_bot, "base_is_stale", lambda *a, **k: stale_base)
    client = FakeClient()
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_comments = lambda n: comments
    client.get_pr_files = lambda n: []
    args = argparse.Namespace(
        local_test=True,
        dry_run=True,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="post",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": "someone"},
        "head": {"repo": {"full_name": "fork/repo"}, "ref": "branch"},
    }
    master = {
        "owners": {"lulina1"},
        "digest": "d" * 64,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    return logs


def test_process_pr_nudge_survives_check_objects(tmp_path, monkeypatch):
    """The rebase nudge must read Check objects as attributes: any()
    evaluates on every run — green or failed — so a subscript crashed
    every entry pass after the harness completed, eating the results
    comment (the live !712 local-test crash)."""
    checks = [ci_harness.Check("xlite static checks", "failed", "boom")]
    logs = run_process_pr(monkeypatch, tmp_path, [], checks, stale_base=True)
    assert any("Rebase onto the latest master" in line for line in logs)
    assert any("dry run, comment would be:" in line for line in logs)


def test_process_pr_fetches_head_from_the_upstream_merge_request_ref(
    monkeypatch, tmp_path
):
    """The head never comes from the contributor's fork: a private fork's
    URL makes an anonymous fetch block on a credential prompt. The
    upstream's merge-request ref is public instead, so the PR payload's
    head repo/ref are not read at all."""
    calls = []

    def record_fetch(*a, **k):
        calls.append(a)
        return "b" * 40

    monkeypatch.setattr(pr_ci_bot, "fetch_ref", record_fetch)
    monkeypatch.setattr(pr_ci_bot, "prepare_worktree", lambda *a, **k: tmp_path / "wt")
    monkeypatch.setattr(pr_ci_bot, "remove_worktree", lambda *a, **k: None)
    monkeypatch.setattr(
        pr_ci_bot,
        "run_harness",
        lambda script, wt, args, with_pytest=False: sample_checks(),
    )
    monkeypatch.setattr(pr_ci_bot, "base_is_stale", lambda *a, **k: False)
    client = FakeClient()
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_comments = lambda n: []
    client.get_pr_files = lambda n: []
    args = argparse.Namespace(
        local_test=True,
        dry_run=True,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="post",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": "someone"},
        "head": {},
    }
    master = {
        "owners": {"lulina1"},
        "digest": "d" * 64,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    assert len(calls) == 1
    _, url, ref, local_ref = calls[0][:4]
    assert url == "https://gitcode.example/openeuler/GVirt.git"
    assert ref == "refs/merge-requests/712/head"
    assert local_ref == "refs/prbot/pr-712"


def test_process_pr_posts_one_fetch_error_comment_per_head(monkeypatch, tmp_path):
    """A failed head fetch tells the PR author instead of skipping
    silently — one comment per head under advance delivery: the retrying
    scan edits the same comment in place instead of posting again."""
    logs = []
    patch_log(monkeypatch, logs.append)

    def unreachable(*a, **k):
        raise RuntimeError(
            "git fetch https://gitcode.example/openeuler/GVirt.git: "
            "fatal: could not read Username: terminal prompts disabled"
        )

    monkeypatch.setattr(pr_ci_bot, "fetch_ref", unreachable)
    client = FakeClient()
    thread = []
    client.get_pr_comments = lambda n: list(thread)
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_files = lambda n: []
    args = argparse.Namespace(
        local_test=True,
        dry_run=False,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="advance",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": "someone"},
        "head": {"repo": None},
    }
    master = {
        "owners": {"lulina1"},
        "digest": "d" * 64,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    assert len(client.posted) == 1
    body = client.posted[0][1]
    assert "❌ Head fetch failed" in body
    assert "terminal prompts disabled" in body
    marker = ci_comments.bot_marker(body)
    assert marker and marker.group("digest") == ci_comments.TIMEOUT_DIGEST
    assert marker.group("sha") == "b" * 40

    thread.append({"id": 901, "user": {"login": "bot"}, "body": body})
    pr_ci_bot.process_pr(client, pr, args, master)
    assert len(client.posted) == 1  # no duplicate comment
    assert len(client.patched) == 1  # the retry edits the notice in place
    assert client.patched[0][0] == 901


def test_build_fetch_error_comment_is_notice_shaped():
    body = ci_comments.build_fetch_error_comment(
        "a" * 40,
        7,
        "all",
        "git fetch https://user:secret@example.git: fatal:\ncould not read Username | --depth 1",
    )
    assert "### CI results for [`aaaaaaaa`]" in body
    assert "❌ Head fetch failed" in body
    assert "user:secret" not in body  # the reason is vetted
    assert "could not read Username" in body  # multi-line reason flattened
    assert "| --depth 1" not in body  # pipes stripped: the table stays well-formed
    assert " --depth 1" in body
    marker = ci_comments.bot_marker(body)
    assert marker and marker.group("sha") == "a" * 40
    assert marker.group("digest") == ci_comments.TIMEOUT_DIGEST
    assert marker.group("source") == "0" * 40
    assert (marker.group("request"), marker.group("suite")) == ("7", "all")
    assert marker.group("pytest_request") == "0"


def test_refresh_master_rebuilds_the_snapshot_when_master_advances(
    monkeypatch, tmp_path
):
    """A sweep can outlast a master update: every per-PR judgment — the
    harness digest and anchor, the owners, the stale-base nudge — reads
    the refreshed snapshot, and an unchanged master skips the rebuild."""
    shas = iter(["e" * 40, "9" * 40, "9" * 40])
    monkeypatch.setattr(pr_ci_bot, "fetch_ref", lambda *a, **k: next(shas))
    monkeypatch.setattr(
        pr_ci_bot, "ensure_master_worktree", lambda *a, **k: tmp_path / "master-wt"
    )
    monkeypatch.setattr(pr_ci_bot, "load_digest_config", lambda wt: (set(), []))
    digest_calls = []
    monkeypatch.setattr(
        pr_ci_bot,
        "gitcode_digest",
        lambda wt, exc, inc: (digest_calls.append(wt), "d" * 64)[1],
    )
    monkeypatch.setattr(
        pr_ci_bot, "newest_harness_commit", lambda wt, sha, inc: "a" * 40
    )
    monkeypatch.setattr(pr_ci_bot, "gitcode_owners", lambda wt: {"owner"})
    args = argparse.Namespace(
        local_test=False,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        master_ref="master",
    )
    master = {
        "sha": "e" * 40,
        "wt": tmp_path / "master-wt",
        "digest": "d" * 64,
        "harness_anchor": "a" * 40,
        "digest_exclude": set(),
        "digest_include": [],
        "owners": set(),
        "script": tmp_path / "master-wt" / ".gitcode" / "run_ci_checks.py",
    }
    pr_ci_bot.refresh_master(args, master)  # same sha: no rebuild
    assert len(digest_calls) == 0
    pr_ci_bot.refresh_master(args, master)  # master advanced: rebuild
    assert master["sha"] == "9" * 40
    assert master["digest"] == "d" * 64
    assert master["owners"] == {"owner"}
    assert master["script"] == tmp_path / "master-wt" / ".gitcode" / "run_ci_checks.py"
    pr_ci_bot.refresh_master(args, master)  # unchanged again: no rebuild
    assert len(digest_calls) == 1


def test_refresh_master_keeps_the_snapshot_when_the_fetch_fails(monkeypatch, tmp_path):
    """A transient master-fetch failure mid-sweep must not abort the scan:
    the current snapshot stays and the next scan re-tries."""

    def unreachable(*a, **k):
        raise RuntimeError("git fetch: network down")

    monkeypatch.setattr(pr_ci_bot, "fetch_ref", unreachable)
    args = argparse.Namespace(
        local_test=False,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        master_ref="master",
    )
    master = {
        "sha": "e" * 40,
        "wt": tmp_path / "master-wt",
        "digest": "d" * 64,
        "harness_anchor": "a" * 40,
        "digest_exclude": set(),
        "digest_include": [],
        "owners": set(),
        "script": tmp_path / "master-wt" / ".gitcode" / "run_ci_checks.py",
    }
    pr_ci_bot.refresh_master(args, master)
    assert master["sha"] == "e" * 40


def test_refresh_master_local_test_rebuilds_without_a_head_move(monkeypatch, tmp_path):
    """--local-test re-reads the working tree on every PR: uncommitted
    harness edits change the snapshot even when HEAD stands still."""
    shas = iter(["e" * 40, "e" * 40])
    monkeypatch.setattr(pr_ci_bot, "git", lambda *a, **k: next(shas))
    monkeypatch.setattr(pr_ci_bot, "load_digest_config", lambda wt: (set(), []))
    digest_calls = []
    monkeypatch.setattr(
        pr_ci_bot,
        "gitcode_digest",
        lambda wt, exc, inc: (digest_calls.append(wt), "d" * 64)[1],
    )
    monkeypatch.setattr(
        pr_ci_bot, "newest_harness_commit", lambda wt, sha, inc: "a" * 40
    )
    monkeypatch.setattr(pr_ci_bot, "gitcode_owners", lambda wt: {"owner"})
    args = argparse.Namespace(local_test=True, xlite_dir=str(tmp_path / "xlite"))
    master = {
        "sha": "e" * 40,
        "wt": tmp_path / "xlite",
        "digest": "d" * 64,
        "harness_anchor": "a" * 40,
        "digest_exclude": set(),
        "digest_include": [],
        "owners": set(),
        "script": tmp_path / "xlite" / ".gitcode" / "run_ci_checks.py",
    }
    pr_ci_bot.refresh_master(args, master)  # same HEAD: still rebuilt
    assert len(digest_calls) == 1
    assert master["wt"] == tmp_path / "xlite"
    pr_ci_bot.refresh_master(args, master)
    assert len(digest_calls) == 2


# --- request notes and command acks ------------------------------------------


def marker_comment(
    cid,
    request,
    sha,
    login="bot",
    created="2026-11-24T10:00:00+08:00",
    updated=None,
    pytest_request=0,
):
    body = ci_comments.build_comment(
        sha,
        sample_checks(),
        "h",
        [],
        "d" * 64,
        "e" * 40,
        request,
        "ci",
        pytest_request,
    )
    return {
        "id": cid,
        "user": {"login": login},
        "body": body,
        "created_at": created,
        "updated_at": updated or created,
    }


def test_request_consumed_by_any_marker():
    assert ci_comments.request_consumed([], 0)
    assert not ci_comments.request_consumed([], 5)
    served = [{"id": 1, "user": {}, "body": marker_comment(1, 5, "c" * 40)["body"]}]
    assert ci_comments.request_consumed(served, 5)
    assert not ci_comments.request_consumed(served, 6)
    legacy = [
        {
            "id": 1,
            "user": {},
            "body": "### CI results\n<!-- gvirt-ci-bot:1bef49e286be:abcdef -->",
        }
    ]
    assert not ci_comments.request_consumed(legacy, 1)


def test_request_consumed_ignores_timeout_notices():
    """An abandoned run is not an answer: the timeout notice carries the
    request it was meant to serve, but only the retry's verdict consumes
    it — the same rule fresh_ci_request already applies to /ci grants."""
    notice = {
        "id": 30,
        "user": {"login": "bot"},
        "body": ci_comments.build_timeout_comment("c" * 40, 20, "ci"),
    }
    assert not ci_comments.request_consumed([notice], 20)
    verdict = [{"id": 31, "user": {}, "body": marker_comment(31, 20, "c" * 40)["body"]}]
    assert ci_comments.request_consumed([notice, *verdict], 20)


def test_find_fresh_comment_tolerates_a_null_body():
    """A body of null (an emptied or placeholder comment) reads as no
    marker — the search must not crash on None; every sibling site guards
    with `or \"\"`."""
    comment = {"id": 1, "user": {"login": "bot"}, "body": None}
    assert (
        ci_comments.find_fresh_comment([comment], "a" * 40, "d" * 64, 0, "ci") is None
    )


def test_fresh_ci_request_picks_the_greatest_id():
    """The newest unconsumed /ci is the greatest comment id, never the
    last in iteration order — the API's ordering is not relied upon, the
    same rule as latest_rerun_request and find_sha_comment."""
    later = {
        "id": 20,
        "user": {"login": "lulina1"},
        "body": "/ci",
        "created_at": "2026-12-01T10:30:00+08:00",
    }
    earlier = {
        "id": 10,
        "user": {"login": "lulina1"},
        "body": "/ci",
        "created_at": "2026-12-01T10:00:00+08:00",
    }
    assert ci_comments.fresh_ci_request([later, earlier], {"lulina1"}) == 20


def test_command_label_classification():
    assert ci_comments.command_label("/ci all") == "/ci all"
    assert ci_comments.command_label("/ci all extra") == "/ci all"
    assert ci_comments.command_label("  /ci") == "/ci"
    assert ci_comments.command_label("/pytest") == "/pytest"
    assert ci_comments.command_label("/pytest please") == "/pytest"
    assert ci_comments.command_label("/rerun") == "/rerun"
    assert ci_comments.command_label("/cider") is None
    assert ci_comments.command_label("/pytests") is None
    assert ci_comments.command_label("✅ `/rerun` consumed") is None
    assert ci_comments.command_label("review comment") is None


def test_ack_commands_serves_only_consumed_authorized():
    client = FakeClient()
    comments = [
        {"id": 1, "user": {"login": "openeuler-ci-bot"}, "body": "welcome"},
        {"id": 2, "user": {"login": "lulina1"}, "body": "/rerun"},
        marker_comment(3, 2, "c" * 40),
        {"id": 4, "user": {"login": "lulina1"}, "body": "/ci"},
        {"id": 5, "user": {"login": "someone"}, "body": "/rerun"},
        {"id": 6, "user": {"login": "author"}, "body": "/rerun"},
    ]
    ci_comments.ack_commands(client, 700, comments, {"lulina1"}, "author")
    assert len(client.posted) == 1
    pr, body = client.posted[0]
    assert pr == 700
    assert (
        "✅ `/rerun` (comment 2) consumed — CI results in [comment 3](https://atomgit.com/openeuler/GVirt/pull/700#tid-3)."
        in body
    )
    assert "<!-- gvirt-ci-ack:2 -->" in body


def test_ack_commands_pytest_dimension():
    """The /pytest one-shot dimension is judged by the pytest-request ids
    markers record, never by the /rerun request ids — the two commands
    never serve each other's requests."""
    client = FakeClient()
    commands = [
        {"id": 5, "user": {"login": "lulina1"}, "body": "/pytest"},
        {"id": 6, "user": {"login": "lulina1"}, "body": "/rerun"},
    ]
    ci_comments.ack_commands(
        client, 700, [marker_comment(3, 4, "c" * 40), *commands], {"lulina1"}, "author"
    )
    assert client.posted == []  # request 4, pytest_request 0: both commands pending

    client = FakeClient()
    served = [marker_comment(3, 6, "c" * 40, pytest_request=5), *commands]
    ci_comments.ack_commands(client, 700, served, {"lulina1"}, "author")
    bodies = [body for _, body in client.posted]
    assert len(bodies) == 2
    assert "✅ `/pytest` (comment 5) consumed" in bodies[0]
    assert "✅ `/rerun` (comment 6) consumed" in bodies[1]


def test_ack_commands_any_account_ack_counts():
    client = FakeClient()
    comments = [
        {"id": 2, "user": {"login": "lulina1"}, "body": "/rerun"},
        {
            "id": 3,
            "user": {"login": "other-bot"},
            "body": "✅ `/rerun` consumed\n<!-- gvirt-ci-ack:2 -->",
        },
        marker_comment(5, 2, "c" * 40),
    ]
    ci_comments.ack_commands(client, 700, comments, {"lulina1"}, "author")
    assert client.posted == []


def test_ack_commands_posted_id_extends_anchor():
    client = FakeClient()
    comments = [
        {"id": 2, "user": {"login": "lulina1"}, "body": "/rerun"},
        marker_comment(3, 2, "c" * 40),
        {"id": 4, "user": {"login": "lulina1"}, "body": "/ci all"},
    ]
    ci_comments.ack_commands(client, 700, comments, {"lulina1"}, "author", 9)
    assert [body for _, body in client.posted] == [
        "✅ `/rerun` (comment 2) consumed — CI results in [comment 9](https://atomgit.com/openeuler/GVirt/pull/700#tid-9).\n<!-- gvirt-ci-ack:2 -->",
        "✅ `/ci all` (comment 4) consumed — CI results in [comment 9](https://atomgit.com/openeuler/GVirt/pull/700#tid-9).\n<!-- gvirt-ci-ack:4 -->",
    ]


def test_ack_commands_dry_run_posts_nothing():
    client = FakeClient()
    comments = [
        {"id": 2, "user": {"login": "lulina1"}, "body": "/rerun"},
        marker_comment(3, 2, "c" * 40),
    ]
    ci_comments.ack_commands(client, 700, comments, {"lulina1"}, "author", dry_run=True)
    assert client.posted == []


def test_post_comment_returns_delivered_id():
    client = FakeClient()
    assert ci_comments.post_comment(client, 653, [], "RESULTS", "post", "a" * 40) == (
        901,
        False,
        "d901",
    )
    own = bot_comment(11, "bot", "<!-- gvirt-ci-bot:v:sha -->")
    assert ci_comments.post_comment(client, 653, [own], "NEW", "replace", "a" * 40) == (
        11,
        True,
        None,
    )


def test_ack_link_uses_platform_comment_url_with_discussion():
    """The ack link matches the platform's comment URL (atomgit pull page,
    ?did=<discussion>#tid-<id>): the delivered target's discussion comes
    from the posting response, a back-fill anchor's from the fetched
    comment object; without either the link still points at the right
    comment."""
    client = FakeClient()
    anchor = sha_marker_comment(3, "c" * 40)
    anchor["discussion_id"] = "d1"
    ci_comments.ack_commands(
        client,
        700,
        [{"id": 2, "user": {"login": "lulina1"}, "body": "/rerun"}, anchor],
        {"lulina1"},
        "author",
    )
    ((_, body),) = client.posted
    assert (
        "[comment 3](https://atomgit.com/openeuler/GVirt/pull/700?did=d1#tid-3)" in body
    )
    client = FakeClient()
    ci_comments.ack_commands(
        client,
        700,
        [{"id": 2, "user": {"login": "lulina1"}, "body": "/rerun"}, anchor],
        {"lulina1"},
        "author",
        9,
        False,
        False,
        True,
        "d9",
    )
    ((_, body),) = client.posted
    assert (
        "[comment 9](https://atomgit.com/openeuler/GVirt/pull/700?did=d9#tid-9)" in body
    )


def test_process_pr_request_note_only_when_unconsumed(tmp_path, monkeypatch):
    """The note names the consuming comment and fires only while the
    request is unserved — a run triggered by a push no longer re-announces
    a /rerun an earlier check already consumed (the ac8dab63 echo)."""
    rerun = {"id": 20, "user": {"login": "lulina1"}, "body": "/rerun"}
    logs = run_process_pr(
        monkeypatch,
        tmp_path,
        [marker_comment(10, 5, "c" * 40), rerun],
        sample_checks(),
    )
    assert any("Re-check requested by @lulina1 (comment 20)." in l for l in logs)


def test_process_pr_request_note_absent_when_consumed(tmp_path, monkeypatch):
    rerun = {"id": 20, "user": {"login": "lulina1"}, "body": "/rerun"}
    logs = run_process_pr(
        monkeypatch,
        tmp_path,
        [marker_comment(10, 20, "c" * 40), rerun],
        sample_checks(),
    )
    assert not any("Re-check requested" in l for l in logs)
    assert not any("re-check requested in comment" in l for l in logs)


def test_process_pr_acks_consumed_commands_in_dry_run(tmp_path, monkeypatch):
    rerun = {"id": 20, "user": {"login": "lulina1"}, "body": "/rerun"}
    logs = run_process_pr(
        monkeypatch,
        tmp_path,
        [rerun, marker_comment(30, 20, "c" * 40)],
        sample_checks(),
    )
    assert any("would ack `/rerun` comment 20" in l for l in logs)


def test_process_pr_skip_path_acks(tmp_path, monkeypatch):
    """A fresh, skipped PR still back-fills missing acks: the pass runs on
    every scan, not only when a check posts."""
    rerun = {"id": 20, "user": {"login": "lulina1"}, "body": "/rerun"}
    logs = run_process_pr(
        monkeypatch,
        tmp_path,
        [rerun, marker_comment(30, 20, "b" * 40)],
        sample_checks(),
    )
    assert any("already covers this commit and harness, skipping" in l for l in logs)
    assert any("would ack `/rerun` comment 20" in l for l in logs)


def test_process_pr_posts_then_acks_with_posted_anchor(tmp_path, monkeypatch):
    """The full delivery: results post first, then the ack cites the
    posted comment's id as the anchor — a crash between the two leaves
    the command looking pending, so the next scan back-fills (retry
    semantics preserved)."""
    rerun = {"id": 20, "user": {"login": "lulina1"}, "body": "/rerun"}
    client = FakeClient()
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_comments = lambda n: [marker_comment(10, 5, "c" * 40), rerun]
    client.get_pr_files = lambda n: []
    patch_log(monkeypatch)
    monkeypatch.setattr(pr_ci_bot, "fetch_ref", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(pr_ci_bot, "prepare_worktree", lambda *a, **k: tmp_path / "wt")
    monkeypatch.setattr(pr_ci_bot, "remove_worktree", lambda *a, **k: None)
    monkeypatch.setattr(
        pr_ci_bot,
        "run_harness",
        lambda script, wt, args, with_pytest=False: sample_checks(),
    )
    monkeypatch.setattr(pr_ci_bot, "base_is_stale", lambda *a, **k: False)
    args = argparse.Namespace(
        local_test=True,
        dry_run=False,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="post",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": "someone"},
        "head": {"repo": {"full_name": "fork/repo"}, "ref": "branch"},
    }
    master = {
        "owners": {"lulina1"},
        "digest": "d" * 64,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    results_body, ack_body = [body for _, body in client.posted]
    assert "Re-check requested by @lulina1 (comment 20)." in results_body
    assert (
        "✅ `/rerun` (comment 20) consumed — CI results in [comment 901](https://atomgit.com/openeuler/GVirt/pull/712?did=d901#tid-901)."
        in ack_body
    )
    assert "<!-- gvirt-ci-ack:20 -->" in ack_body


def test_process_pytest_request_runs_pytest_and_records_marker(tmp_path, monkeypatch):
    """A `/pytest` comment from the PR author: the next check includes the
    pytest phase, the verdict notes and records the request level, the
    command is acked — and once served, the same head is fresh again (the
    one-shot contract terminates instead of re-checking every scan)."""
    pytest_cmd = {"id": 20, "user": {"login": "someone"}, "body": "/pytest"}
    seen = []

    def fake_harness(script, wt, args, with_pytest=False):
        seen.append(with_pytest)
        return sample_checks()

    client = FakeClient()
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_comments = lambda n: [pytest_cmd]
    client.get_pr_files = lambda n: []
    patch_log(monkeypatch)
    monkeypatch.setattr(pr_ci_bot, "fetch_ref", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(pr_ci_bot, "prepare_worktree", lambda *a, **k: tmp_path / "wt")
    monkeypatch.setattr(pr_ci_bot, "remove_worktree", lambda *a, **k: None)
    monkeypatch.setattr(pr_ci_bot, "run_harness", fake_harness)
    monkeypatch.setattr(pr_ci_bot, "base_is_stale", lambda *a, **k: False)
    args = argparse.Namespace(
        local_test=True,
        dry_run=False,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="post",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": "someone"},
        "head": {"repo": {"full_name": "fork/repo"}, "ref": "branch"},
    }
    master = {
        "owners": {"lulina1"},
        "digest": "d" * 64,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    assert seen == [True]
    results_body, ack_body = [body for _, body in client.posted]
    assert "Pytest run requested by @someone (comment 20)." in results_body
    m = ci_comments.BOT_TAG_RE.search(results_body)
    assert m and m.group("pytest_request") == "20"
    assert "✅ `/pytest` (comment 20) consumed" in ack_body
    assert "<!-- gvirt-ci-ack:20 -->" in ack_body

    # Second scan: the served request keeps the verdict fresh — no
    # harness re-run, no duplicate results comment.
    logs = []
    patch_log(monkeypatch, logs.append)
    verdict = {"id": 901, "user": {"login": "bot"}, "body": results_body}
    client.get_pr_comments = lambda n: [pytest_cmd, verdict]
    client.posted.clear()
    pr_ci_bot.process_pr(client, pr, args, master)
    assert seen == [True]
    assert any("already covers this commit and harness, skipping" in l for l in logs)
    assert not any("### CI results" in body for _, body in client.posted)


# --- advance-mode delivery ----------------------------------------------------


def sha_marker_comment(cid, sha, login="bot", request=0):
    body = ci_comments.build_comment(
        sha, sample_checks(), "h", [], "d" * 64, "e" * 40, request, "ci"
    )
    return {"id": cid, "user": {"login": login}, "body": body}


def test_advance_overwrites_own_same_sha_comment():
    """One comment per head sha: a re-check of an unchanged head (harness
    update, /rerun) overwrites this account's same-sha verdict in place
    instead of stacking a new comment."""
    client = FakeClient()
    same = sha_marker_comment(11, "a" * 40)
    other = sha_marker_comment(12, "f" * 40)
    assert ci_comments.post_comment(
        client, 653, [same, other], "NEW", "advance", "a" * 40
    ) == (11, True, None)
    assert client.patched == [(11, "NEW")] and not client.posted


def test_advance_posts_when_no_same_sha_comment():
    client = FakeClient()
    other = sha_marker_comment(12, "f" * 40)
    assert ci_comments.post_comment(
        client, 653, [other], "NEW", "advance", "a" * 40
    ) == (
        901,
        False,
        "d901",
    )
    assert client.posted == [(653, "NEW")] and not client.patched


def test_advance_cannot_edit_another_accounts_same_sha_comment():
    """The platform allows author-only edits, so a second account's
    re-check of the same head falls back to posting."""
    client = FakeClient()
    alien = sha_marker_comment(11, "a" * 40, login="svc-bot")
    assert ci_comments.post_comment(
        client, 653, [alien], "NEW", "advance", "a" * 40
    ) == (
        901,
        False,
        "d901",
    )
    assert client.posted == [(653, "NEW")] and not client.patched


def test_advance_falls_back_to_posting_when_edit_fails():
    client = FakeClient(patch_ok=False)
    same = sha_marker_comment(11, "a" * 40)
    assert ci_comments.post_comment(
        client, 653, [same], "NEW", "advance", "a" * 40
    ) == (
        901,
        False,
        "d901",
    )
    assert client.posted == [(653, "NEW")]


def test_ack_commands_note_in_place_delivery():
    client = FakeClient()
    comments = [
        {"id": 2, "user": {"login": "lulina1"}, "body": "/rerun"},
        sha_marker_comment(3, "c" * 40),
    ]
    ci_comments.ack_commands(client, 700, comments, {"lulina1"}, "author", 9, True)
    assert [body for _, body in client.posted] == [
        (
            "✅ `/rerun` (comment 2) consumed — CI results updated in place in "
            "[comment 9](https://atomgit.com/openeuler/GVirt/pull/700#tid-9)."
            "\n<!-- gvirt-ci-ack:2 -->"
        )
    ]


def test_process_pr_rerun_updates_same_sha_comment_in_place(tmp_path, monkeypatch):
    """The advance policy's /rerun case end-to-end: the re-check of an
    unchanged head overwrites this account's same-sha verdict comment, and
    the /rerun ack says the results were updated in place with a link."""
    rerun = {"id": 20, "user": {"login": "lulina1"}, "body": "/rerun"}
    same_sha = sha_marker_comment(30, "b" * 40, request=5)
    client = FakeClient()
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_comments = lambda n: [rerun, same_sha]
    client.get_pr_files = lambda n: []
    patch_log(monkeypatch)
    monkeypatch.setattr(pr_ci_bot, "fetch_ref", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(pr_ci_bot, "prepare_worktree", lambda *a, **k: tmp_path / "wt")
    monkeypatch.setattr(pr_ci_bot, "remove_worktree", lambda *a, **k: None)
    monkeypatch.setattr(
        pr_ci_bot,
        "run_harness",
        lambda script, wt, args, with_pytest=False: sample_checks(),
    )
    monkeypatch.setattr(pr_ci_bot, "base_is_stale", lambda *a, **k: False)
    monkeypatch.setattr(pr_ci_bot, "ref_contains", lambda *a, **k: True)
    args = argparse.Namespace(
        local_test=True,
        dry_run=False,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="advance",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": "lulina1"},
        "head": {"repo": {"full_name": "fork/repo"}, "ref": "branch"},
    }
    master = {
        "owners": {"lulina1"},
        "digest": "d" * 64,
        "harness_anchor": "a" * 40,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    ((target_id, results_body),) = client.patched
    assert target_id == 30 and "<!-- gvirt-ci-ack:20 -->" not in results_body
    ((pr_no, ack_body),) = client.posted
    assert pr_no == 712
    assert "updated in place in [comment 30]" in ack_body
    assert "https://atomgit.com/openeuler/GVirt/pull/712#tid-30" in ack_body


# --- harness stacking ---------------------------------------------------------


def test_newest_harness_commit(tmp_path):
    """The anchor is the newest master commit under .gitcode (plus the
    outside includes); non-harness commits never move it; no harness
    commit at all means None — nothing to be stacked on."""
    import subprocess

    def sh(*cmd, cwd=None):
        subprocess.run(cmd, cwd=cwd, check=True, capture_output=True)

    def rev(cwd):
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    repo = tmp_path / "repo"
    sh("git", "init", "-q", "-b", "master", str(repo))
    sh("git", "config", "user.email", "t@t", cwd=repo)
    sh("git", "config", "user.name", "t", cwd=repo)
    (repo / "README").write_text("x\n")
    sh("git", "add", ".", cwd=repo)
    sh("git", "commit", "-qm", "root", cwd=repo)
    assert ci_harness.newest_harness_commit(repo, "HEAD", []) is None
    (repo / ".gitcode").mkdir()
    (repo / ".gitcode" / "CODEOWNERS").write_text("/.gitcode @x\n")
    sh("git", "add", ".", cwd=repo)
    sh("git", "commit", "-qm", "harness1", cwd=repo)
    harness1 = rev(repo)
    (repo / "README").write_text("y\n")
    sh("git", "commit", "-qam", "doc", cwd=repo)
    assert ci_harness.newest_harness_commit(repo, "HEAD", []) == harness1
    (repo / ".gitcode" / "ci.toml").write_text("[harness]\n")
    sh("git", "add", ".", cwd=repo)
    sh("git", "commit", "-qm", "harness2", cwd=repo)
    harness2 = rev(repo)
    assert ci_harness.newest_harness_commit(repo, "HEAD", []) == harness2


def test_fresh_ci_request_only_unconsumed_owner_commands():
    served = [
        {
            "id": 5,
            "user": {"login": "lulina1"},
            "body": "/ci",
            "created_at": "2026-11-24T09:50:00+08:00",
        },
        marker_comment(10, 0, "c" * 40),
    ]
    assert ci_comments.fresh_ci_request(served, {"lulina1"}) is None
    fresh = [
        marker_comment(10, 0, "c" * 40),
        {
            "id": 20,
            "user": {"login": "lulina1"},
            "body": "/ci all",
            "created_at": "2026-11-24T10:30:00+08:00",
        },
    ]
    assert ci_comments.fresh_ci_request(fresh, {"lulina1"}) == 20
    alien = [
        {
            "id": 30,
            "user": {"login": "someone"},
            "body": "/ci",
            "created_at": "2026-11-24T10:40:00+08:00",
        }
    ]
    assert ci_comments.fresh_ci_request([*fresh, *alien], {"lulina1"}) == 20


def test_fresh_ci_request_consumed_by_in_place_update():
    """Id ordering cannot decide /ci consumption: an advance-mode re-check
    of an unchanged head patches the verdict in place without moving its
    id — the patch's updated_at is what records that a delivery followed
    the command."""
    patched = marker_comment(
        10,
        0,
        "c" * 40,
        created="2026-11-24T10:00:00+08:00",
        updated="2026-11-24T11:00:00+08:00",
    )
    ci_after_post_before_patch = {
        "id": 20,
        "user": {"login": "lulina1"},
        "body": "/ci",
        "created_at": "2026-11-24T10:30:00+08:00",
    }
    assert (
        ci_comments.fresh_ci_request([patched, ci_after_post_before_patch], {"lulina1"})
        is None
    )


def run_stacked_process_pr(
    monkeypatch,
    tmp_path,
    comments,
    author="lulina1",
    anchor="a" * 40,
    contains=None,
    same_digest=False,
):
    """Drive process_pr through the harness-selection block: the worktree
    carries a .gitcode (PR harness), ref_contains is stubbed, and the
    harness choice is captured from the script argument run_harness
    received. same_digest sets master's digest to the PR tree's, the
    digest-equal fast path. Returns (script, logs)."""
    wt = tmp_path / "wt"
    (wt / ".gitcode").mkdir(parents=True, exist_ok=True)
    (wt / ".gitcode" / "run_ci_checks.py").write_text("# pr harness\n")
    scripts = []
    logs = []
    patch_log(monkeypatch, logs.append)
    monkeypatch.setattr(pr_ci_bot, "fetch_ref", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(pr_ci_bot, "prepare_worktree", lambda *a, **k: wt)
    monkeypatch.setattr(pr_ci_bot, "remove_worktree", lambda *a, **k: None)
    monkeypatch.setattr(
        pr_ci_bot,
        "run_harness",
        lambda script, wt_, args, with_pytest=False: (
            scripts.append(script) or sample_checks()
        ),
    )
    monkeypatch.setattr(pr_ci_bot, "base_is_stale", lambda *a, **k: False)
    if contains is not None:
        monkeypatch.setattr(pr_ci_bot, "ref_contains", lambda *a, **k: contains)
    client = FakeClient()
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_comments = lambda n: comments
    client.get_pr_files = lambda n: []
    args = argparse.Namespace(
        local_test=True,
        dry_run=True,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="advance",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": author},
        "head": {"repo": {"full_name": "fork/repo"}, "ref": "branch"},
    }
    master = {
        "owners": {"lulina1"},
        "digest": ci_harness.gitcode_digest(wt, set(), []) if same_digest else "d" * 64,
        "harness_anchor": anchor,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    return scripts[0], logs


def test_harness_selection_digest_equal_uses_pr_copy(tmp_path, monkeypatch):
    """Identical harness content means stacked — the ancestry fetch is
    never consulted."""
    monkeypatch.setattr(
        pr_ci_bot, "ref_contains", lambda *a, **k: pytest.fail("must not fetch")
    )
    script, _ = run_stacked_process_pr(monkeypatch, tmp_path, [], same_digest=True)
    assert script == wt_harness_script(tmp_path)


def test_harness_selection_ancestor_uses_pr_copy(tmp_path, monkeypatch):
    script, _ = run_stacked_process_pr(monkeypatch, tmp_path, [], contains=True)
    assert script == wt_harness_script(tmp_path)


def test_harness_selection_unstacked_falls_back_with_nudge(tmp_path, monkeypatch):
    """A stale-based harness PR defaults to master's harness and the
    comment carries the rebase nudge naming the anchor."""
    script, logs = run_stacked_process_pr(monkeypatch, tmp_path, [], contains=False)
    assert script == Path(tmp_path / "master-script.py")
    assert any(
        "harness base predates the newest harness change" in line for line in logs
    )
    assert any("Rebase onto the latest master" in line for line in logs)


def test_harness_selection_unstacked_untrusted_pr_gets_nudge(tmp_path, monkeypatch):
    script, logs = run_stacked_process_pr(
        monkeypatch, tmp_path, [], author="someone", contains=False
    )
    assert script == Path(tmp_path / "master-script.py")
    assert any("Rebase onto the latest master" in line for line in logs)


def test_harness_selection_fresh_ci_escapes_fallback(tmp_path, monkeypatch):
    """An unconsumed /ci re-approves the PR's own harness even when its
    base is not stacked; one a delivery already answered does not."""
    fresh = [
        marker_comment(10, 0, "c" * 40),
        {
            "id": 20,
            "user": {"login": "lulina1"},
            "body": "/ci",
            "created_at": "2026-11-24T10:30:00+08:00",
        },
    ]
    script, _ = run_stacked_process_pr(monkeypatch, tmp_path, fresh, contains=False)
    assert script == wt_harness_script(tmp_path)
    consumed = [
        {
            "id": 5,
            "user": {"login": "lulina1"},
            "body": "/ci",
            "created_at": "2026-11-24T09:50:00+08:00",
        },
        marker_comment(10, 0, "c" * 40),
    ]
    script, _ = run_stacked_process_pr(monkeypatch, tmp_path, consumed, contains=False)
    assert script == Path(tmp_path / "master-script.py")


def test_harness_selection_fresh_ci_escape_no_nudge_note(tmp_path, monkeypatch):
    """When the fresh-/ci escape lets the PR copy run, the stacked note
    must not claim the checks ran master's harness — the same comment
    would contradict its own harness line."""
    fresh = [
        marker_comment(10, 0, "c" * 40),
        {
            "id": 20,
            "user": {"login": "lulina1"},
            "body": "/ci",
            "created_at": "2026-11-24T10:30:00+08:00",
        },
    ]
    script, logs = run_stacked_process_pr(monkeypatch, tmp_path, fresh, contains=False)
    assert script == wt_harness_script(tmp_path)
    assert not any("harness base predates" in line for line in logs)
    no_escape = [
        marker_comment(10, 0, "c" * 40),
    ]
    script, logs = run_stacked_process_pr(
        monkeypatch, tmp_path, no_escape, contains=False
    )
    assert script == Path(tmp_path / "master-script.py")
    assert any("harness base predates" in line for line in logs)


def wt_harness_script(tmp_path):
    return Path(tmp_path / "wt" / ".gitcode" / "run_ci_checks.py")


def test_ref_contains_states(tmp_path):
    """True when contained, False when provably absent within the fetched
    window, None when the answer could not be established (fetch
    failure)."""
    import subprocess

    def sh(*cmd, cwd=None):
        subprocess.run(cmd, cwd=cwd, check=True, capture_output=True)

    def rev(cwd):
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    src = tmp_path / "src"
    sh("git", "init", "-q", "-b", "master", str(src))
    sh("git", "config", "user.email", "t@t", cwd=src)
    sh("git", "config", "user.name", "t", cwd=src)
    (src / "f").write_text("1\n")
    sh("git", "add", ".", cwd=src)
    sh("git", "commit", "-qm", "one", cwd=src)
    root = rev(src)
    (src / "f").write_text("2\n")
    sh("git", "commit", "-qam", "two", cwd=src)
    tip = rev(src)
    origin = tmp_path / "origin.git"
    sh("git", "init", "-q", "--bare", str(origin))
    sh("git", "remote", "add", "origin", str(origin), cwd=src)
    sh("git", "push", "-q", "origin", "HEAD:refs/heads/pr", cwd=src)
    (src / "g").write_text("x\n")
    sh("git", "add", ".", cwd=src)
    sh("git", "commit", "-qm", "side", cwd=src)
    side = rev(src)
    sh("git", "push", "-q", "origin", "HEAD:refs/heads/side", cwd=src)
    refs = tmp_path / "refs.git"
    sh("git", "init", "-q", "--bare", str(refs))
    ci_harness.fetch_ref(
        refs, str(origin), "refs/heads/pr", "refs/prbot/pr-1", shallow=True
    )
    ci_harness.fetch_ref(
        refs, str(origin), "refs/heads/side", "refs/prbot/side", shallow=True
    )
    url = str(origin)
    assert (
        ci_harness.ref_contains(refs, url, "refs/heads/pr", "refs/prbot/pr-1", root)
        is True
    )
    assert (
        ci_harness.ref_contains(refs, url, "refs/heads/pr", "refs/prbot/pr-1", tip)
        is True
    )
    assert (
        ci_harness.ref_contains(refs, url, "refs/heads/pr", "refs/prbot/pr-1", side)
        is False
    )
    assert (
        ci_harness.ref_contains(
            refs, f"{origin}-missing", "refs/heads/pr", "refs/prbot/pr-1", tip
        )
        is None
    )


def test_process_pr_rerun_after_verdict_acked_on_in_place_update(tmp_path, monkeypatch):
    """The main path (round-2 blocking): a /rerun posted AFTER the verdict
    comment, head unchanged — the advance-mode re-check overwrites the
    verdict in place (its id never moves) and the delivery-time ack pass
    serves every command the fetched comments hold. The old id gate would
    skip it forever and, an in-place edit notifying nobody, the requester
    would never see any signal."""
    verdict = sha_marker_comment(30, "b" * 40, request=5)
    rerun = {"id": 40, "user": {"login": "lulina1"}, "body": "/rerun"}
    client = FakeClient()
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_comments = lambda n: [verdict, rerun]
    client.get_pr_files = lambda n: []
    patch_log(monkeypatch)
    monkeypatch.setattr(pr_ci_bot, "fetch_ref", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(pr_ci_bot, "prepare_worktree", lambda *a, **k: tmp_path / "wt")
    monkeypatch.setattr(pr_ci_bot, "remove_worktree", lambda *a, **k: None)
    monkeypatch.setattr(
        pr_ci_bot,
        "run_harness",
        lambda script, wt, args, with_pytest=False: sample_checks(),
    )
    monkeypatch.setattr(pr_ci_bot, "base_is_stale", lambda *a, **k: False)
    monkeypatch.setattr(pr_ci_bot, "ref_contains", lambda *a, **k: True)
    args = argparse.Namespace(
        local_test=True,
        dry_run=False,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="advance",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": "lulina1"},
        "head": {"repo": {"full_name": "fork/repo"}, "ref": "branch"},
    }
    master = {
        "owners": {"lulina1"},
        "digest": "d" * 64,
        "harness_anchor": "a" * 40,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    ((target_id, results_body),) = client.patched
    assert target_id == 30 and "<!-- gvirt-ci-ack:40 -->" not in results_body
    ((pr_no, ack_body),) = client.posted
    assert pr_no == 712
    assert "updated in place in [comment 30]" in ack_body
    assert "https://atomgit.com/openeuler/GVirt/pull/712#tid-30" in ack_body
    assert "<!-- gvirt-ci-ack:40 -->" in ack_body


def test_back_fill_acks_rerun_served_by_in_place_update():
    """A fresh-skip scan still back-fills a /rerun consumed by an in-place
    overwrite: the patched verdict's marker records the request it
    consumed, so the back-fill's request rule serves what the id gate
    cannot."""
    client = FakeClient()
    rerun = {"id": 40, "user": {"login": "lulina1"}, "body": "/rerun"}
    patched = sha_marker_comment(30, "b" * 40, request=40)
    ci_comments.ack_commands(client, 700, [rerun, patched], {"lulina1"}, "author")
    assert len(client.posted) == 1
    _, body = client.posted[0]
    assert (
        "✅ `/rerun` (comment 40) consumed — CI results in "
        "[comment 30](https://atomgit.com/openeuler/GVirt/pull/700#tid-30)." in body
    )


# --- threaded acks -------------------------------------------------------------


def test_ack_replies_into_the_command_thread():
    """The ack lands nested under the command comment itself — right where
    the reader asked — via the reply endpoint (same comments POST with the
    parent's discussion_id)."""
    client = FakeClient()
    comments = [
        {
            "id": 2,
            "user": {"login": "lulina1"},
            "body": "/rerun",
            "discussion_id": "d2",
        },
        sha_marker_comment(3, "c" * 40),
    ]
    ci_comments.ack_commands(client, 700, comments, {"lulina1"}, "author")
    expected = (
        "✅ `/rerun` (comment 2) consumed — CI results in "
        "[comment 3](https://atomgit.com/openeuler/GVirt/pull/700#tid-3)."
        "\n<!-- gvirt-ci-ack:2 -->"
    )
    assert client.replies == [(700, "d2", expected)]
    assert not client.posted


def test_ack_falls_back_when_the_reply_fails():
    client = FakeClient(reply_ok=False)
    comments = [
        {
            "id": 2,
            "user": {"login": "lulina1"},
            "body": "/rerun",
            "discussion_id": "d2",
        },
        sha_marker_comment(3, "c" * 40),
    ]
    ci_comments.ack_commands(client, 700, comments, {"lulina1"}, "author")
    assert len(client.posted) == 1 and not client.replies
    _, body = client.posted[0]
    assert "<!-- gvirt-ci-ack:2 -->" in body


def test_process_pr_acks_rerun_as_a_threaded_reply(tmp_path, monkeypatch):
    """End to end: the /rerun re-check of an unchanged head patches the
    verdict in place and acks the command with a nested reply, linking the
    updated comment."""
    rerun = {
        "id": 40,
        "user": {"login": "lulina1"},
        "body": "/rerun",
        "discussion_id": "d40",
    }
    verdict = sha_marker_comment(30, "b" * 40, request=5)
    client = FakeClient()
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_comments = lambda n: [verdict, rerun]
    client.get_pr_files = lambda n: []
    patch_log(monkeypatch)
    monkeypatch.setattr(pr_ci_bot, "fetch_ref", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(pr_ci_bot, "prepare_worktree", lambda *a, **k: tmp_path / "wt")
    monkeypatch.setattr(pr_ci_bot, "remove_worktree", lambda *a, **k: None)
    monkeypatch.setattr(
        pr_ci_bot,
        "run_harness",
        lambda script, wt, args, with_pytest=False: sample_checks(),
    )
    monkeypatch.setattr(pr_ci_bot, "base_is_stale", lambda *a, **k: False)
    monkeypatch.setattr(pr_ci_bot, "ref_contains", lambda *a, **k: True)
    args = argparse.Namespace(
        local_test=True,
        dry_run=False,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="advance",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": "lulina1"},
        "head": {"repo": {"full_name": "fork/repo"}, "ref": "branch"},
    }
    master = {
        "owners": {"lulina1"},
        "digest": "d" * 64,
        "harness_anchor": "a" * 40,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    ((target_id, _),) = client.patched
    assert target_id == 30 and not client.posted
    ((pr_no, discussion, ack_body),) = client.replies
    assert (pr_no, discussion) == (712, "d40")
    assert "updated in place in [comment 30]" in ack_body
    assert "<!-- gvirt-ci-ack:40 -->" in ack_body


def test_ack_marker_in_a_reply_stops_re_acking():
    """The ack marker rides a threaded reply, and the acked set reads the
    flat listing — the live probe showed replies DO appear there, with
    their own discussion ids (not the parent's): the marker's body is
    what must count, whatever thread shape the listing reports."""
    client = FakeClient()
    comments = [
        {
            "id": 2,
            "user": {"login": "lulina1"},
            "body": "/rerun",
            "discussion_id": "d2",
        },
        sha_marker_comment(3, "c" * 40),
        {
            "id": 4,
            "user": {"login": "bot"},
            "discussion_id": "d4",
            "body": "✅ `/rerun` (comment 2) consumed — CI results in "
            "[comment 3](https://atomgit.com/openeuler/GVirt/pull/700#tid-3)."
            "\n<!-- gvirt-ci-ack:2 -->",
        },
    ]
    ci_comments.ack_commands(client, 700, comments, {"lulina1"}, "author")
    assert not client.replies and not client.posted


# --- per-PR watchdog -------------------------------------------------------------


def test_timeout_comment_is_stale_and_overwritten():
    """A timed-out run is not a verdict: the notice's sentinel digest never
    matches a real one, so the next scan always re-checks; its marker still
    names the head sha, so advance mode patches the eventual results into
    the same comment — one slot per head, no spam."""
    body = ci_comments.build_timeout_comment("b" * 40, 20, "ci")
    assert "Timed out" in body
    notice = {"id": 30, "user": {"login": "bot"}, "body": body}
    m = ci_comments.BOT_TAG_RE.search(body)
    assert m and m.group("sha") == "b" * 40 and m.group("digest") == "0" * 64
    assert not ci_comments.find_fresh_comment([notice], "b" * 40, "d" * 64, 20, "ci")
    assert ci_comments.find_sha_comment([notice], "b" * 40, "bot")["id"] == 30
    client = FakeClient()
    ci_comments.post_comment(client, 653, [notice], "NEW", "advance", "b" * 40)
    assert client.patched == [(30, "NEW")] and not client.posted


def test_process_pr_timeout_posts_notice_and_moves_on(tmp_path, monkeypatch):
    """The watchdog raise unwinds the run and leaves only the notice: the
    pending command is acked against the notice (its link stays valid when
    the retry overwrites it), and nothing else posts."""
    rerun = {
        "id": 40,
        "user": {"login": "lulina1"},
        "body": "/rerun",
        "discussion_id": "d40",
    }
    verdict = sha_marker_comment(30, "c" * 40, request=5)
    client = FakeClient()
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_comments = lambda n: [verdict, rerun]
    client.get_pr_files = lambda n: []
    patch_log(monkeypatch)
    monkeypatch.setattr(
        pr_ci_bot,
        "fetch_ref",
        lambda *a, **k: (_ for _ in ()).throw(ci_harness.PrTimeout()),
    )
    args = argparse.Namespace(
        local_test=True,
        dry_run=False,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="advance",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": "lulina1"},
        "head": {"repo": {"full_name": "fork/repo"}, "ref": "branch"},
    }
    master = {
        "owners": {"lulina1"},
        "digest": "d" * 64,
        "harness_anchor": "a" * 40,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    ((pr_no, notice),) = client.posted
    assert pr_no == 712 and "Timed out" in notice
    assert (
        f"<!-- gvirt-ci-bot:{ci_comments.BOT_VERSION}:"
        f"{'b' * 40}:{'0' * 64}:{'0' * 40}:40:ci:0 -->" in notice
    )
    ((pr_no, discussion, ack_body),) = client.replies
    assert (pr_no, discussion) == (712, "d40")
    assert "consumed — CI results in [comment 901]" in ack_body
    assert "<!-- gvirt-ci-ack:40 -->" in ack_body
    assert not client.patched


def test_env_int_rejects_bad_values(monkeypatch):
    """The watchdog's override must fail the bot's start with a readable
    error, not its import (a malformed value), and never silently disarm
    (a zero would read as setitimer-cancel)."""
    monkeypatch.delenv("XLITE_CI_PER_PR_TIMEOUT", raising=False)
    assert ci_harness.env_int("XLITE_CI_PER_PR_TIMEOUT", 600) == 600
    monkeypatch.setenv("XLITE_CI_PER_PR_TIMEOUT", "120")
    assert ci_harness.env_int("XLITE_CI_PER_PR_TIMEOUT", 600) == 120
    for bad in ("10m", "", "0", "-5"):
        monkeypatch.setenv("XLITE_CI_PER_PR_TIMEOUT", bad)
        with pytest.raises(SystemExit):
            ci_harness.env_int("XLITE_CI_PER_PR_TIMEOUT", 600)


def test_watchdog_steps_aside_for_the_harness_window(tmp_path, monkeypatch):
    """The harness runs under run_cmd's own HARNESS_TIMEOUT — a normal
    failed verdict on expiry, not a jam — so the watchdog re-arms to
    budget+harness window around it and re-takes the budget after; a
    600s default must not cut a legitimate build/accuracy run short on
    every scan (a PR that always exceeds the budget would never get a
    verdict)."""
    captured = []

    def fake_harness(script, wt, args, with_pytest=False):
        captured.append(signal.getitimer(signal.ITIMER_REAL)[0])
        return sample_checks()

    patch_log(monkeypatch)
    monkeypatch.setattr(pr_ci_bot, "fetch_ref", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(pr_ci_bot, "prepare_worktree", lambda *a, **k: tmp_path / "wt")
    monkeypatch.setattr(pr_ci_bot, "remove_worktree", lambda *a, **k: None)
    monkeypatch.setattr(pr_ci_bot, "run_harness", fake_harness)
    monkeypatch.setattr(pr_ci_bot, "base_is_stale", lambda *a, **k: False)
    monkeypatch.setattr(pr_ci_bot, "ref_contains", lambda *a, **k: True)
    client = FakeClient()
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_comments = lambda n: []
    client.get_pr_files = lambda n: []
    args = argparse.Namespace(
        local_test=True,
        dry_run=True,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="advance",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": "someone"},
        "head": {"repo": {"full_name": "fork/repo"}, "ref": "branch"},
    }
    master = {
        "owners": {"lulina1"},
        "digest": "d" * 64,
        "harness_anchor": "a" * 40,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    (window,) = captured
    assert (
        ci_harness.HARNESS_TIMEOUT
        < window
        <= ci_harness.PER_PR_TIMEOUT + ci_harness.HARNESS_TIMEOUT
    )
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0.0


def test_fresh_ci_survives_a_timeout_notice():
    """An abandoned run is not an answer: the notice (a marker comment)
    must not consume a pending one-shot /ci, whose grant the abandoned
    round never honored."""
    served = marker_comment(10, 0, "c" * 40, created="2026-12-01T10:00:00+08:00")
    ci = {
        "id": 20,
        "user": {"login": "lulina1"},
        "body": "/ci",
        "created_at": "2026-12-01T10:30:00+08:00",
    }
    notice = {
        "id": 30,
        "user": {"login": "bot"},
        "body": ci_comments.build_timeout_comment("c" * 40, 0, "ci"),
        "created_at": "2026-12-01T10:40:00+08:00",
        "updated_at": "2026-12-01T10:40:00+08:00",
    }
    assert ci_comments.fresh_ci_request([served, ci, notice], {"lulina1"}) == 20


def test_timeout_notice_targets_the_verdict_slot_under_replace(tmp_path, monkeypatch):
    """The timeout path must feed post_comment the same marker-filtered
    list as the verdict path: under replace mode the own filter is
    login-only, so the raw list would pick the bot's newest non-marker
    comment (an ack reply) and overwrite it instead of the verdict
    slot."""
    rerun = {
        "id": 5,
        "user": {"login": "lulina1"},
        "body": "/rerun",
        "discussion_id": "d5",
    }
    verdict = marker_comment(20, 5, "c" * 40, login="bot")
    ack = {
        "id": 30,
        "user": {"login": "bot"},
        "discussion_id": "d5",
        "body": "✅ `/rerun` (comment 5) consumed\n<!-- gvirt-ci-ack:5 -->",
    }
    client = FakeClient()
    client.get_pr_head = lambda n: {"sha": "b" * 40}
    client.get_pr_comments = lambda n: [rerun, verdict, ack]
    client.get_pr_files = lambda n: []
    patch_log(monkeypatch)
    monkeypatch.setattr(
        pr_ci_bot,
        "fetch_ref",
        lambda *a, **k: (_ for _ in ()).throw(ci_harness.PrTimeout()),
    )
    args = argparse.Namespace(
        local_test=True,
        dry_run=False,
        refs_repo=str(tmp_path / "refs.git"),
        worktree_root=str(tmp_path),
        master_url="https://gitcode.example/openeuler/GVirt.git",
        comment_mode="replace",
        keep_worktrees=False,
    )
    pr = {
        "number": 712,
        "title": "t",
        "draft": False,
        "user": {"login": "someone"},
        "head": {"repo": {"full_name": "fork/repo"}, "ref": "branch"},
    }
    master = {
        "owners": {"lulina1"},
        "digest": "d" * 64,
        "harness_anchor": "a" * 40,
        "script": tmp_path / "master-script.py",
        "sha": "e" * 40,
        "digest_exclude": set(),
        "digest_include": [],
    }
    pr_ci_bot.process_pr(client, pr, args, master)
    ((target_id, notice),) = client.patched
    assert target_id == 20 and "Timed out" in notice
    assert not client.posted


def test_run_cmd_kills_the_tree_on_watchdog_fire(tmp_path):
    """run_cmd's interrupt cleanup is the safety-critical line: an
    abandoned accuracy tree must not survive the watchdog (or a Ctrl-C)
    holding NPU workers — a real itimer and a real grandchild; nothing
    from the group lingers after the raise."""
    import time as time_mod

    signal.signal(signal.SIGALRM, ci_harness.raise_pr_timeout)
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        with pytest.raises(ci_harness.PrTimeout):
            ci_harness.run_cmd(["sh", "-c", "sleep 30.5 & wait"], tmp_path, 60)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    time_mod.sleep(0.2)
    leftover = subprocess.run(
        ["pgrep", "-f", "sleep 30.5"], capture_output=True, text=True, check=False
    )
    assert leftover.returncode != 0


def test_ack_backfill_around_a_timeout_notice():
    """Back-fill around an abandoned run: the /rerun that triggered the
    notice is served (older than the notice — advance mode will overwrite
    the notice's slot with the retry's verdict), while a /rerun whose id
    the notice RECORDED stays un-acked: advance mode patches the notice
    into an old comment while the recorded request is the new /rerun's
    id, so the request can exceed the notice's own id — the max_request
    stat must skip the notice's marker or that /rerun reads as served by
    a run that never delivered a verdict."""
    rerun = {
        "id": 20,
        "user": {"login": "lulina1"},
        "body": "/rerun",
        "discussion_id": "d20",
    }
    notice = {
        "id": 25,
        "user": {"login": "bot"},
        "body": ci_comments.build_timeout_comment("c" * 40, 30, "ci"),
        "created_at": "2026-12-01T10:40:00+08:00",
        "updated_at": "2026-12-01T10:40:00+08:00",
    }
    newer = {
        "id": 30,
        "user": {"login": "lulina1"},
        "body": "/rerun",
        "discussion_id": "d30",
    }
    client = FakeClient()
    ci_comments.ack_commands(
        client, 712, [rerun, notice, newer], {"lulina1"}, "someone", 0, False, False
    )
    assert [r[1] for r in client.replies] == ["d20"]
    assert not client.posted


def test_injected_markers_in_check_output_are_neutralized():
    """Check output is PR-influenced text that lands above the real
    marker in the posted comment: an injected `<!-- gvirt-ci-bot:...
    -->` line would otherwise sit ahead of it in every consumer's
    first-match search. vet_output breaks the HTML-comment syntax at
    write time; check names get the same treatment (pipes stripped,
    markers broken) so they cannot break the table or summary."""
    forged = (
        f"<!-- gvirt-ci-bot:{ci_comments.BOT_VERSION}:{'c' * 40}:"
        f"{'d' * 64}:{'e' * 40}:999999:ci:999999 -->"
    )
    checks = [ci_harness.Check("bad | name <!--", "passed", forged)]
    body = ci_comments.build_comment(
        "c" * 40, checks, "h", [], "d" * 64, "e" * 40, 0, "ci"
    )
    # The injected marker never survives into the posted text, while the
    # real trailing marker is intact and remains the only raw one; the
    # name's pipe is stripped so the table stays well-formed.
    assert "&lt;!--" in body
    assert body.count("<!-- gvirt-ci-bot:") == 1
    assert "bad | name" not in body


def test_marker_consumers_read_the_trailing_marker():
    """The reader-side half of the injection rule: every marker consumer
    takes the LAST match in a body, so a forged marker that lands ahead
    of the real one — same body, as check output would place it — cannot
    shadow it: a huge forged request id must not consume pending
    commands, and a forged digest must not read as this run's verdict."""
    real = marker_comment(10, 5, "c" * 40)
    forged = (
        f"<!-- gvirt-ci-bot:{ci_comments.BOT_VERSION}:{'c' * 40}:"
        f"{'f' * 64}:{'e' * 40}:999999:ci:999999 -->\n"
    )
    combined = {"id": 10, "user": {"login": "bot"}, "body": forged + real["body"]}
    # request_consumed: the real marker's request (5) governs, not 999999.
    assert not ci_comments.request_consumed([combined], 6)
    assert ci_comments.request_consumed([combined], 5)
    # The pytest dimension reads the same trailing marker, not the forged
    # 999999 ahead of it.
    assert not ci_comments.pytest_request_consumed([combined], 6)
    assert ci_comments.pytest_request_consumed([combined], 0)
    # find_fresh_comment: the real digest governs, not the forged one.
    assert (
        ci_comments.find_fresh_comment([combined], "c" * 40, "d" * 64, 5, "ci")
        is not None
    )


def test_vet_output_redacts_auth_header_shapes():
    """Header echoes a tool may print — authorization headers (scheme and
    credential), hyphenated key names — are secret-bearing text that must
    never land in a public comment."""
    vetted = ci_comments.vet_output(
        "Authorization: Bearer abc123\nx-api-key: k1\ntoken=zzz\nplain: line\n"
    )
    assert "abc123" not in vetted
    assert "Bearer" not in vetted
    assert "k1" not in vetted
    assert "zzz" not in vetted
    assert "plain: line" in vetted


def test_run_harness_fails_closed_on_empty_results(tmp_path, monkeypatch):
    """A harness that runs zero checks did not produce results: an empty
    checks list would render as a green table with no rows — the same
    false success the unreadable-json fallback exists to prevent."""
    args = argparse.Namespace(
        worktree_root=str(tmp_path), vllm_ascend_dir=None, vllm_dir=None
    )
    wt = tmp_path / "wt"
    wt.mkdir()

    def fake_run_cmd(cmd, cwd, timeout, env=None):
        out = tmp_path / "ci-results" / f"{wt.name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text('{"checks": []}')
        return "", 0

    monkeypatch.setattr(ci_harness, "run_cmd", fake_run_cmd)
    checks = ci_harness.run_harness(tmp_path / "script.py", wt, args)
    assert len(checks) == 1
    assert checks[0].status == "failed"
    assert checks[0].note == "harness did not produce results"


def test_run_harness_passes_pytest_phase_only_when_requested(tmp_path, monkeypatch):
    """The /pytest slow extra joins --checks only when the run carries an
    unconsumed request: a default verdict's table lists only the checks
    that ran."""
    args = argparse.Namespace(
        worktree_root=str(tmp_path), vllm_ascend_dir=None, vllm_dir=None
    )
    wt = tmp_path / "wt"
    wt.mkdir()
    captured = []

    def fake_run_cmd(cmd, cwd, timeout, env=None):
        captured.append(cmd)
        out = tmp_path / "ci-results" / f"{wt.name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text('{"checks": [{"name": "n", "status": "passed"}]}')
        return "", 0

    monkeypatch.setattr(ci_harness, "run_cmd", fake_run_cmd)
    ci_harness.run_harness(tmp_path / "script.py", wt, args)
    assert (
        captured[0][captured[0].index("--checks") + 1] == "static,integration,accuracy"
    )
    ci_harness.run_harness(tmp_path / "script.py", wt, args, True)
    assert (
        captured[1][captured[1].index("--checks") + 1]
        == "static,integration,accuracy,pytest"
    )


def test_ensure_master_worktree_rebuilds_a_broken_worktree(tmp_path):
    """A master directory that is no longer a valid worktree (a failed
    add, an externally cleaned .git link) must heal via the rebuild
    branch, not abort every scan with an escaping rev-parse error."""
    import subprocess

    def sh(*cmd, cwd=None):
        subprocess.run(cmd, cwd=cwd, check=True, capture_output=True)

    seed = tmp_path / "seed"
    seed.mkdir()
    sh("git", "init", "-q", "-b", "master", str(seed))
    sh("git", "config", "user.email", "t@t", cwd=seed)
    sh("git", "config", "user.name", "t", cwd=seed)
    (seed / "f").write_text("x\n")
    sh("git", "add", ".", cwd=seed)
    sh("git", "commit", "-q", "-m", "x", cwd=seed)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=seed,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    repo = tmp_path / "refs.git"
    sh("git", "init", "-q", "--bare", str(repo))
    sh("git", "push", "-q", str(repo), "HEAD:refs/heads/master", cwd=seed)
    root = tmp_path / "root"
    broken = root / "master"
    broken.mkdir(parents=True)  # a plain directory: rev-parse fails on it
    wt = ci_harness.ensure_master_worktree(repo, root, sha)
    assert (wt / "f").read_text() == "x\n"


def test_client_login_degrades_on_a_wrong_user_payload(monkeypatch):
    """A /user response that is not the expected object degrades exactly
    like a failed request: login None, the reason recorded — not an
    AttributeError out of the constructor."""
    monkeypatch.setattr(
        ci_client.GitCodeClient, "get", lambda self, path: ["not", "a", "dict"]
    )
    degraded = ci_client.GitCodeClient("t")
    assert degraded.login is None
    assert degraded.login_error
