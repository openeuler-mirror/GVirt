"""The GitCode API surface the bot talks through.

One client owns every HTTP call — comments, PR listings, posting and
editing — plus the bot's stdout logger, shared by every module. The
token never leaves this class's session: the entry scrubs every
secret-shaped variable from the environment before any subprocess runs,
and nothing here re-exports the token anywhere.
"""

from __future__ import annotations

import time

import requests

GITCODE_API_BASE = "https://gitcode.com/api/v5"
REPO_OWNER = "openeuler"
REPO_NAME = "GVirt"

API_TIMEOUT = 30


def log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


class GitCodeClient:
    def __init__(self, token: str, login: str | None = None):
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"
        # Freshness acknowledges any bot account's marker comment
        # (cross-instance convergence), so the login is only needed to
        # target this account's own comments in replace mode. --login
        # supplies it for tokens whose GET /user is scope-blocked
        # (fine-grained PATs often exclude the user-info scope);
        # login_error records why resolution failed for the startup log.
        self.login_error = None
        if login is not None:
            self.login = login
            return
        try:
            # Not every /user payload is the expected object; a wrong
            # shape degrades exactly like a failed request.
            self.login = (self.get("/user") or {}).get("login")
        except (requests.RequestException, ValueError, AttributeError) as e:
            self.login = None
            self.login_error = str(e)

    def request(
        self,
        method: str,
        path: str,
        params: dict | None = None,
        json_body: dict | None = None,
    ):
        response = self.session.request(
            method,
            f"{GITCODE_API_BASE}{path}",
            params=params,
            json=json_body,
            timeout=API_TIMEOUT,
        )
        response.raise_for_status()
        return response

    def get(self, path: str, params: dict | None = None):
        return self.request("GET", path, params=params).json()

    def get_open_prs(self) -> list:
        return self.get_paged(
            f"/repos/{REPO_OWNER}/{REPO_NAME}/pulls", params={"state": "open"}
        )

    def get_paged(
        self, path: str, params: dict | None = None, per_page: int = 50
    ) -> list:
        items, page = [], 1
        while True:
            batch = self.get(
                path, params={**(params or {}), "page": page, "per_page": per_page}
            )
            if not isinstance(batch, list) or not batch:
                return items
            items.extend(batch)
            if len(batch) < per_page:
                return items
            page += 1

    def get_pr_comments(self, pr_number: int) -> list:
        return self.get_paged(
            f"/repos/{REPO_OWNER}/{REPO_NAME}/pulls/{pr_number}/comments"
        )

    def get_pr_files(self, pr_number: int) -> list:
        return self.get_paged(
            f"/repos/{REPO_OWNER}/{REPO_NAME}/pulls/{pr_number}/files", per_page=100
        )

    def get_pr_head(self, pr_number: int) -> dict | None:
        # The first entry of the commits listing is the newest commit —
        # the endpoint's documented order, and the basis for the head
        # pre-checks. (Not the only source of truth: the scan re-fetches
        # the head sha via git before any real work, so a listing that
        # lags a just-pushed commit only delays the check by one scan.)
        commits = self.get(f"/repos/{REPO_OWNER}/{REPO_NAME}/pulls/{pr_number}/commits")
        if isinstance(commits, list) and commits:
            return commits[0]
        return None

    def post_pr_comment(self, pr_number: int, body: str) -> dict | None:
        # The response's note_id is the created comment's numeric id (the
        # acks' anchor); its id is the discussion hash it opened.
        try:
            return self.request(
                "POST",
                f"/repos/{REPO_OWNER}/{REPO_NAME}/pulls/{pr_number}/comments",
                json_body={"body": body},
            ).json()
        except (requests.RequestException, ValueError) as e:
            log(f"Error posting comment to PR #{pr_number}: {e}")
            return None

    def reply_pr_comment(
        self, pr_number: int, discussion_id: str, body: str
    ) -> dict | None:
        """Post a reply nested into a comment's discussion thread — the
        same comments endpoint with the parent's discussion_id. Returns
        the created reply or None on failure; the caller decides the
        fallback."""
        try:
            return self.request(
                "POST",
                f"/repos/{REPO_OWNER}/{REPO_NAME}/pulls/{pr_number}/comments",
                json_body={"body": body, "discussion_id": discussion_id},
            ).json()
        except (requests.RequestException, ValueError) as e:
            log(f"Error replying on PR #{pr_number}: {e}")
            return None

    def patch_pr_comment(self, comment_id: int, body: str) -> bool:
        # The replace mode's target: the platform lets only a comment's
        # author edit it, so in-place updates stay within this account's own
        # comments — the placeholder flow's comment qualifies.
        try:
            self.request(
                "PATCH",
                f"/repos/{REPO_OWNER}/{REPO_NAME}/pulls/comments/{comment_id}",
                json_body={"body": body},
            )
            return True
        except requests.RequestException as e:
            log(f"Error editing comment {comment_id}: {e}")
            return False
