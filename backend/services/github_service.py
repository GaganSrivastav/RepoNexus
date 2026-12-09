"""GitHub REST API client with error, private-repo, and rate-limit handling."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import quote

import requests


GITHUB_API_BASE = "https://api.github.com"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com"
DEFAULT_TIMEOUT_SECONDS = 12
MAX_FETCH_WORKERS = 6


class GitHubServiceError(Exception):
    """Domain exception representing GitHub API or network failures."""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
        error_code: str = "github_error",
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details or {}


class GitHubService:
    """Fetches repository metadata, git trees, and source files from GitHub."""

    def __init__(
        self,
        token: str | None = None,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        session: requests.Session | None = None,
    ):
        self.token = token if token is not None else os.environ.get("GITHUB_TOKEN")
        self.timeout = timeout
        self.session = session or requests.Session()

    def _api_headers(self, token_override: str | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "RepoNexus-CodeIntelligence/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        effective_token = token_override if token_override is not None else self.token
        if effective_token:
            headers["Authorization"] = f"Bearer {effective_token}"
        return headers

    def _raise_for_api_response(self, response: requests.Response, context: str) -> None:
        if response.ok:
            return

        status = response.status_code
        remaining = response.headers.get("X-RateLimit-Remaining")
        reset_at = response.headers.get("X-RateLimit-Reset")

        if status == 429 or (status == 403 and remaining == "0"):
            raise GitHubServiceError(
                "GitHub API rate limit exceeded. Try again later or configure GITHUB_TOKEN on the server.",
                status_code=429,
                error_code="rate_limit_exceeded",
                details={"rate_limit_reset": reset_at},
            )

        if status == 404:
            raise GitHubServiceError(
                "Repository not found or it is private. RepoNexus can only access public repositories unless a valid GITHUB_TOKEN is configured.",
                status_code=404,
                error_code="repo_not_found_or_private",
            )

        if status == 401:
            raise GitHubServiceError(
                "GitHub API rejected the configured authentication token.",
                status_code=401,
                error_code="github_unauthorized",
            )

        if status == 403:
            raise GitHubServiceError(
                f"GitHub API denied access while {context}. The repository may be private or restricted.",
                status_code=403,
                error_code="github_forbidden",
            )

        if status == 409:
            raise GitHubServiceError(
                "This GitHub repository appears to be empty (no commits or default branch tree found).",
                status_code=422,
                error_code="empty_repository",
            )

        raise GitHubServiceError(
            f"GitHub API returned unexpected status {status} while {context}.",
            status_code=502,
            error_code="github_upstream_error",
        )

    def fetch_repository_metadata(
        self, owner: str, repo: str, token_override: str | None = None
    ) -> dict[str, Any]:
        """Retrieve repository metadata via GitHub REST API."""
        url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}"
        try:
            response = self.session.get(
                url, headers=self._api_headers(token_override), timeout=self.timeout
            )
        except requests.Timeout as exc:
            raise GitHubServiceError(
                "Timed out while contacting GitHub API for repository metadata.",
                status_code=504,
                error_code="github_timeout",
            ) from exc
        except requests.RequestException as exc:
            raise GitHubServiceError(
                f"Network error contacting GitHub API: {exc}",
                status_code=502,
                error_code="github_network_error",
            ) from exc

        self._raise_for_api_response(response, "fetching repository metadata")
        data = response.json()

        license_info = data.get("license") or {}
        return {
            "owner": (data.get("owner") or {}).get("login", owner),
            "name": data.get("name", repo),
            "full_name": data.get("full_name", f"{owner}/{repo}"),
            "description": data.get("description") or "",
            "default_branch": data.get("default_branch") or "main",
            "html_url": data.get("html_url", f"https://github.com/{owner}/{repo}"),
            "primary_language": data.get("language"),
            "stars": data.get("stargazers_count", 0),
            "forks": data.get("forks_count", 0),
            "open_issues": data.get("open_issues_count", 0),
            "size_kb": data.get("size", 0),
            "license": license_info.get("spdx_id") or license_info.get("name"),
            "topics": data.get("topics") or [],
            "is_private": bool(data.get("private", False)),
            "updated_at": data.get("updated_at"),
        }

    def fetch_repository_tree(
        self, owner: str, repo: str, branch: str, token_override: str | None = None
    ) -> tuple[list[dict[str, Any]], bool]:
        """Retrieve recursive git tree entries and whether GitHub truncated the tree."""
        encoded_branch = quote(branch, safe="")
        url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/git/trees/{encoded_branch}"
        try:
            response = self.session.get(
                url,
                params={"recursive": "1"},
                headers=self._api_headers(token_override),
                timeout=self.timeout,
            )
        except requests.Timeout as exc:
            raise GitHubServiceError(
                "Timed out while retrieving repository file tree from GitHub.",
                status_code=504,
                error_code="github_timeout",
            ) from exc
        except requests.RequestException as exc:
            raise GitHubServiceError(
                f"Network error retrieving repository file tree: {exc}",
                status_code=502,
                error_code="github_network_error",
            ) from exc

        self._raise_for_api_response(response, "fetching repository file tree")
        payload = response.json()
        return payload.get("tree", []), bool(payload.get("truncated", False))

    def fetch_file_content(
        self,
        owner: str,
        repo: str,
        branch: str,
        file_path: str,
        max_bytes: int,
        token_override: str | None = None,
    ) -> str | None:
        """Fetch raw UTF-8 source text for a single file, respecting max_bytes."""
        encoded_branch = quote(branch, safe="")
        encoded_path = quote(file_path, safe="/")
        url = f"{GITHUB_RAW_BASE}/{owner}/{repo}/{encoded_branch}/{encoded_path}"
        headers = {"User-Agent": "RepoNexus-CodeIntelligence/1.0"}
        effective_token = token_override if token_override is not None else self.token
        if effective_token:
            headers["Authorization"] = f"Bearer {effective_token}"

        try:
            response = self.session.get(url, headers=headers, timeout=self.timeout)
        except requests.RequestException:
            return None

        if not response.ok:
            return None

        raw_bytes = response.content
        if len(raw_bytes) > max_bytes:
            return None

        # Skip binary content containing null bytes
        if b"\x00" in raw_bytes:
            return None

        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return raw_bytes.decode("utf-8", errors="replace")

    def fetch_files_batch(
        self,
        owner: str,
        repo: str,
        branch: str,
        paths: list[str],
        max_bytes: int,
        token_override: str | None = None,
    ) -> dict[str, str]:
        """Concurrently fetch file contents for prioritized source paths."""
        if not paths:
            return {}

        results: dict[str, str] = {}
        worker_count = min(MAX_FETCH_WORKERS, len(paths))

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_map = {
                executor.submit(
                    self.fetch_file_content,
                    owner,
                    repo,
                    branch,
                    path,
                    max_bytes,
                    token_override,
                ): path
                for path in paths
            }
            for future in as_completed(future_map):
                path = future_map[future]
                try:
                    content = future.result()
                    if content is not None:
                        results[path] = content
                except Exception:
                    continue

        return results
