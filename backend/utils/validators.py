"""Input and URL validation utilities for RepoNexus."""

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from threading import Lock
from urllib.parse import urlparse


GITHUB_HOSTS = {"github.com", "www.github.com"}
SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by client IP and endpoint."""

    def __init__(self) -> None:
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, key: str, max_requests: int, window_seconds: int) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for the given rate-limit bucket key."""
        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= max_requests:
                retry_after = max(1, int(window_seconds - (now - bucket[0])))
                return False, retry_after

            bucket.append(now)
            return True, 0


rate_limiter = InMemoryRateLimiter()


class RepoValidationError(ValueError):
    """Raised when a repository request payload or GitHub URL is invalid."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ParsedGitHubRepo:
    """Normalized owner and repository identifier extracted from a GitHub URL."""

    owner: str
    repo: str
    slug: str
    normalized_url: str


def parse_github_url(repo_url: object) -> ParsedGitHubRepo:
    """Validate a GitHub repository URL and return owner/repo metadata."""
    if not isinstance(repo_url, str) or not repo_url.strip():
        raise RepoValidationError(
            "Repository URL is required (e.g., https://github.com/owner/repository)."
        )

    cleaned = repo_url.strip()
    parsed = urlparse(cleaned)

    if parsed.scheme not in {"http", "https"}:
        raise RepoValidationError(
            "Invalid URL scheme. Use https://github.com/owner/repository."
        )

    host = (parsed.hostname or "").lower()
    if host not in GITHUB_HOSTS:
        raise RepoValidationError(
            "Only github.com repository URLs are supported."
        )

    segments = [seg for seg in parsed.path.split("/") if seg]
    if len(segments) < 2:
        raise RepoValidationError(
            "Incomplete GitHub URL. Provide both owner and repository name (github.com/owner/repo)."
        )

    if len(segments) > 2:
        raise RepoValidationError(
            "Please provide the root repository URL (https://github.com/owner/repository) rather than a sub-path."
        )

    owner = segments[0]
    repo = segments[1]
    if repo.lower().endswith(".git"):
        repo = repo[:-4]

    if not owner or not repo or owner in {".", ".."} or repo in {".", ".."}:
        raise RepoValidationError("Invalid GitHub owner or repository name.")

    if not SEGMENT_PATTERN.match(owner) or not SEGMENT_PATTERN.match(repo):
        raise RepoValidationError(
            "Repository owner or name contains unsupported characters."
        )

    return ParsedGitHubRepo(
        owner=owner,
        repo=repo,
        slug=f"{owner}/{repo}",
        normalized_url=f"https://github.com/{owner}/{repo}",
    )
