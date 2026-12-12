"""Ingest git history + issues/PRs into ``data/index.json`` (schema v1).

Pure Python standard library. Corpus: local clones of the public repos
(default ``~/workspace/checked``), treated as **read-only** -- only
``git log`` / ``git show`` / ``git diff-tree`` style reads run inside them,
never a write. Issues and PRs come from the GitHub API via the ``gh`` CLI
(responses cached under ``.cache/``, which is gitignored).

Exclusions (hard rules)
-----------------------
* The ``scoreboard-pro`` clone is excluded entirely (owner hold), as is
  any repo whose name clearly is ScoreCast. Documented here and in the
  README note in the PR that introduced this module.
* Credential-named files (``.env*``, ``*credential*``, ``*secret*``,
  ``*.pem``/``*.key``/...): their diffs are never fetched and their paths
  are never listed in a document.
* Every piece of text (title, body, added lines) is secret-scanned before
  indexing: private-key headers, token shapes (``ghp_``/``github_pat_``/
  ``sk-``/``AKIA``/``xox...``/...), JWT shapes (``eyJ...``) and quoted
  credential assignments (``password = "..."``). A document containing a
  credential shape is dropped whole. Findings are reported by existence
  only (repo + file/kind), never by value. ``scan_index`` re-runs the same
  scan over the finished index; ``write_index`` refuses to write a dirty
  index.

What a document is
------------------
One document per commit / PR / issue (see SCHEMA.md). Commit documents
carry SHA, date, author, subject+body, files changed, and -- for *small*
diffs only -- capped added-lines text. "Small" is decided from
``git log --numstat`` metadata (<= ``SMALL_DIFF_MAX_FILES`` files and
<= ``SMALL_DIFF_MAX_ADDED`` added lines) *before* any patch is fetched, so
work stays bounded; large commits (initial imports, shallow-boundary
commits whose parent is not in the clone, bulk audits) are indexed by
message + file list only. Trade-off: "why" questions about code that
landed in a huge commit must be answered from its message/files, not its
diff text.

Selection / pruning (target index <= ~12 MB)
-------------------------------------------
1. **Commit budget with per-repo quotas.** At most ``MAX_COMMITS`` commit
   documents are kept. Each repo's quota is proportional to
   ``sqrt(its commit count)`` (floor ``MIN_REPO_COMMITS``, cap
   ``MAX_REPO_COMMITS``), so every repo is represented but history-rich
   repos get more room. Within a repo the timeline is split into as many
   buckets as the quota and the most message-rich commit of each bucket
   wins (subject+body length, then files touched): coverage is spread
   evenly across time instead of clustering on recent work. Selection
   happens on log metadata, before any diff is fetched.
   Note: the current clones are shallow (a handful of commits each), so
   today every commit fits the budget and quotas do not bind; they exist
   so a future full-history corpus stays bounded.
2. **Issues/PRs capped** at the most recent ``MAX_ISSUES_PER_REPO`` /
   ``MAX_PRS_PER_REPO`` per repo (one API page each).
3. **Field weighting baked into tf/len** (BM25F-style): title/message
   subject tokens x3; repo-name tokens x2 (all types) and file-path
   tokens x2 (commits); body/added-lines tokens x1. ``len`` is the
   weighted token total, so length normalisation sees the same document
   the term frequencies describe.
4. **Stored text cap.** ``text`` is capped at ``TEXT_CAP`` chars;
   ``tf``/``len`` describe the full document (body up to
   ``BODY_TF_CAP`` chars, added lines up to ``ADDED_LINES_CAP`` chars --
   caps that bound pathological bodies/diffs). Trade-off: excerpts can
   only quote the stored head.
5. **Per-document tf cap + ultra-common pruning.** Only the best
   ``TF_CAP`` terms per document survive (ranked by weighted frequency,
   corpus-commonness as tie-break); pure-digit and >32-char tokens
   (hashes, ids) and terms in > ``MAX_DF_FRACTION`` of documents are
   dropped. ``df``/``avg_len`` are computed over the shipped documents.
6. **Size guard.** If the serialised index would exceed
   ``MAX_INDEX_BYTES``, the tf cap and stored-text cap step down
   (120/700 -> 80/500 -> 50/350 -> 30/200) until it fits; ``len`` still
   describes the full document. Trade-off: rarer terms / longer excerpts
   are sacrificed before any document is dropped.
7. Lockfiles, minified/generated files and binary files never contribute
   added-lines text (noise, not rationale); their paths still appear in
   ``files`` (capped at ``FILES_CAP`` paths per commit).

Tokenisation is copied verbatim from Ask My Repos' ``retrieval.py``;
Worker B's ``retrieval.py`` here must carry the identical ``tokenize``.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "STOPWORDS",
    "tokenize",
    "build_index",
    "assemble_index",
    "write_index",
    "scan_text",
    "has_secret",
    "scan_index",
    "is_credential_filename",
    "is_excluded_repo",
    "discover_repos",
    "parse_remote_url",
    "parse_git_log",
    "parse_numstat",
    "extract_added_lines",
    "select_commits",
    "build_commit_document",
    "build_issue_document",
    "build_pr_document",
]

OWNER = "Geltrax69"

# --- selection / pruning knobs (see module docstring) ----------------------
MAX_COMMITS = 3500
MIN_REPO_COMMITS = 10
MAX_REPO_COMMITS = 600
MAX_PRS_PER_REPO = 100
MAX_ISSUES_PER_REPO = 100
TEXT_CAP = 700
ADDED_LINES_CAP = 6000
BODY_TF_CAP = 20_000
SMALL_DIFF_MAX_FILES = 25
SMALL_DIFF_MAX_ADDED = 600
FILES_CAP = 50
TF_CAP = 120
MAX_DF_FRACTION = 0.40
MAX_INDEX_BYTES = 12_000_000
MAX_ADDED_LINE_CHARS = 300  # longer added lines are minified/data, skipped

# Repos never ingested: owner hold + ScoreCast (see module docstring).
EXCLUDED_REPOS = frozenset({"scoreboard-pro"})

# Must match retrieval exactly.
STOPWORDS = frozenset(
    """
    the a an and or of to in is it for on with as by at from this that be are
    was were will would can could should has have had not but if then else
    when where which who what how all any each other some such no nor only
    own same so than too very just into over after before between through
    during out up down about against below above under again further once
    here there why am do does did doing i you he she we they me him her us
    them my your his its our their
    """.split()
)

_RAW_TOKEN = re.compile(r"[A-Za-z0-9_]+")
# Camel-case / acronym / digit-run splitter for one underscore-free piece:
# "CampfireCooking" -> Campfire, Cooking; "HTTPServer" -> HTTP, Server;
# "sha256" -> sha, 256.
_SUB_TOKEN = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z][a-z]+|[a-z]+|[0-9]+")


def _keep(token: str) -> bool:
    return len(token) >= 2 and token not in STOPWORDS and any(
        ch.isalnum() for ch in token
    )


def tokenize(text: str) -> list[str]:
    """Tokenise exactly as ingest does.

    Lowercase; split on anything that is not ``[a-z0-9_]``; also split
    snake_case and camelCase identifiers into sub-tokens and emit those
    alongside the whole token; drop tokens shorter than 2 characters and
    drop stopwords.

    >>> tokenize("How does Campfire_Cooking simulation work?")
    ['campfire_cooking', 'campfire', 'cooking', 'simulation', 'work']
    >>> tokenize("wallpaper")
    ['wallpaper']
    """
    tokens: list[str] = []
    for raw in _RAW_TOKEN.findall(text or ""):
        whole = raw.lower()
        if _keep(whole):
            tokens.append(whole)
        for piece in raw.split("_"):
            for sub in _SUB_TOKEN.findall(piece):
                sub = sub.lower()
                if sub != whole and _keep(sub):
                    tokens.append(sub)
    return tokens


# --- secret scanning --------------------------------------------------------
# Credential-named files: excluded entirely, diffs never fetched.
_SECRET_NAME = re.compile(
    r"(^\.env($|\.)|credential|secret|\.pem$|\.key$|\.p12$|\.pfx$|"
    r"\.keystore$|\.jks$|^id_rsa|^id_ed25519|^id_ecdsa|service[-_]?account|"
    r"google-services|api[-_]?key|access[-_]?token|private[-_]?key|"
    r"keystore\.properties|local\.properties$|^\.npmrc$|^\.pypirc$|"
    r"^\.netrc$|^auth\.json$|\.htpasswd$)",
    re.IGNORECASE,
)
# Strong credential shapes inside text: drop the document outright.
# Each pattern is named so findings can be reported without values.
# The (?<![A-Za-z0-9]) guards keep ordinary words from matching token
# shapes mid-word (e.g. "task-zombie-..." contains "sk-zombie-...").
_SECRET_PATTERNS = (
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("github-token", re.compile(
        r"(?<![A-Za-z0-9])(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|"
        r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{20,}")),
    ("api-key-sk", re.compile(
        r"(?<![A-Za-z0-9])sk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("aws-access-key", re.compile(r"(?<![A-Za-z0-9])(AKIA|ASIA)[0-9A-Z]{16}")),
    ("slack-token", re.compile(r"(?<![A-Za-z0-9])xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("google-api-key", re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{35}")),
    ("gitlab-token", re.compile(r"(?<![A-Za-z0-9])glpat-[A-Za-z0-9_-]{20,}")),
    ("jwt", re.compile(
        r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
        r"\.[A-Za-z0-9_-]{5,}")),
)
# Quoted credential assignments, e.g. password = "hunter2hunter2".
# Placeholder/fixture values are allowed through.
_CREDENTIAL_ASSIGN = re.compile(
    r"""(?i)(?:api[_-]?key|secret|password|passwd|access[_-]?token|"""
    r"""auth[_-]?token|token)\s*[:=]\s*["']([A-Za-z0-9_\-+/=]{12,})["']"""
)
_PLACEHOLDER = re.compile(
    r"(?i)(your|example|placeholder|xxxx|change|test|fake|dummy|mock|"
    r"sample|demo|todo|insert|replace|redacted|firebase_|_here|\.\.\.)"
)


def is_credential_filename(path: str) -> bool:
    """True if any path component is credential-named (never indexed)."""
    return any(_SECRET_NAME.search(part) for part in path.split("/"))


def scan_text(text: str) -> list[str]:
    """Names of credential patterns found in ``text`` (never values)."""
    if not text:
        return []
    found = [name for name, pat in _SECRET_PATTERNS if pat.search(text)]
    if any(not _PLACEHOLDER.search(m.group(1))
           for m in _CREDENTIAL_ASSIGN.finditer(text)):
        found.append("credential-assignment")
    return found


def has_secret(text: str) -> bool:
    return bool(scan_text(text))


def scan_index(index: dict) -> list[dict]:
    """Re-run the secret scan over a finished index.

    Returns findings as ``{"id": ..., "pattern": ...}`` (existence only).
    Checks every document's title/text/files plus the serialised payload
    for strong shapes (which also covers tf/df terms).
    """
    findings: list[dict] = []
    for doc in index.get("documents") or []:
        blob = "\n".join(
            [doc.get("title") or "", doc.get("text") or ""]
            + list(doc.get("files") or [])
        )
        for pattern in scan_text(blob):
            findings.append({"id": doc.get("id"), "pattern": pattern})
        for path in doc.get("files") or []:
            if is_credential_filename(path):
                findings.append({"id": doc.get("id"),
                                 "pattern": "credential-filename"})
    payload = json.dumps(index, ensure_ascii=False)
    for name, pat in _SECRET_PATTERNS:
        if pat.search(payload):
            findings.append({"id": "<index>", "pattern": name})
    return findings


# --- corpus discovery -------------------------------------------------------

def is_excluded_repo(name: str) -> bool:
    """Owner-hold / ScoreCast exclusion, by clone dir or remote name."""
    lower = name.lower()
    return lower in EXCLUDED_REPOS or "scorecast" in lower.replace("-", "")


_REMOTE_URL = re.compile(
    r"(?:git@[^:]+:|https?://[^/]+/|ssh://git@[^/]+/)"
    r"(?P<owner>[^/]+)/(?P<repo>[^/]+?)(?:\.git)?/?$"
)


def parse_remote_url(url: str) -> tuple[str, str] | None:
    """``(owner, repo)`` from a GitHub remote URL, or None."""
    match = _REMOTE_URL.search((url or "").strip())
    if not match:
        return None
    return match.group("owner"), match.group("repo")


def _remote_url(repo_dir: Path) -> str | None:
    """Origin URL read from ``.git/config`` as plain text (no git run)."""
    git_dir = repo_dir / ".git"
    if git_dir.is_file():  # worktree/submodule pointer: "gitdir: <path>"
        try:
            pointer = git_dir.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if pointer.startswith("gitdir:"):
            git_dir = Path(pointer[len("gitdir:"):].strip())
            if not git_dir.is_absolute():
                git_dir = (repo_dir / git_dir).resolve()
    try:
        config = (git_dir / "config").read_text(
            encoding="utf-8", errors="replace")
    except OSError:
        return None
    in_origin = False
    for line in config.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_origin = stripped == '[remote "origin"]'
        elif in_origin and stripped.startswith("url"):
            return stripped.split("=", 1)[1].strip()
    return None


def discover_repos(corpus: Path) -> tuple[list[dict], list[dict]]:
    """``(repos, skipped)`` for a directory of clones (read-only).

    Each repo is ``{"name", "dir"}``. The clone dir name is the repo
    name, verified against the origin remote where readable: on a name
    mismatch the remote name wins (citation URLs must resolve), and a
    clone whose remote owner is not the index owner is skipped -- it is
    not one of the public repos this index claims to cover.
    """
    repos: list[dict] = []
    skipped: list[dict] = []
    for entry in sorted(Path(corpus).iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue  # loose file: belongs to no repo, no honest URL
        if is_excluded_repo(entry.name):
            skipped.append({"name": entry.name, "reason": "excluded"})
            continue
        if not (entry / ".git").exists():
            skipped.append({"name": entry.name, "reason": "not-a-repo"})
            continue
        name = entry.name
        remote = parse_remote_url(_remote_url(entry) or "")
        if remote:
            owner, remote_name = remote
            if is_excluded_repo(remote_name):
                skipped.append({"name": entry.name, "reason": "excluded"})
                continue
            if owner != OWNER:
                skipped.append({"name": entry.name,
                                "reason": f"remote-owner-{owner}"})
                continue
            name = remote_name
        repos.append({"name": name, "dir": entry})
    return repos, skipped


# --- git history (read-only) ------------------------------------------------

_RECORD = "\x1e"
_FIELD = "\x1f"
_LOG_FORMAT = _RECORD + _FIELD.join(
    ["%H", "%aI", "%an", "%P", "%s", "%b"])


def _git(repo_dir: Path, *args: str, timeout: int = 120) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True, text=True, errors="replace",
        timeout=timeout, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args[:2])} failed in {repo_dir.name}: "
            f"{result.stderr.strip()[:200]}")
    return result.stdout


def parse_git_log(raw: str) -> list[dict]:
    """Parse ``git log`` output in ``_LOG_FORMAT`` into commit dicts."""
    commits = []
    for record in raw.split(_RECORD):
        record = record.strip("\n")
        if not record.strip():
            continue
        parts = record.split(_FIELD, 5)
        if len(parts) < 6:
            continue
        sha, date, author, parents, subject, body = parts
        commits.append({
            "sha": sha.strip(),
            "date": date.strip(),
            "author": author.strip() or None,
            "parents": parents.split(),
            "subject": subject.strip(),
            "body": body.strip(),
        })
    return commits


def parse_numstat(raw: str) -> dict[str, list[dict]]:
    """Parse ``git log --numstat --format=<RS>%H`` into per-sha file stats.

    Binary files report ``-`` counts; those become ``added=None``.
    Rename entries (``old => new``) keep the new path.
    """
    stats: dict[str, list[dict]] = {}
    current: str | None = None
    # NB: split("\n"), not splitlines() -- \x1e is a line boundary there.
    for line in raw.split("\n"):
        if line.startswith(_RECORD):
            current = line[len(_RECORD):].strip()
            stats.setdefault(current, [])
            continue
        if current is None or "\t" not in line:
            continue
        parts = line.split("\t", 2)
        if len(parts) < 3:
            continue
        added_s, deleted_s, path = parts
        if " => " in path:
            path = path.split(" => ", 1)[1].strip("{}")
        stats[current].append({
            "path": path,
            "added": int(added_s) if added_s.isdigit() else None,
            "deleted": int(deleted_s) if deleted_s.isdigit() else None,
        })
    return stats


def read_history(repo_dir: Path) -> list[dict]:
    """All commits on HEAD with per-commit file stats (metadata only).

    Two ``git log`` passes: messages, then ``--numstat`` (merge diffs
    against the first parent, root diff included). No patch text is
    fetched here -- that happens later, for selected small diffs only.
    """
    commits = parse_git_log(_git(
        repo_dir, "log", "--no-color", f"--format={_LOG_FORMAT}", "HEAD"))
    numstat = parse_numstat(_git(
        repo_dir, "log", "--no-color", "--root",
        "--diff-merges=first-parent", "--numstat",
        f"--format={_RECORD}%H", "HEAD"))
    for commit in commits:
        commit["file_stats"] = numstat.get(commit["sha"], [])
    return commits


_LOCKFILES = frozenset({
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "pubspec.lock",
    "cargo.lock", "go.sum", "composer.lock", "gemfile.lock", "poetry.lock",
    "pipfile.lock", "flake.lock", "bun.lockb",
})
_NOISE_NAME = re.compile(
    r"(\.min\.(js|css)$|\.map$|\.g\.dart$|\.freezed\.dart$|\.snap$|"
    r"\.bundle\.js$|_pb2\.py$|\.pb\.go$)",
    re.IGNORECASE,
)


def _added_lines_worth_fetching(path: str) -> bool:
    name = path.split("/")[-1].lower()
    return (not is_credential_filename(path)
            and name not in _LOCKFILES
            and not _NOISE_NAME.search(name))


def extract_added_lines(patch: str, cap: int = ADDED_LINES_CAP) -> str:
    """Added-line text from a unified diff, capped, minified lines skipped."""
    lines: list[str] = []
    total = 0
    for line in patch.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        text = line[1:]
        if len(text) > MAX_ADDED_LINE_CHARS or not text.strip():
            continue
        lines.append(text)
        total += len(text) + 1
        if total >= cap:
            break
    return "\n".join(lines)[:cap]


def fetch_added_lines(repo_dir: Path, commit: dict) -> str:
    """Patch text for one small commit, credential files never requested.

    The pathspec lists exactly the non-credential, non-noise files, so a
    credential file's diff is never even read out of git.
    """
    paths = [s["path"] for s in commit["file_stats"]
             if s["added"] and _added_lines_worth_fetching(s["path"])]
    if not paths:
        return ""
    patch = _git(repo_dir, "show", "--no-color", "--format=", "-U0",
                 "--root", commit["sha"], "--", *paths, timeout=60)
    return extract_added_lines(patch)


def is_small_diff(commit: dict) -> bool:
    stats = commit.get("file_stats") or []
    added = sum(s["added"] or 0 for s in stats)
    return (len(stats) <= SMALL_DIFF_MAX_FILES
            and added <= SMALL_DIFF_MAX_ADDED)


# --- quota selection --------------------------------------------------------

def _richness(commit: dict) -> tuple:
    """Message-rich first: subject+body length, then files touched."""
    message = len(commit.get("subject") or "") + len(commit.get("body") or "")
    return (message, len(commit.get("file_stats") or []), commit["sha"])


def select_commits(commits_by_repo: dict[str, list[dict]],
                   budget: int = MAX_COMMITS) -> dict[str, list[dict]]:
    """Per-repo sqrt quotas; time-spread, message-rich selection inside.

    Quotas are sqrt-proportional to commit count with a floor and a cap.
    Within a repo, commits are sorted by date, split into ``quota``
    contiguous time buckets, and the richest commit of each bucket is
    kept -- even temporal coverage, best message per era.
    """
    total = sum(len(v) for v in commits_by_repo.values())
    if total <= budget:
        return {repo: list(commits)
                for repo, commits in commits_by_repo.items()}
    weights = {repo: math.sqrt(len(commits))
               for repo, commits in commits_by_repo.items() if commits}
    weight_sum = sum(weights.values()) or 1.0
    selected: dict[str, list[dict]] = {}
    for repo, commits in commits_by_repo.items():
        if not commits:
            selected[repo] = []
            continue
        quota = int(round(budget * weights[repo] / weight_sum))
        quota = max(MIN_REPO_COMMITS, min(MAX_REPO_COMMITS, quota))
        quota = min(quota, len(commits))
        ordered = sorted(commits, key=lambda c: (c["date"], c["sha"]))
        chosen: list[dict] = []
        for bucket in range(quota):
            start = bucket * len(ordered) // quota
            end = (bucket + 1) * len(ordered) // quota
            window = ordered[start:end] or ordered[start:start + 1]
            chosen.append(max(window, key=_richness))
        # Buckets are disjoint, so no duplicates; keep chronological.
        selected[repo] = sorted(chosen, key=lambda c: (c["date"], c["sha"]))
    return selected


# --- document building ------------------------------------------------------
# Field weights baked into tf/len: title x3, repo/path x2, body x1.
TITLE_WEIGHT = 3
REPO_PATH_WEIGHT = 2
BODY_WEIGHT = 1


def _weighted_tf(title: str, repo: str, paths: list[str],
                 body: str) -> tuple[Counter, int]:
    tf: Counter = Counter()
    for token in tokenize(title):
        tf[token] += TITLE_WEIGHT
    path_text = " ".join(p.rsplit(".", 1)[0].replace("/", " ")
                         for p in paths)
    for token in tokenize(f"{repo} {path_text}"):
        tf[token] += REPO_PATH_WEIGHT
    for token in tokenize(body[:BODY_TF_CAP]):
        tf[token] += BODY_WEIGHT
    return tf, sum(tf.values())


def _document(*, repo: str, doc_type: str, key: str, date: str,
              title: str, text: str, url: str, sha: str | None,
              number: int | None, author: str | None,
              files: list[str], body_for_tf: str) -> dict | None:
    """One schema document, or None if any indexed text is credential-shaped.

    Returns the document with private ``_tf``/``_len``; ``assemble_index``
    prunes and strips those. The secret scan covers title, stored text
    and the full body/added-lines text feeding tf.
    """
    if has_secret(title) or has_secret(text) or has_secret(body_for_tf):
        return None
    tf, length = _weighted_tf(title, repo, files, body_for_tf)
    if not tf:
        return None
    return {
        "id": f"{repo}:{doc_type}:{key}",
        "repo": repo,
        "type": doc_type,
        "date": date,
        "title": title,
        "text": text[:TEXT_CAP],
        "url": url,
        "sha": sha,
        "number": number,
        "author": author,
        "files": files,
        "_tf": tf,
        "_len": length,
    }


def build_commit_document(repo: str, commit: dict,
                          added_lines: str = "") -> dict | None:
    """Commit document; credential-named paths are dropped from ``files``."""
    files = [s["path"] for s in commit.get("file_stats") or []
             if not is_credential_filename(s["path"])][:FILES_CAP]
    body = (commit.get("body") or "").strip()
    text_parts = [p for p in (body, added_lines.strip()) if p]
    text = "\n".join(text_parts)
    if not text and files:
        text = "Files: " + ", ".join(files)
    return _document(
        repo=repo, doc_type="commit", key=commit["sha"],
        date=commit["date"], title=commit["subject"], text=text,
        url=f"https://github.com/{OWNER}/{repo}/commit/{commit['sha']}",
        sha=commit["sha"], number=None, author=commit.get("author"),
        files=files,
        body_for_tf="\n".join(p for p in (body, added_lines) if p),
    )


def _labels_text(item: dict) -> str:
    labels = item.get("labels") or []
    names = [label.get("name", "") if isinstance(label, dict) else str(label)
             for label in labels]
    return " ".join(n for n in names if n)


def build_issue_document(repo: str, issue: dict) -> dict | None:
    body = (issue.get("body") or "").strip()
    return _document(
        repo=repo, doc_type="issue", key=str(issue["number"]),
        date=issue.get("created_at") or "", title=issue.get("title") or "",
        text=body,
        url=f"https://github.com/{OWNER}/{repo}/issues/{issue['number']}",
        sha=None, number=int(issue["number"]),
        author=(issue.get("user") or {}).get("login"),
        files=[],
        body_for_tf="\n".join(p for p in (body, _labels_text(issue)) if p),
    )


def build_pr_document(repo: str, pr: dict) -> dict | None:
    body = (pr.get("body") or "").strip()
    return _document(
        repo=repo, doc_type="pr", key=str(pr["number"]),
        date=pr.get("created_at") or "", title=pr.get("title") or "",
        text=body,
        url=f"https://github.com/{OWNER}/{repo}/pull/{pr['number']}",
        sha=None, number=int(pr["number"]),
        author=(pr.get("user") or {}).get("login"),
        files=[],
        body_for_tf="\n".join(p for p in (body, _labels_text(pr)) if p),
    )


# --- GitHub issues/PRs via gh (cached) --------------------------------------

def _gh_api(path: str) -> list:
    result = subprocess.run(
        ["gh", "api", path], capture_output=True, text=True,
        errors="replace", timeout=60, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[:200] or "gh api failed")
    data = json.loads(result.stdout)
    return data if isinstance(data, list) else []


def fetch_github_items(repo: str, kind: str, cache_dir: Path,
                       refresh: bool = False) -> list[dict]:
    """Most recent issues or PRs for one repo, cached under ``.cache/``.

    ``kind`` is ``"issues"`` or ``"pulls"``; one page of 100 is the cap.
    The issues endpoint also returns PRs -- those are filtered out here
    (they arrive via the pulls endpoint as PR documents). Errors raise;
    the caller records and continues. Successful responses (including
    empty) are cached; errors are not, so a later run retries them.
    """
    cache_file = Path(cache_dir) / f"{repo}-{kind}.json"
    if cache_file.is_file() and not refresh:
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass  # corrupt cache: refetch
    cap = MAX_ISSUES_PER_REPO if kind == "issues" else MAX_PRS_PER_REPO
    items = _gh_api(
        f"repos/{OWNER}/{repo}/{kind}?state=all&per_page={cap}&page=1")
    if kind == "issues":
        items = [i for i in items if "pull_request" not in i]
    items = items[:cap]
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(items), encoding="utf-8")
    time.sleep(0.1)  # stay polite with the API across ~130 calls
    return items


# --- index assembly ---------------------------------------------------------

# (tf cap, stored-text cap) steps for the size guard, best first.
_PRUNE_STEPS = ((TF_CAP, TEXT_CAP), (80, 500), (50, 350), (30, 200))


def _prune_documents(documents: list[dict], tf_cap: int,
                     text_cap: int) -> tuple[list[dict], dict[str, int]]:
    df: Counter = Counter()
    for doc in documents:
        for term in doc["_tf"]:
            df[term] += 1
    ceiling = max(MAX_DF_FRACTION * len(documents), 20) if documents else 0
    final_df: Counter = Counter()
    shipped = []
    for doc in documents:
        items = [
            (term, count) for term, count in doc["_tf"].items()
            if not term.isdigit() and len(term) <= 32
            and df[term] <= ceiling
        ]
        items.sort(key=lambda kv: (-kv[1], -df[kv[0]], kv[0]))
        tf = dict(items[:tf_cap])
        for term in tf:
            final_df[term] += 1
        shipped.append({
            "id": doc["id"], "repo": doc["repo"], "type": doc["type"],
            "date": doc["date"], "title": doc["title"],
            "text": doc["text"][:text_cap], "url": doc["url"],
            "sha": doc["sha"], "number": doc["number"],
            "author": doc["author"], "files": doc["files"],
            "len": doc["_len"], "tf": tf,
        })
    return shipped, dict(final_df)


def assemble_index(documents: list[dict],
                   generated: str | None = None) -> dict:
    """Schema-v1 index dict from built documents (tf pruning + size guard)."""
    documents = sorted(
        documents,
        key=lambda d: (d["repo"], d["date"], d["type"], d["id"]))
    index: dict = {}
    for tf_cap, text_cap in _PRUNE_STEPS:
        shipped, df = _prune_documents(documents, tf_cap, text_cap)
        counts = Counter(d["type"] for d in shipped)
        index = {
            "version": 1,
            "generated": generated or datetime.now(timezone.utc)
            .strftime("%Y-%m-%dT%H:%M:%SZ"),
            "owner": OWNER,
            "stats": {
                "repos": len({d["repo"] for d in shipped}),
                "commits": counts.get("commit", 0),
                "prs": counts.get("pr", 0),
                "issues": counts.get("issue", 0),
                "documents": len(shipped),
            },
            "avg_len": (sum(d["len"] for d in shipped) / len(shipped)
                        if shipped else 0.0),
            "df": df,
            "documents": shipped,
        }
        size = len(json.dumps(index, ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8"))
        if size <= MAX_INDEX_BYTES:
            break
    return index


def build_index(corpus: Path, cache_dir: Path | None = None,
                fetch_github: bool = True, refresh_cache: bool = False,
                max_commits: int = MAX_COMMITS,
                github_fetcher=None) -> tuple[dict, dict]:
    """Build ``(index, report)`` from a corpus directory of clones.

    The report carries raw totals, exclusions, secret-drop findings
    (existence only: repo + kind/file) and API errors -- everything the
    PR body needs, none of it shipped in the index.
    """
    corpus = Path(corpus)
    if cache_dir is None:
        cache_dir = Path(__file__).resolve().parent / ".cache" / "gh"
    fetcher = github_fetcher or (
        lambda repo, kind: fetch_github_items(
            repo, kind, Path(cache_dir), refresh=refresh_cache))
    repos, skipped = discover_repos(corpus)
    report: dict = {
        "repos_discovered": len(repos),
        "skipped": skipped,
        "commits_raw": 0, "commits_selected": 0,
        "prs_raw": 0, "issues_raw": 0,
        "small_diffs": 0, "large_diffs": 0,
        "secret_drops": [], "api_errors": [], "history_errors": [],
    }
    histories: dict[str, list[dict]] = {}
    repo_dirs: dict[str, Path] = {}
    for repo in repos:
        try:
            history = read_history(repo["dir"])
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            report["history_errors"].append(
                {"repo": repo["name"], "error": str(exc)[:200]})
            continue
        histories[repo["name"]] = history
        repo_dirs[repo["name"]] = repo["dir"]
        report["commits_raw"] += len(history)
    selected = select_commits(histories, budget=max_commits)
    documents: list[dict] = []
    for repo_name in sorted(selected):
        for commit in selected[repo_name]:
            report["commits_selected"] += 1
            added_lines = ""
            if is_small_diff(commit):
                report["small_diffs"] += 1
                try:
                    added_lines = fetch_added_lines(
                        repo_dirs[repo_name], commit)
                except (RuntimeError, subprocess.TimeoutExpired):
                    added_lines = ""  # message+files still indexable
            else:
                report["large_diffs"] += 1
            doc = build_commit_document(repo_name, commit, added_lines)
            if doc is None:
                report["secret_drops"].append({
                    "repo": repo_name, "kind": "commit",
                    "file": _first_secret_file(commit, added_lines),
                })
            else:
                documents.append(doc)
    if fetch_github:
        for repo in repos:
            for kind, builder, raw_key in (
                    ("pulls", build_pr_document, "prs_raw"),
                    ("issues", build_issue_document, "issues_raw")):
                try:
                    items = fetcher(repo["name"], kind)
                except Exception as exc:  # API down / repo gone: continue
                    report["api_errors"].append(
                        {"repo": repo["name"], "kind": kind,
                         "error": str(exc)[:200]})
                    continue
                report[raw_key] += len(items)
                for item in items:
                    doc = builder(repo["name"], item)
                    if doc is None:
                        report["secret_drops"].append({
                            "repo": repo["name"],
                            "kind": "pr" if kind == "pulls" else "issue",
                            "file": None,
                        })
                    else:
                        documents.append(doc)
    # De-duplicate by id (same repo cloned twice, API overlap, ...).
    seen: set[str] = set()
    unique = []
    for doc in documents:
        if doc["id"] not in seen:
            seen.add(doc["id"])
            unique.append(doc)
    return assemble_index(unique), report


def _first_secret_file(commit: dict, added_lines: str) -> str | None:
    """Which file's added lines tripped the scan, if attributable.

    Existence only -- the matching text is never returned or printed.
    Falls back to None when the message itself was credential-shaped.
    """
    if has_secret(commit.get("subject") or "") or has_secret(
            commit.get("body") or ""):
        return None
    if added_lines and has_secret(added_lines):
        paths = [s["path"] for s in commit.get("file_stats") or []
                 if _added_lines_worth_fetching(s["path"])]
        return paths[0] if len(paths) == 1 else (
            f"one of {len(paths)} files" if paths else None)
    return None


def write_index(index: dict, out: Path) -> int:
    """Write compact JSON after a clean secret scan; return byte size."""
    findings = scan_index(index)
    if findings:
        raise ValueError(
            f"refusing to write index: secret scan findings {findings}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(index, ensure_ascii=False, separators=(",", ":"))
    out.write_text(payload, encoding="utf-8")
    return len(payload.encode("utf-8"))
