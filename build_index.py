#!/usr/bin/env python3
"""Build ``data/index.json`` from local clones + GitHub issues/PRs.

Usage::

    python3 build_index.py                       # ~/workspace/checked -> data/index.json
    python3 build_index.py --corpus DIR --out data/index.json
    python3 build_index.py --no-github           # commits only (offline)
    python3 build_index.py --refresh-cache       # refetch issues/PRs
    python3 build_index.py --max-commits 3500    # size/quality trade-off knob

The corpus is read-only input; see ingest.py for what is indexed, what is
excluded (the scoreboard-pro clone, credential-named files, secret-shaped
documents, large-diff patch text), and the pruning that keeps the index
small enough for the browser demo. Issue/PR API responses are cached
under ``.cache/`` (gitignored).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ingest import MAX_COMMITS, build_index, scan_index, write_index

DEFAULT_CORPUS = Path.home() / "workspace" / "checked"
DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "index.json"
DEFAULT_CACHE = Path(__file__).resolve().parent / ".cache" / "gh"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_index",
        description="Ingest git history + issues/PRs into data/index.json "
                    "(schema v1).")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS,
                        help=f"directory of repo clones (default: {DEFAULT_CORPUS})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"index output path (default: {DEFAULT_OUT})")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE,
                        help=f"GitHub API cache dir (default: {DEFAULT_CACHE})")
    parser.add_argument("--max-commits", type=int, default=MAX_COMMITS,
                        help=f"commit document budget (default: {MAX_COMMITS})")
    parser.add_argument("--no-github", action="store_true",
                        help="skip issues/PRs (commits only, no network)")
    parser.add_argument("--refresh-cache", action="store_true",
                        help="refetch issues/PRs instead of using .cache/")
    args = parser.parse_args(argv)

    if not args.corpus.is_dir():
        print(f"Corpus not found: {args.corpus}", file=sys.stderr)
        return 2
    index, report = build_index(
        args.corpus, cache_dir=args.cache_dir,
        fetch_github=not args.no_github,
        refresh_cache=args.refresh_cache,
        max_commits=args.max_commits)
    findings = scan_index(index)
    if findings:
        print(f"Secret scan FAILED, not writing: {findings}",
              file=sys.stderr)
        return 1
    size = write_index(index, args.out)
    stats = index["stats"]
    print(
        f"Wrote {args.out}: {stats['repos']} repos, "
        f"{stats['commits']} commits, {stats['prs']} PRs, "
        f"{stats['issues']} issues, {stats['documents']} documents, "
        f"{size / 1e6:.2f} MB, avg_len={index['avg_len']:.1f}, "
        f"vocab={len(index['df'])} terms")
    print(
        f"Raw: {report['repos_discovered']} repos discovered, "
        f"{report['commits_raw']} commits "
        f"({report['commits_selected']} selected; "
        f"{report['small_diffs']} small diffs with added lines, "
        f"{report['large_diffs']} large message-only), "
        f"{report['prs_raw']} PRs, {report['issues_raw']} issues fetched")
    if report["skipped"]:
        print(f"Skipped: {report['skipped']}")
    if report["secret_drops"]:
        # Existence only (repo + kind/file), never values.
        print(f"Dropped credential-shaped documents: "
              f"{report['secret_drops']}")
    if report["api_errors"]:
        print(f"GitHub API errors (continued): {report['api_errors']}")
    if report["history_errors"]:
        print(f"History errors (continued): {report['history_errors']}")
    print("Secret scan of final index: clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
