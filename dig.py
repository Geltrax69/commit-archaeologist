#!/usr/bin/env python3
"""Commit Archaeologist CLI — "why does this code exist?", dug from history.

Usage::

    python3 dig.py "why does the campfire simulation exist?"
    python3 dig.py --timeline "wallpaper gallery"
    python3 dig.py --repo Campfire_Cooking --type pr --top 3 "simulation"
    python3 dig.py --json "colour palette"

By default this is fully offline and extractive: it prints the
best-matching commits/PRs/issues with citations and GitHub URLs, and says
plainly when the history doesn't cover the question. No API key is ever
required. Adapted from Ask My Repos' ``ask.py`` (Crazy Concepts #1).

Exit codes: 0 = answered (including an honest "history doesn't cover it"),
2 = usage error or the index could not be loaded.

Optional LLM generation (off by default)
----------------------------------------
If -- and only if -- the environment variable
``COMMIT_ARCHAEOLOGIST_LLM_KEY`` is set, the retrieved documents are also
sent to an OpenAI-compatible chat-completions endpoint to draft a prose
answer grounded in those documents (with citations). Configure with:

* ``COMMIT_ARCHAEOLOGIST_LLM_KEY``   -- API key (enables the feature)
* ``COMMIT_ARCHAEOLOGIST_LLM_URL``   -- endpoint (default: OpenAI chat
  completions)
* ``COMMIT_ARCHAEOLOGIST_LLM_MODEL`` -- model name (default: ``gpt-4o-mini``)

Bring your own key: it is read from the environment only, never printed or
stored, and no network call is made without it. Any LLM error falls back
to the extractive answer. Low-confidence questions never reach the LLM:
there is nothing grounded to generate from.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from retrieval import (
    DOC_TYPES,
    LOW_CONFIDENCE_MESSAGE,
    Answer,
    Retriever,
    citation,
    format_answer,
    is_low_confidence,
    load_index,
)

DEFAULT_INDEX = "data/index.json"
LLM_KEY_ENV = "COMMIT_ARCHAEOLOGIST_LLM_KEY"
LLM_URL_ENV = "COMMIT_ARCHAEOLOGIST_LLM_URL"
LLM_MODEL_ENV = "COMMIT_ARCHAEOLOGIST_LLM_MODEL"
DEFAULT_LLM_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_LLM_MODEL = "gpt-4o-mini"


def llm_answer(query: str, results: list) -> str | None:
    """Optional grounded generation. Returns None unless a key is set.

    Clearly separated from retrieval: stdlib ``urllib`` only, called only
    when ``COMMIT_ARCHAEOLOGIST_LLM_KEY`` is present in the environment,
    and only with documents that already passed the confidence check.
    """
    key = os.environ.get(LLM_KEY_ENV)
    if not key or is_low_confidence(results):
        return None
    sources = "\n\n".join(
        f"[{i}] {citation(r)} · {r.date[:10]}\n{r.title}\n"
        f"{(r.document.get('text') or '')[:2000]}\n{r.url}"
        for i, r in enumerate(results, start=1)
    )
    payload = {
        "model": os.environ.get(LLM_MODEL_ENV, DEFAULT_LLM_MODEL),
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer only from the numbered history documents "
                    "provided (commits, PRs, issues). Cite every claim "
                    "with its [n] source number. If the sources do not "
                    "answer the question, say so plainly. Never invent "
                    "details that are not in the sources."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {query}\n\nSources:\n{sources}",
            },
        ],
        "temperature": 0,
    }
    request = urllib.request.Request(
        os.environ.get(LLM_URL_ENV, DEFAULT_LLM_URL),
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
        return data["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
        print(f"(LLM generation failed: {exc}; showing extractive answer)",
              file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dig",
        description="Dig through Geltrax's git history: why does this "
                    "code exist? Extractive answers with citations; "
                    "no API key needed.",
    )
    parser.add_argument("question", nargs="+", help="the question to dig into")
    parser.add_argument("--timeline", action="store_true",
                        help="order hits oldest -> newest "
                             "(excavation layers) instead of best first")
    parser.add_argument("--repo", metavar="NAME", default=None,
                        help="only search this repository")
    parser.add_argument("--type", dest="doc_type", choices=DOC_TYPES,
                        default=None,
                        help="only search this document type")
    parser.add_argument("--top", type=int, default=5,
                        help="number of documents to show (default: 5)")
    parser.add_argument("--index", default=DEFAULT_INDEX,
                        help=f"index path (default: {DEFAULT_INDEX})")
    parser.add_argument("--json", action="store_true",
                        help="print the answer as JSON (hits with scores)")
    parser.add_argument("--breakdown", action="store_true",
                        help="show combined/bm25/cosine/coverage scores "
                             "per hit (text mode)")
    args = parser.parse_args(argv)
    query = " ".join(args.question)
    if args.top <= 0:
        parser.error("--top must be a positive integer")

    try:
        index = load_index(args.index)
    except FileNotFoundError:
        print(
            f"Index not found: {args.index}\n"
            "Build it first (ingest writes data/index.json), or pass "
            "--index PATH.",
            file=sys.stderr,
        )
        return 2
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"Could not load index {args.index}: {exc}", file=sys.stderr)
        return 2

    retriever = Retriever(index)
    results = retriever.search(
        query, top=args.top, repo=args.repo, doc_type=args.doc_type,
        timeline=args.timeline,
    )
    generated = llm_answer(query, results)

    if args.json:
        low = is_low_confidence(results)
        answer = Answer(
            query=query,
            hits=[result.to_hit() for result in results],
            low_confidence=low,
            timeline=args.timeline,
            message=LOW_CONFIDENCE_MESSAGE if low else "",
        )
        payload = answer.to_dict()
        payload["generated"] = generated
        print(json.dumps(payload, indent=2))
        return 0

    if generated:
        print(generated)
        print("\nSources:")
        for rank, result in enumerate(results, start=1):
            print(f"[{rank}] {citation(result)} · {result.date[:10]}")
            if result.title:
                print(f"    {result.title}")
            if result.url:
                print(f"    {result.url}")
        if args.breakdown:
            print()
            print(format_answer(query, results, timeline=args.timeline,
                                breakdown=True))
    else:
        print(format_answer(query, results, timeline=args.timeline,
                            breakdown=args.breakdown))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
