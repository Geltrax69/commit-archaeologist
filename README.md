# Commit Archaeologist

**Crazy Concepts #2** — RAG over git history. Ask *why does this code
exist?* and dig up the evidence: the commits, pull requests and issues
from [Geltrax69](https://github.com/Geltrax69)'s public repos that explain
it, each cited to GitHub.

Sibling of [Ask My Repos](https://github.com/Geltrax69/ask-my-repos)
(Crazy Concepts #1), which retrieves over code and docs. This one
retrieves over *history*: the issue that asked, the PR that built it, the
commits that changed it — readable oldest → newest as "excavation layers".

This is extractive retrieval (BM25 + TF-IDF), not a chatbot: nothing is
generated, so nothing is made up. When the history doesn't cover a
question, it says so plainly instead of guessing.

![Commit Archaeologist desktop](docs/screenshots/desktop.png)

| Mobile | |
|---|---|
| ![Commit Archaeologist mobile](docs/screenshots/mobile.png) | Stats header, example questions, cited result cards, excavation-layers timeline, score-breakdown toggle, repo/type filters. |

## Live demo

<https://geltrax69.github.io/commit-archaeologist/> — deployed via GitHub
Pages. (At time of writing the account's custom-domain routing redirects
the github.io URL to a domain that doesn't serve it yet; the deployment
itself is built and correct, and the local run below works regardless.)

## Quickstart

No dependencies — pure Python 3.10+ standard library, vanilla JS.

```bash
# Web UI (one command, from the repo root)
python3 -m http.server 8000
# then open http://localhost:8000/web/

# CLI
python3 dig.py "Why was MacCleaner renamed?"
python3 dig.py "How does the campfire cooking simulation work?" --timeline
python3 dig.py "turntable viewer" --repo 1900s_NewsPaper_Style --breakdown
python3 dig.py "quantum blockchain hedging derivatives"   # honest no-coverage
```

## Example excavations

- **"Why was MacCleaner renamed?"** → `mac_TaskManager` PR #4
  ("docs: update links for MacCleaner rename", cosine 0.563), then issue
  #2, the naming-decision thread that motivated it.
- **"How does the campfire cooking simulation work?"** →
  `Campfire_Cooking` PR "P1-20a: Add deterministic Apple Test harness"
  (cosine 0.221), then "test: readable simulation truth report (P1-19)".
- **"Why does the Motoring Gazette have a turntable viewer?"** →
  `1900s_NewsPaper_Style` commits around the model-smooth 360 viewer.
- **"quantum blockchain hedging derivatives"** → "The history doesn't
  cover it." No fabricated answer.

## How it works

```
checked/ clones (read-only) ─┐
                             ├─ ingest.py ──► data/index.json ─┬─► dig.py (CLI)
gh API issues/PRs (cached) ──┘   secret-scan    206 documents  └─► web/ (browser)
                                 quotas, weighting               same retrieval
```

- **Corpus:** 67 public repos, 160 commits, 40 PRs, 6 issues =
  **206 documents**, 0.52 MB index. Commit documents carry SHA, date,
  author, message, files changed, and capped added-lines text for small
  diffs. Per-repo quotas are sqrt-proportional with time-spread selection
  (they don't bind yet — see limits).
- **Retrieval:** hybrid BM25 (k1=1.5, b=0.75) + TF-IDF cosine
  (sublinear tf, smoothed idf), combined 0.6/0.4. Title/message tokens
  are field-weighted ×3, repo/file-path tokens ×2 (BM25F-style, baked
  into the index). Identical implementation in Python and JS, constants
  included.
- **Confidence gate:** best cosine ≥ 0.10 **and** top document covering
  ≥ 0.3 of distinct query terms, tuned empirically on the real index.
  Below that, the answer is an honest "history doesn't cover it" with
  weak hits flagged, never dressed up as an answer.
- **Answers:** extractive and cited — repo, type, date, excerpt, GitHub
  link. Optional bring-your-own-key LLM synthesis
  (`COMMIT_ARCHAEOLOGIST_LLM_KEY`), off by default, never required, and
  low-confidence queries never reach it.
- **Security:** everything is secret-scanned before indexing.
  Credential-named files are excluded entirely; added-lines and bodies
  are scanned for private-key headers, token shapes, JWT shapes and
  quoted credential assignments; credential-shaped documents are dropped
  whole. The shipped index passes the same scan clean. One repo
  (`scoreboard-pro`) is excluded from ingest entirely at the owner's
  direction.

Rebuild the index with `python3 build_index.py` (reads local clones
read-only; issues/PRs via `gh` API with a local cache in `.cache/`).

## Honest limits

- **Shallow corpus:** the source clones hold only 1–4 commits each, so
  commit coverage is the 160 commits they contain — recent history, not
  full history. Deepening it (full clones or API commit fetch) is a
  corpus decision, not yet taken. PR/issue coverage is capped at the
  most recent 100 each per repo.
- **Extractive, not conversational:** answers are cited evidence, not
  prose synthesis (unless you supply your own LLM key).
- **Lexical matching:** BM25 + TF-IDF, no embeddings — deliberately, for
  zero dependencies. Synonyms the history never used won't match.
- **Snapshot index** as of 2026-12-12; it does not refresh itself yet.
- Ranking is good, not magic — the score-breakdown toggle shows why
  each result ranked where it did. Templated audit commits across many
  repos can surface on generic queries.

## What it could become

- **Full-depth history:** unshallow/API commit fetch per repo, blame-level
  "why does *this line* exist?" with `git log -L` archaeology.
- **Self-refreshing index:** a scheduled Action rebuilds and commits the
  index, so the excavation always reaches the present day.
- **Embeddings + reranking:** hybrid lexical/semantic retrieval while
  keeping citations and the honesty gate.
- **Ask anyone:** point it at any public GitHub user or org — instant
  project-history archaeology for onboarding and due diligence.
- **Agent/MCP tool:** expose `dig` to coding agents so "why is this
  here?" is answered from evidence before code is changed or deleted.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

62 tests: ingest/document building, secret exclusion, quota selection,
retrieval scoring fixtures, confidence gate, citations, timeline
ordering, CLI behaviour, and known-question checks against the real
index. CI runs Python 3.10 + 3.12.

## Licence

MIT — see [LICENSE](LICENSE). Retrieval design adapted from
[Ask My Repos](https://github.com/Geltrax69/ask-my-repos) (same author).
