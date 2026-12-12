# Index schema v1

`data/index.json`:

```json
{
  "version": 1,
  "generated": "ISO-8601 UTC",
  "owner": "Geltrax69",
  "stats": {"repos": 0, "commits": 0, "prs": 0, "issues": 0, "documents": 0},
  "avg_len": 0.0,
  "df": {"term": 0},
  "documents": [
    {
      "id": "repo:type:key",
      "repo": "RepoName",
      "type": "commit | pr | issue",
      "date": "ISO-8601",
      "title": "commit subject / PR or issue title",
      "text": "stored excerpt (capped)",
      "url": "https://github.com/Geltrax69/RepoName/commit/<sha>",
      "sha": "full sha (commits) or null",
      "number": "PR/issue number or null",
      "author": "author login/name or null",
      "files": ["paths changed (commits)"],
      "len": 0,
      "tf": {"term": 0}
    }
  ]
}
```

Field weighting (BM25F-style, baked into `tf`/`len` at ingest):
title/message tokens x3; repo and file-path tokens weighted for commits;
body/added-lines tokens x1. Tokenisation must match `retrieval.tokenize`
exactly in Python and JS.

Retrieval: hybrid BM25 (k1=1.5, b=0.75) + TF-IDF cosine (sublinear tf,
smoothed idf), combined 0.6/0.4. Confidence gate: absolute cosine floor
plus query-term coverage; constants identical in Python and JS, tuned
empirically on the real index.

Security: credential-named files excluded entirely; all indexed text
secret-scanned (private-key headers, token shapes, JWT shapes, quoted
credential assignments); credential-shaped documents dropped. The
`scoreboard-pro` clone is excluded from ingest (owner hold) — documented
in the README.
