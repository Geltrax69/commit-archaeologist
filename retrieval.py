"""Hybrid BM25 + TF-IDF retrieval over the Commit Archaeologist index.

Pure Python standard library. No network, no API key, no third-party code.

Adapted from Ask My Repos (Crazy Concepts #1,
https://github.com/Geltrax69/ask-my-repos), whose retrieval design this
module reuses: ``tokenize()`` is copied verbatim from that project (ingest
copies the same function, so index-time and query-time tokenisation cannot
drift), and the hybrid scoring and confidence gate follow its proven shape.
The differences are the corpus -- git history documents (commits, PRs,
issues) instead of file chunks -- plus repo/type filters and a timeline
("excavation layers") ordering.

Index schema v1 (built by ingest into ``data/index.json``; see SCHEMA.md)::

    {
      "version": 1, "generated": "<ISO-8601 UTC>", "owner": "Geltrax69",
      "stats": {"repos": N, "commits": N, "prs": N, "issues": N,
                "documents": N},
      "avg_len": <float>, "df": {"term": docfreq},
      "documents": [{"id": "repo:type:key", "repo": "...",
                     "type": "commit|pr|issue", "date": "<ISO-8601>",
                     "title": "...", "text": "<stored excerpt>",
                     "url": "https://github.com/...", "sha": ...,
                     "number": ..., "author": ..., "files": [...],
                     "len": <weighted token count>, "tf": {"term": count}}]
    }

Field weighting is baked into ``tf``/``len`` at ingest (title tokens x3,
body tokens x1, ...), so retrieval just consumes the weighted counts.

Ingest may prune ``tf`` terms, so this module copes gracefully with terms
missing from ``tf`` and/or ``df``: a query term absent from ``df`` gets its
document frequency counted from the documents that still carry it, and a
term absent everywhere simply matches nothing.

Scoring
-------
For each document matching at least one query term:

* **BM25** with k1=1.5, b=0.75 and the Robertson idf
  ``log(1 + (N - df + 0.5) / (df + 0.5))`` (always positive).
* **TF-IDF cosine** with sublinear term frequency ``1 + ln(tf)`` on both the
  query and document side, and smoothed idf ``log((1 + N) / (1 + df)) + 1``.
* **Combined** = ``w_bm25 * (bm25 / max_bm25_in_result_set) + w_tfidf * cosine``
  with default weights 0.6 / 0.4 (tunable; normalised to sum to 1).

Ordering
--------
Relevance order (best combined score first) is the default. With
``timeline=True`` the same top-``top`` documents selected by relevance are
re-ordered oldest -> newest -- the excavation layers -- so a reader can see
how a thing came to exist over time. Selection never changes, only order.

Low confidence
--------------
Because BM25 is normalised by the best score in the result set, the top
result's combined score is always at least ``w_bm25`` whenever *anything*
matches -- a threshold on the combined score alone can therefore never
detect a weak match. So an answer is only treated as confident when the best
combined score is at least ``LOW_CONFIDENCE_THRESHOLD`` (0.15) **and** the
best TF-IDF cosine clears an absolute floor, ``MIN_COSINE`` (0.10), and
the best document covers at least ``MIN_COVERAGE`` (half) of the distinct
query terms. The cosine floor and coverage gate are what actually separate
"one incidental word in a long commit message" from a document that is
genuinely about the question. These constants are starting values carried
over from Ask My Repos; the web UI mirrors them exactly, and they are tuned
empirically on the real index. Below the gate, the answer says plainly that
the history doesn't cover it. Nothing is ever fabricated: answers are
extractive excerpts of real commits/PRs/issues, with citations.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "STOPWORDS",
    "tokenize",
    "load_index",
    "Result",
    "Hit",
    "Answer",
    "Retriever",
    "citation",
    "excerpt",
    "is_low_confidence",
    "sort_timeline",
    "answer_question",
    "format_answer",
    "LOW_CONFIDENCE_MESSAGE",
    "LOW_CONFIDENCE_THRESHOLD",
    "MIN_COSINE",
    "MIN_COVERAGE",
    "DEFAULT_W_BM25",
    "DEFAULT_W_TFIDF",
    "BM25_K1",
    "BM25_B",
    "DOC_TYPES",
]

# Must match ingest exactly.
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

DEFAULT_W_BM25 = 0.6
DEFAULT_W_TFIDF = 0.4
BM25_K1 = 1.5
BM25_B = 0.75
LOW_CONFIDENCE_THRESHOLD = 0.15
MIN_COSINE = 0.10
MIN_COVERAGE = 0.5

DOC_TYPES = ("commit", "pr", "issue")

LOW_CONFIDENCE_MESSAGE = (
    "The history doesn't cover it — no commit, PR or issue matched "
    "strongly enough to answer from."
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


def load_index(path: str | Path) -> dict:
    """Load and sanity-check an index JSON file (schema v1)."""
    with open(path, encoding="utf-8") as fh:
        index = json.load(fh)
    if not isinstance(index, dict) or "documents" not in index:
        raise ValueError(
            f"{path}: not a Commit Archaeologist index (no 'documents')")
    version = index.get("version", 1)
    if version != 1:
        raise ValueError(f"{path}: unsupported index version {version!r}")
    return index


@dataclass
class Result:
    """One retrieved history document with its full score breakdown."""

    document: dict
    bm25: float
    cosine: float  # TF-IDF cosine similarity
    combined: float
    norm_bm25: float = 0.0  # bm25 / max bm25 in the result set
    matched_terms: tuple[str, ...] = field(default_factory=tuple)
    query_term_count: int = 0  # distinct query terms (for coverage gate)

    # -- document fields ---------------------------------------------------
    @property
    def repo(self) -> str:
        return self.document.get("repo", "")

    @property
    def type(self) -> str:
        return self.document.get("type", "")

    @property
    def date(self) -> str:
        return self.document.get("date", "") or ""

    @property
    def title(self) -> str:
        return self.document.get("title", "") or ""

    @property
    def url(self) -> str:
        return self.document.get("url", "") or ""

    @property
    def sha(self) -> str | None:
        return self.document.get("sha")

    @property
    def number(self) -> int | None:
        return self.document.get("number")

    # -- scores ------------------------------------------------------------
    @property
    def tfidf(self) -> float:
        """Alias for ``cosine`` (the name Ask My Repos / the JS use)."""
        return self.cosine

    @property
    def coverage(self) -> float:
        """Fraction of distinct query terms this document matches."""
        if not self.query_term_count:
            return 1.0
        return len(self.matched_terms) / self.query_term_count

    @property
    def breakdown(self) -> dict[str, float]:
        return {
            "combined": self.combined,
            "bm25": self.bm25,
            "norm_bm25": self.norm_bm25,
            "cosine": self.cosine,
            "coverage": self.coverage,
        }

    def to_hit(self) -> "Hit":
        """The cited, extractive hit shown to a reader (see ``Hit``)."""
        return Hit(
            repo=self.repo,
            type=self.type,
            date=self.date,
            title=self.title,
            excerpt=excerpt(self),
            url=self.url,
            citation=citation(self),
            scores=self.breakdown,
            matched_terms=self.matched_terms,
        )


@dataclass
class Hit:
    """One cited piece of evidence in an answer."""

    repo: str
    type: str
    date: str
    title: str
    excerpt: str
    url: str
    citation: str
    scores: dict[str, float]  # combined / bm25 / norm_bm25 / cosine / coverage
    matched_terms: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "repo": self.repo,
            "type": self.type,
            "date": self.date,
            "title": self.title,
            "excerpt": self.excerpt,
            "url": self.url,
            "citation": self.citation,
            "scores": dict(self.scores),
            "matched_terms": list(self.matched_terms),
        }


@dataclass
class Answer:
    """An extractive, cited answer -- or an honest low-confidence result.

    ``low_confidence`` is decided from the best-scoring document *before*
    any timeline re-ordering, so ``hits`` may be oldest-first while the
    gate still judged the strongest match. When ``low_confidence`` is true
    the hits are still attached (callers may inspect what weakly matched)
    but ``message`` states plainly that the history doesn't cover it, and
    renderers should not present the hits as an answer.
    """

    query: str
    hits: list[Hit]
    low_confidence: bool
    timeline: bool = False
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "low_confidence": self.low_confidence,
            "message": self.message,
            "timeline": self.timeline,
            "hits": [hit.to_dict() for hit in self.hits],
        }


def citation(result: Result) -> str:
    """Short human citation, e.g. ``Campfire_Cooking commit a1b2c3d``,
    ``Crazy_Wallpaper PR #12`` or ``ColourCombos issue #3``."""
    if result.type == "commit" and result.sha:
        label = f"commit {str(result.sha)[:7]}"
    elif result.type == "pr" and result.number is not None:
        label = f"PR #{result.number}"
    elif result.type == "issue" and result.number is not None:
        label = f"issue #{result.number}"
    else:
        label = result.type or "document"
    return f"{result.repo} {label}".strip()


def excerpt(result: Result, max_lines: int = 6, max_chars: int = 600) -> str:
    """Extractive excerpt: lines mentioning matched terms first, else head.

    The title is not repeated here (renderers show it separately); if the
    stored text is empty or just the title, a placeholder says so honestly.
    """
    text = (result.document.get("text") or "").strip()
    if not text or text == result.title.strip():
        return "(no body text stored for this document)"
    lines = [line for line in text.splitlines() if line.strip()]
    matched = set(result.matched_terms)
    hits = [
        line for line in lines
        if matched and matched.intersection(tokenize(line))
    ]
    chosen = hits[:max_lines] if hits else lines[:max_lines]
    out = "\n".join(chosen).strip()
    if len(out) > max_chars:
        out = out[:max_chars].rstrip() + " …"
    elif len(lines) > len(chosen):
        out += "\n…"
    return out


class Retriever:
    """Hybrid BM25 + TF-IDF retriever over one loaded index dict."""

    def __init__(
        self,
        index: dict,
        w_bm25: float = DEFAULT_W_BM25,
        w_tfidf: float = DEFAULT_W_TFIDF,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> None:
        if w_bm25 < 0 or w_tfidf < 0 or (w_bm25 + w_tfidf) <= 0:
            raise ValueError("weights must be non-negative and not both zero")
        total = w_bm25 + w_tfidf
        self.w_bm25 = w_bm25 / total
        self.w_tfidf = w_tfidf / total
        self.k1 = k1
        self.b = b
        self.index = index
        self.documents: list[dict] = list(index.get("documents") or [])
        self.n_docs = len(self.documents)
        self.df: dict[str, int] = dict(index.get("df") or {})
        avg_len = index.get("avg_len")
        if not avg_len:
            lengths = [d.get("len") or 0 for d in self.documents]
            avg_len = (sum(lengths) / len(lengths)) if lengths else 1.0
        self.avg_len = float(avg_len) or 1.0
        # Inverted index term -> document positions, plus TF-IDF doc norms.
        self._postings: dict[str, list[int]] = {}
        self._doc_norms: list[float] = []
        for pos, document in enumerate(self.documents):
            tf = document.get("tf") or {}
            for term in tf:
                self._postings.setdefault(term, []).append(pos)
            self._doc_norms.append(
                math.sqrt(
                    sum((self._tfidf_weight(count, term)) ** 2
                        for term, count in tf.items())
                )
            )

    # -- idf helpers -------------------------------------------------------
    def _doc_freq(self, term: str) -> int:
        """df from the index, falling back to counting documents carrying it.

        Ingest may prune ``df``/``tf``; never crash on a missing term.
        """
        df = self.df.get(term)
        if df:
            return int(df)
        return len(self._postings.get(term, ()))

    def _bm25_idf(self, term: str) -> float:
        df = self._doc_freq(term)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def _tfidf_idf(self, term: str) -> float:
        df = self._doc_freq(term)
        return math.log((1.0 + self.n_docs) / (1.0 + df)) + 1.0

    def _tfidf_weight(self, count: float, term: str) -> float:
        if count <= 0:
            return 0.0
        return (1.0 + math.log(count)) * self._tfidf_idf(term)

    # -- scoring -----------------------------------------------------------
    def bm25_score(self, query_terms: Counter, document: dict) -> float:
        tf = document.get("tf") or {}
        length = document.get("len") or sum(tf.values()) or 1
        norm = 1.0 - self.b + self.b * (length / self.avg_len)
        score = 0.0
        for term in query_terms:
            count = tf.get(term, 0)
            if not count:
                continue
            score += self._bm25_idf(term) * (
                count * (self.k1 + 1.0) / (count + self.k1 * norm)
            )
        return score

    def tfidf_cosine(self, query_terms: Counter, document: dict,
                     pos: int) -> float:
        tf = document.get("tf") or {}
        doc_norm = self._doc_norms[pos] if 0 <= pos < len(self._doc_norms) else 0.0
        if not doc_norm:
            return 0.0
        dot = 0.0
        query_norm_sq = 0.0
        for term, q_count in query_terms.items():
            q_weight = self._tfidf_weight(q_count, term)
            query_norm_sq += q_weight ** 2
            d_count = tf.get(term, 0)
            if d_count:
                dot += q_weight * self._tfidf_weight(d_count, term)
        if not query_norm_sq or not dot:
            return 0.0
        return dot / (math.sqrt(query_norm_sq) * doc_norm)

    def search(
        self,
        query: str,
        top: int = 5,
        repo: str | None = None,
        doc_type: str | None = None,
        timeline: bool = False,
    ) -> list[Result]:
        """Return the top-``top`` documents for ``query``.

        Only documents matching at least one query term are candidates; a
        query whose terms match nothing returns an empty list. ``repo``
        filters to one repository (case-insensitive exact name) and
        ``doc_type`` to one of ``commit``/``pr``/``issue``; filters narrow
        the candidate set before scoring, while idf stays global. With
        ``timeline=True`` the selected documents are returned oldest ->
        newest instead of best-first (selection is unchanged).
        """
        if doc_type is not None and doc_type not in DOC_TYPES:
            raise ValueError(
                f"doc_type must be one of {DOC_TYPES}, got {doc_type!r}")
        query_terms = Counter(tokenize(query))
        if not query_terms or top <= 0 or not self.documents:
            return []
        candidate_positions: set[int] = set()
        for term in query_terms:
            candidate_positions.update(self._postings.get(term, ()))
        if repo is not None or doc_type is not None:
            wanted_repo = repo.lower() if repo is not None else None
            candidate_positions = {
                pos for pos in candidate_positions
                if (wanted_repo is None
                    or (self.documents[pos].get("repo") or "").lower()
                    == wanted_repo)
                and (doc_type is None
                     or self.documents[pos].get("type") == doc_type)
            }
        if not candidate_positions:
            return []

        scored: list[Result] = []
        for pos in candidate_positions:
            document = self.documents[pos]
            tf = document.get("tf") or {}
            matched = tuple(sorted(t for t in query_terms if tf.get(t)))
            scored.append(
                Result(
                    document=document,
                    bm25=self.bm25_score(query_terms, document),
                    cosine=self.tfidf_cosine(query_terms, document, pos),
                    combined=0.0,
                    matched_terms=matched,
                    query_term_count=len(query_terms),
                )
            )
        max_bm25 = max((r.bm25 for r in scored), default=0.0)
        for result in scored:
            result.norm_bm25 = (result.bm25 / max_bm25) if max_bm25 else 0.0
            result.combined = (
                self.w_bm25 * result.norm_bm25 + self.w_tfidf * result.cosine
            )
        scored.sort(
            key=lambda r: (
                -r.combined,
                -r.bm25,
                r.date,
                r.repo,
                r.type,
                r.title,
            )
        )
        selected = scored[:top]
        return sort_timeline(selected) if timeline else selected


def sort_timeline(results: list[Result]) -> list[Result]:
    """Oldest -> newest (excavation layers); undated documents go last.

    ISO-8601 dates sort lexicographically, which is chronological for the
    uniform format ingest writes. Ties keep relevance order (stable sort
    over a relevance-sorted input).
    """
    return sorted(results, key=lambda r: (not r.date, r.date))


def is_low_confidence(results: list[Result]) -> bool:
    """True when the results are too weak to answer from.

    Judged on the best-scoring result (max combined), so timeline-ordered
    lists are gated exactly like relevance-ordered ones. See the module
    docstring: combined-score threshold plus an absolute cosine floor and
    a query-term coverage gate (max-normalised BM25 alone cannot detect a
    weak match).
    """
    if not results:
        return True
    best = max(results, key=lambda r: r.combined)
    return (
        best.combined < LOW_CONFIDENCE_THRESHOLD
        or best.cosine < MIN_COSINE
        or best.coverage < MIN_COVERAGE
    )


def answer_question(
    retriever: Retriever,
    query: str,
    top: int = 5,
    repo: str | None = None,
    doc_type: str | None = None,
    timeline: bool = False,
) -> Answer:
    """Synthesise an extractive, cited ``Answer`` for ``query``.

    On low confidence the answer's ``message`` says plainly that the
    history doesn't cover it; the weak hits stay attached for inspection
    but must not be presented as the answer.
    """
    results = retriever.search(
        query, top=top, repo=repo, doc_type=doc_type, timeline=timeline)
    low = is_low_confidence(results)
    return Answer(
        query=query,
        hits=[result.to_hit() for result in results],
        low_confidence=low,
        timeline=timeline,
        message=LOW_CONFIDENCE_MESSAGE if low else "",
    )


def _date_label(date: str) -> str:
    """``2026-12-12`` from an ISO-8601 timestamp (date part only)."""
    return date[:10] if date else "undated"


def format_answer(
    query: str,
    results: list[Result],
    timeline: bool = False,
    breakdown: bool = False,
) -> str:
    """Render an extractive, cited answer (or an honest no-coverage note).

    ``results`` are rendered in the order given -- pass timeline-ordered
    results with ``timeline=True`` for the excavation-layers heading.
    """
    if is_low_confidence(results):
        return (
            f"I dug through the indexed history for {query!r}. "
            f"{LOW_CONFIDENCE_MESSAGE} "
            "Try different keywords, or a repo/project name."
        )
    order = "oldest first (excavation layers)" if timeline else "best first"
    out = [f"Evidence for {query!r} ({order}, extractive, cited):", ""]
    for rank, result in enumerate(results, start=1):
        out.append(
            f"[{rank}] {citation(result)} · {_date_label(result.date)}")
        if result.title:
            out.append(f"    {result.title}")
        if result.url:
            out.append(f"    {result.url}")
        if breakdown:
            b = result.breakdown
            out.append(
                "    scores: combined={combined:.3f} "
                "bm25={bm25:.3f} (norm {norm_bm25:.3f}) "
                "cosine={cosine:.3f} coverage={coverage:.2f}  "
                "matched: {terms}".format(
                    terms=", ".join(result.matched_terms) or "-",
                    **b,
                )
            )
        for line in excerpt(result).splitlines():
            out.append(f"    {line}")
        out.append("")
    return "\n".join(out).rstrip()
