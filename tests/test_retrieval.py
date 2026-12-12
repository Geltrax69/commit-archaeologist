"""Tests for retrieval.py.

Fixture tests use a tiny hand-made index (explicit tf/df, independent of
ingest weighting). Known-question tests run against the real
``data/index.json`` and are skipped until ingest has built it -- the
coordinator activates them once the ingest slice merges.
"""

import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retrieval import (  # noqa: E402
    BM25_B,
    BM25_K1,
    DEFAULT_W_BM25,
    DEFAULT_W_TFIDF,
    LOW_CONFIDENCE_THRESHOLD,
    MIN_COSINE,
    MIN_COVERAGE,
    Retriever,
    answer_question,
    citation,
    format_answer,
    is_low_confidence,
    load_index,
    sort_timeline,
    tokenize,
)


def doc(doc_id, repo, doc_type, date, title, tf, text="", sha=None,
        number=None, length=None):
    if doc_type == "commit":
        url = f"https://github.com/Geltrax69/{repo}/commit/{sha}"
    elif doc_type == "pr":
        url = f"https://github.com/Geltrax69/{repo}/pull/{number}"
    else:
        url = f"https://github.com/Geltrax69/{repo}/issues/{number}"
    return {
        "id": doc_id,
        "repo": repo,
        "type": doc_type,
        "date": date,
        "title": title,
        "text": text,
        "url": url,
        "sha": sha,
        "number": number,
        "author": "Geltrax69",
        "files": [],
        "len": length if length is not None else sum(tf.values()),
        "tf": tf,
    }


def fixture_index():
    documents = [
        doc(
            "Campfire_Cooking:commit:aaaa1111", "Campfire_Cooking", "commit",
            "2025-03-01T10:00:00Z", "feat: campfire cooking simulation core",
            {"campfire": 6, "cooking": 5, "simulation": 5, "fire": 2,
             "recipe": 2},
            text="The simulation models fire and cooking over a campfire.\n"
                 "Recipes advance as the fire burns down.",
            sha="aaaa1111bbbb2222cccc3333dddd4444eeee5555",
        ),
        doc(
            "Campfire_Cooking:pr:7", "Campfire_Cooking", "pr",
            "2025-06-15T10:00:00Z", "Add recipe timing to the simulation",
            {"recipe": 5, "simulation": 4, "timing": 3, "campfire": 2},
            text="Recipe timing now feeds the simulation clock.",
            number=7,
        ),
        doc(
            "Crazy_Wallpaper:commit:bbbb2222", "Crazy_Wallpaper", "commit",
            "2025-01-20T10:00:00Z", "feat: wallpaper gallery grid",
            {"wallpaper": 7, "gallery": 4, "image": 3, "colour": 2,
             "palette": 2},
            text="A wallpaper gallery.\nBrowse wallpaper images by palette.",
            sha="bbbb2222cccc3333dddd4444eeee5555ffff6666",
        ),
        doc(
            "ColourCombos:issue:3", "ColourCombos", "issue",
            "2025-02-10T10:00:00Z", "Colour palette combinations feel random",
            {"colour": 6, "palette": 6, "combination": 3, "wallpaper": 1},
            text="Pick a colour palette with deliberate combinations.",
            number=3,
        ),
        doc(
            "SomeBackend:commit:cccc3333", "SomeBackend", "commit",
            "2024-11-05T10:00:00Z", "chore: postgres migration runner",
            {"database": 5, "postgres": 4, "migration": 4, "query": 2},
            text="Database migrations with postgres.",
            sha="cccc3333dddd4444eeee5555ffff6666aaaa7777",
        ),
        doc(
            "Campfire_Cooking:issue:2", "Campfire_Cooking", "issue",
            "2024-12-01T10:00:00Z", "Why a campfire cooking simulation?",
            {"campfire": 5, "simulation": 5, "cooking": 2, "game": 2},
            text="A cooking game built around a campfire simulation.",
            number=2,
        ),
    ]
    df = {}
    for d in documents:
        for term in d["tf"]:
            df[term] = df.get(term, 0) + 1
    return {
        "version": 1,
        "generated": "2026-12-12T00:00:00Z",
        "owner": "Geltrax69",
        "stats": {"repos": 4, "commits": 3, "prs": 1, "issues": 2,
                  "documents": len(documents)},
        "avg_len": sum(d["len"] for d in documents) / len(documents),
        "df": df,
        "documents": documents,
    }


class ConstantsTests(unittest.TestCase):
    """The JS mirrors these constants; pinning them catches silent drift."""

    def test_scoring_constants(self):
        self.assertEqual((BM25_K1, BM25_B), (1.5, 0.75))
        self.assertEqual((DEFAULT_W_BM25, DEFAULT_W_TFIDF), (0.6, 0.4))

    def test_gate_constants(self):
        self.assertEqual(MIN_COSINE, 0.10)
        self.assertEqual(MIN_COVERAGE, 0.3)
        self.assertEqual(LOW_CONFIDENCE_THRESHOLD, 0.15)


class TokenizerTests(unittest.TestCase):
    """tokenize() is copied verbatim from Ask My Repos; same behaviour."""

    def test_snake_case_whole_plus_subtokens(self):
        self.assertEqual(
            tokenize("Campfire_Cooking"),
            ["campfire_cooking", "campfire", "cooking"],
        )

    def test_camel_case_whole_plus_subtokens(self):
        self.assertEqual(
            tokenize("ColourCombos app"),
            ["colourcombos", "colour", "combos", "app"],
        )

    def test_stopwords_and_short_tokens_dropped(self):
        self.assertEqual(
            tokenize("Why does the simulation exist? a I x"),
            ["simulation", "exist"],
        )

    def test_punctuation_and_digits(self):
        tokens = tokenize("BM25, TF-IDF! v2 sha256")
        self.assertIn("bm25", tokens)
        self.assertIn("tf", tokens)
        self.assertIn("idf", tokens)
        self.assertIn("v2", tokens)
        self.assertIn("sha256", tokens)


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.index = fixture_index()
        self.retriever = Retriever(self.index)

    def test_bm25_order_more_mentions_rank_higher(self):
        # "wallpaper": Crazy_Wallpaper tf=7 beats ColourCombos tf=1.
        results = self.retriever.search("wallpaper")
        self.assertEqual([r.repo for r in results],
                         ["Crazy_Wallpaper", "ColourCombos"])
        self.assertGreater(results[0].bm25, results[1].bm25)

    def test_bm25_length_normalisation(self):
        # Same tf, shorter document wins under BM25 b=0.75.
        index = fixture_index()
        index["documents"] = [
            doc("Short:commit:1", "Short", "commit", "2025-01-01T00:00:00Z",
                "zebra", {"zebra": 1, "apple": 1}, sha="1" * 40, length=2),
            doc("Long:commit:2", "Long", "commit", "2025-01-02T00:00:00Z",
                "zebra", {"zebra": 1, "filler": 98}, sha="2" * 40,
                length=99),
        ]
        index["df"] = {"zebra": 2, "apple": 1, "filler": 1}
        index["avg_len"] = 50.5
        results = Retriever(index).search("zebra")
        self.assertEqual(results[0].repo, "Short")
        self.assertGreater(results[0].bm25, results[1].bm25)

    def test_tfidf_cosine_bounds_and_identity(self):
        query = Counter({"campfire": 6, "cooking": 5, "simulation": 5,
                         "fire": 2, "recipe": 2})
        exact = self.retriever.tfidf_cosine(
            query, self.index["documents"][0], 0)
        self.assertAlmostEqual(exact, 1.0, places=6)
        orthogonal = self.retriever.tfidf_cosine(
            Counter({"database": 1}), self.index["documents"][0], 0)
        self.assertEqual(orthogonal, 0.0)
        for result in self.retriever.search("campfire cooking simulation"):
            self.assertGreaterEqual(result.cosine, 0.0)
            self.assertLessEqual(result.cosine, 1.0)
            self.assertEqual(result.tfidf, result.cosine)

    def test_hybrid_ranking_and_breakdown(self):
        results = self.retriever.search("colour palette")
        self.assertEqual(results[0].repo, "ColourCombos")
        top = results[0]
        self.assertAlmostEqual(
            top.combined,
            0.6 * top.norm_bm25 + 0.4 * top.cosine,
            places=9,
        )
        self.assertEqual(
            set(top.breakdown),
            {"combined", "bm25", "norm_bm25", "cosine", "coverage"})
        self.assertEqual(top.matched_terms, ("colour", "palette"))
        self.assertEqual(top.coverage, 1.0)

    def test_weights_are_tunable_and_change_ranking(self):
        # "Repeated" hammers the rare term alpha (BM25 favourite, but its
        # filler terms dilute the cosine); "Balanced" is exactly the query
        # (cosine 1.0). Eight extra documents make beta common, alpha rare.
        index = fixture_index()
        documents = [
            doc("Repeated:commit:1", "Repeated", "commit",
                "2025-01-01T00:00:00Z", "alpha",
                {"alpha": 5, **{f"filler{i}": 1 for i in range(5)}},
                sha="1" * 40, length=10),
            doc("Balanced:commit:2", "Balanced", "commit",
                "2025-01-02T00:00:00Z", "alpha beta",
                {"alpha": 1, "beta": 1}, sha="2" * 40, length=2),
        ]
        documents += [
            doc(f"Other{i}:commit:{i}", f"Other{i}", "commit",
                "2025-01-03T00:00:00Z", "beta",
                {"beta": 1, "other": 3}, sha="3" * 40, length=4)
            for i in range(8)
        ]
        index["documents"] = documents
        index["df"] = {}
        for d in documents:
            for term in d["tf"]:
                index["df"][term] = index["df"].get(term, 0) + 1
        index["avg_len"] = sum(d["len"] for d in documents) / len(documents)
        bm25_only = Retriever(index, w_bm25=1.0, w_tfidf=0.0)
        tfidf_only = Retriever(index, w_bm25=0.0, w_tfidf=1.0)
        self.assertEqual(
            bm25_only.search("alpha beta")[0].repo, "Repeated")
        self.assertEqual(
            tfidf_only.search("alpha beta")[0].repo, "Balanced")

    def test_invalid_weights_rejected(self):
        with self.assertRaises(ValueError):
            Retriever(self.index, w_bm25=0.0, w_tfidf=0.0)
        with self.assertRaises(ValueError):
            Retriever(self.index, w_bm25=-1.0)

    def test_missing_terms_are_graceful(self):
        # Term pruned from df but still present in a document's tf.
        index = fixture_index()
        del index["df"]["campfire"]
        results = Retriever(index).search("campfire")
        self.assertEqual(results[0].repo, "Campfire_Cooking")
        # Term absent everywhere: no results, no crash.
        self.assertEqual(self.retriever.search("kubernetes"), [])
        # Stopword-only query: nothing to search for.
        self.assertEqual(self.retriever.search("why does it"), [])


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.retriever = Retriever(fixture_index())

    def test_repo_filter(self):
        results = self.retriever.search("wallpaper", repo="ColourCombos")
        self.assertEqual([r.repo for r in results], ["ColourCombos"])

    def test_repo_filter_case_insensitive(self):
        results = self.retriever.search("wallpaper", repo="crazy_wallpaper")
        self.assertEqual([r.repo for r in results], ["Crazy_Wallpaper"])

    def test_type_filter(self):
        results = self.retriever.search("simulation", doc_type="pr")
        self.assertEqual([(r.repo, r.type, r.number) for r in results],
                         [("Campfire_Cooking", "pr", 7)])
        results = self.retriever.search("colour palette", doc_type="issue")
        self.assertEqual([(r.repo, r.type) for r in results],
                         [("ColourCombos", "issue")])

    def test_repo_and_type_filters_combine(self):
        results = self.retriever.search(
            "campfire simulation", repo="Campfire_Cooking",
            doc_type="issue")
        self.assertEqual([r.number for r in results], [2])

    def test_filter_matching_nothing_is_empty_not_error(self):
        self.assertEqual(
            self.retriever.search("wallpaper", repo="NoSuchRepo"), [])

    def test_invalid_type_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search("wallpaper", doc_type="release")


class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.retriever = Retriever(fixture_index())

    def test_timeline_orders_oldest_to_newest_same_selection(self):
        relevance = self.retriever.search("campfire cooking simulation")
        timeline = self.retriever.search(
            "campfire cooking simulation", timeline=True)
        self.assertEqual(
            {r.document["id"] for r in relevance},
            {r.document["id"] for r in timeline})
        dates = [r.date for r in timeline]
        self.assertEqual(dates, sorted(dates))
        # The originating issue (2024-12) precedes the core commit
        # (2025-03), which precedes the timing PR (2025-06).
        self.assertEqual(
            [(r.type, r.date[:10]) for r in timeline],
            [("issue", "2024-12-01"), ("commit", "2025-03-01"),
             ("pr", "2025-06-15")])
        # Relevance order is genuinely different (core commit first).
        self.assertEqual(relevance[0].type, "commit")

    def test_sort_timeline_undated_last(self):
        results = self.retriever.search("campfire cooking simulation")
        results[0].document = dict(results[0].document, date="")
        ordered = sort_timeline(results)
        self.assertEqual(ordered[-1].date, "")

    def test_gate_judges_best_not_oldest(self):
        # Timeline order puts a weaker hit first; the gate must still
        # pass on the strongest document.
        timeline = self.retriever.search(
            "campfire cooking simulation", timeline=True)
        self.assertFalse(is_low_confidence(timeline))


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.index = fixture_index()
        self.retriever = Retriever(self.index)

    def test_citations_per_type(self):
        by_id = {r.document["id"]: r
                 for r in self.retriever.search(
                     "campfire cooking simulation wallpaper colour",
                     top=10)}
        self.assertEqual(
            citation(by_id["Campfire_Cooking:commit:aaaa1111"]),
            "Campfire_Cooking commit aaaa111")
        self.assertEqual(
            citation(by_id["Campfire_Cooking:pr:7"]),
            "Campfire_Cooking PR #7")
        self.assertEqual(
            citation(by_id["ColourCombos:issue:3"]),
            "ColourCombos issue #3")

    def test_answer_hits_carry_everything(self):
        answer = answer_question(
            self.retriever, "campfire cooking simulation")
        self.assertFalse(answer.low_confidence)
        self.assertEqual(answer.message, "")
        top = answer.hits[0]
        self.assertEqual(top.repo, "Campfire_Cooking")
        self.assertEqual(top.type, "commit")
        self.assertEqual(top.date, "2025-03-01T10:00:00Z")
        self.assertEqual(top.title, "feat: campfire cooking simulation core")
        self.assertIn("simulation models fire", top.excerpt)
        self.assertEqual(
            top.url,
            "https://github.com/Geltrax69/Campfire_Cooking/commit/"
            "aaaa1111bbbb2222cccc3333dddd4444eeee5555")
        self.assertEqual(
            set(top.scores),
            {"combined", "bm25", "norm_bm25", "cosine", "coverage"})
        as_dict = answer.to_dict()
        self.assertEqual(as_dict["hits"][0]["citation"],
                         "Campfire_Cooking commit aaaa111")
        self.assertFalse(as_dict["low_confidence"])

    def test_extractive_answer_contains_citation_link_excerpt(self):
        results = self.retriever.search("campfire cooking simulation")
        answer = format_answer(
            "campfire cooking simulation", results)
        self.assertIn("Campfire_Cooking commit aaaa111 · 2025-03-01", answer)
        self.assertIn(
            "https://github.com/Geltrax69/Campfire_Cooking/commit/"
            "aaaa1111bbbb2222cccc3333dddd4444eeee5555",
            answer,
        )
        self.assertIn("simulation models fire", answer)

    def test_timeline_heading_and_order(self):
        results = self.retriever.search(
            "campfire cooking simulation", timeline=True)
        answer = format_answer(
            "campfire cooking simulation", results, timeline=True)
        self.assertIn("excavation layers", answer)
        self.assertLess(answer.index("2024-12-01"),
                        answer.index("2025-03-01"))
        self.assertLess(answer.index("2025-03-01"),
                        answer.index("2025-06-15"))

    def test_low_confidence_nonsense_query(self):
        answer = answer_question(
            self.retriever, "quantum blockchain hedging derivatives")
        self.assertEqual(answer.hits, [])
        self.assertTrue(answer.low_confidence)
        self.assertIn("history doesn't cover it", answer.message)
        rendered = format_answer(
            "quantum blockchain hedging derivatives", [])
        self.assertIn("history doesn't cover it", rendered)

    def test_low_confidence_weak_incidental_match(self):
        # One query term appears once inside a long, unrelated document,
        # and the rest of the question matches nothing: the gate trips.
        index = fixture_index()
        filler = {f"term{i}": 2 for i in range(120)}
        filler["zebra"] = 1
        index["documents"] = [
            doc("Huge:commit:9", "Huge", "commit", "2025-01-01T00:00:00Z",
                "big change", filler, sha="9" * 40,
                length=sum(filler.values())),
        ]
        index["df"] = {term: 1 for term in filler}
        index["avg_len"] = float(sum(filler.values()))
        retriever = Retriever(index)
        query = "zebra quantum blockchain hedging derivatives arbitrage"
        results = retriever.search(query)
        self.assertEqual(len(results), 1)  # it did match something...
        self.assertTrue(is_low_confidence(results))  # ...but too weakly
        answer = answer_question(retriever, query)
        self.assertTrue(answer.low_confidence)
        self.assertIn("history doesn't cover it", answer.message)

    def test_low_confidence_coverage_gate(self):
        # Strong cosine on one term, but the document covers only a quarter
        # of the question: coverage < MIN_COVERAGE trips the gate on its own.
        results = self.retriever.search("wallpaper quantum blockchain hedging")
        self.assertTrue(results)
        self.assertLess(results[0].coverage, MIN_COVERAGE)
        self.assertTrue(is_low_confidence(results))


REAL_INDEX = ROOT / "data" / "index.json"


@unittest.skipUnless(REAL_INDEX.exists(),
                     "data/index.json not built yet (ingest slice)")
class KnownQuestionTests(unittest.TestCase):
    """Against the real index: the obvious repo must be in the top 5
    distinct repos. Tolerant on purpose -- the coordinator activates
    these once ingest merges, and exact ranks depend on the real corpus.
    """

    @classmethod
    def setUpClass(cls):
        index = load_index(REAL_INDEX)
        if not index.get("documents"):
            raise unittest.SkipTest("data/index.json has no documents yet")
        cls.retriever = Retriever(index)

    def top_repos(self, query, n=5):
        repos = []
        for result in self.retriever.search(query, top=50):
            if result.repo not in repos:
                repos.append(result.repo)
            if len(repos) == n:
                break
        return repos

    def test_campfire_cooking_simulation(self):
        self.assertIn("Campfire_Cooking",
                      self.top_repos("campfire cooking simulation"))

    def test_wallpaper_gallery(self):
        self.assertIn("Crazy_Wallpaper",
                      self.top_repos("wallpaper gallery"))

    def test_colour_palette(self):
        self.assertIn("ColourCombos", self.top_repos("colour palette"))


if __name__ == "__main__":
    unittest.main()
