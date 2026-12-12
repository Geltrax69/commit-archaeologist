"""CLI smoke tests for dig.py, on a small fixture index."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import dig as dig_cli  # noqa: E402
from retrieval import Retriever  # noqa: E402


def fixture_index():
    documents = [
        {
            "id": "Campfire_Cooking:issue:2",
            "repo": "Campfire_Cooking", "type": "issue",
            "date": "2024-12-01T10:00:00Z",
            "title": "Why a campfire cooking simulation?",
            "text": "A cooking game built around a campfire simulation.",
            "url": "https://github.com/Geltrax69/Campfire_Cooking/issues/2",
            "sha": None, "number": 2, "author": "Geltrax69", "files": [],
            "len": 14,
            "tf": {"campfire": 5, "simulation": 5, "cooking": 2, "game": 2},
        },
        {
            "id": "Campfire_Cooking:commit:aaaa1111",
            "repo": "Campfire_Cooking", "type": "commit",
            "date": "2025-03-01T10:00:00Z",
            "title": "feat: campfire cooking simulation core",
            "text": "The simulation models fire and cooking over a campfire.",
            "url": "https://github.com/Geltrax69/Campfire_Cooking/commit/"
                   "aaaa1111bbbb2222cccc3333dddd4444eeee5555",
            "sha": "aaaa1111bbbb2222cccc3333dddd4444eeee5555",
            "number": None, "author": "Geltrax69",
            "files": ["src/simulation.py"],
            "len": 20,
            "tf": {"campfire": 6, "cooking": 5, "simulation": 5, "fire": 2,
                   "recipe": 2},
        },
        {
            "id": "Crazy_Wallpaper:commit:bbbb2222",
            "repo": "Crazy_Wallpaper", "type": "commit",
            "date": "2025-01-20T10:00:00Z",
            "title": "feat: wallpaper gallery grid",
            "text": "A wallpaper gallery of images.",
            "url": "https://github.com/Geltrax69/Crazy_Wallpaper/commit/"
                   "bbbb2222cccc3333dddd4444eeee5555ffff6666",
            "sha": "bbbb2222cccc3333dddd4444eeee5555ffff6666",
            "number": None, "author": "Geltrax69", "files": [],
            "len": 18,
            "tf": {"wallpaper": 7, "gallery": 4, "image": 3, "colour": 2,
                   "palette": 2},
        },
    ]
    df = {}
    for d in documents:
        for term in d["tf"]:
            df[term] = df.get(term, 0) + 1
    return {
        "version": 1,
        "generated": "2026-12-12T00:00:00Z",
        "owner": "Geltrax69",
        "stats": {"repos": 2, "commits": 2, "prs": 0, "issues": 1,
                  "documents": len(documents)},
        "avg_len": sum(d["len"] for d in documents) / len(documents),
        "df": df,
        "documents": documents,
    }


class DigCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.index_path = str(Path(self.tmp.name) / "index.json")
        Path(self.index_path).write_text(
            json.dumps(fixture_index()), encoding="utf-8")

    def run_cli(self, argv):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = dig_cli.main(argv)
        return code, stdout.getvalue()

    def test_cli_prints_cited_answer(self):
        code, out = self.run_cli(
            ["--index", self.index_path,
             "why", "does", "the", "campfire", "simulation", "exist?"])
        self.assertEqual(code, 0)
        self.assertIn("Campfire_Cooking commit aaaa111", out)
        self.assertIn(
            "https://github.com/Geltrax69/Campfire_Cooking/commit/"
            "aaaa1111bbbb2222cccc3333dddd4444eeee5555", out)

    def test_cli_timeline_orders_oldest_first(self):
        code, out = self.run_cli(
            ["--index", self.index_path, "--timeline",
             "campfire", "cooking", "simulation"])
        self.assertEqual(code, 0)
        self.assertIn("excavation layers", out)
        self.assertLess(out.index("2024-12-01"), out.index("2025-03-01"))

    def test_cli_repo_and_type_filters(self):
        code, out = self.run_cli(
            ["--index", self.index_path, "--repo", "Crazy_Wallpaper",
             "--type", "commit", "wallpaper"])
        self.assertEqual(code, 0)
        self.assertIn("Crazy_Wallpaper commit bbbb222", out)
        self.assertNotIn("Campfire_Cooking", out)

    def test_cli_top_and_breakdown(self):
        code, out = self.run_cli(
            ["--index", self.index_path, "--breakdown", "--top", "1",
             "wallpaper"])
        self.assertEqual(code, 0)
        self.assertIn("combined=", out)
        self.assertIn("bm25=", out)
        self.assertIn("cosine=", out)
        self.assertIn("coverage=", out)
        self.assertEqual(out.count("Crazy_Wallpaper commit"), 1)

    def test_cli_json_shape(self):
        code, out = self.run_cli(
            ["--index", self.index_path, "--json",
             "campfire", "cooking", "simulation"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["query"], "campfire cooking simulation")
        self.assertFalse(payload["low_confidence"])
        self.assertFalse(payload["timeline"])
        self.assertIsNone(payload["generated"])
        top = payload["hits"][0]
        self.assertEqual(top["repo"], "Campfire_Cooking")
        self.assertEqual(top["type"], "commit")
        self.assertEqual(top["date"], "2025-03-01T10:00:00Z")
        self.assertTrue(top["title"])
        self.assertTrue(top["excerpt"])
        self.assertTrue(top["url"].startswith("https://github.com/"))
        self.assertEqual(
            set(top["scores"]),
            {"combined", "bm25", "norm_bm25", "cosine", "coverage"})

    def test_cli_low_confidence_stated_plainly_exit_zero(self):
        code, out = self.run_cli(
            ["--index", self.index_path,
             "quantum", "blockchain", "hedging"])
        self.assertEqual(code, 0)
        self.assertIn("history doesn't cover it", out)
        code, out = self.run_cli(
            ["--index", self.index_path, "--json",
             "quantum", "blockchain", "hedging"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertTrue(payload["low_confidence"])
        self.assertIn("history doesn't cover it", payload["message"])

    def test_cli_missing_index_is_clear_error(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = dig_cli.main(
                ["--index", str(Path(self.tmp.name) / "nope.json"), "hi"])
        self.assertEqual(code, 2)
        self.assertIn("Index not found", stderr.getvalue())

    def test_cli_invalid_type_and_top_are_usage_errors(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                dig_cli.main(["--index", self.index_path,
                              "--type", "release", "wallpaper"])
            self.assertEqual(ctx.exception.code, 2)
            with self.assertRaises(SystemExit) as ctx:
                dig_cli.main(["--index", self.index_path,
                              "--top", "0", "wallpaper"])
            self.assertEqual(ctx.exception.code, 2)

    def test_llm_off_by_default_no_key_needed(self):
        index = fixture_index()
        results = Retriever(index).search("wallpaper")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(dig_cli.llm_answer("wallpaper", results))
        # And the CLI answers extractively with no key in the environment.
        with mock.patch.dict(os.environ, {}, clear=True):
            code, out = self.run_cli(
                ["--index", self.index_path, "wallpaper"])
        self.assertEqual(code, 0)
        self.assertIn("Crazy_Wallpaper", out)


if __name__ == "__main__":
    unittest.main()
