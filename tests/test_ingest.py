"""Tests for ingest.py. Fixture-based: no network, no corpus access.

Fake credential shapes are assembled dynamically so this file itself
never contains a literal token/key shape for scanners to flag.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ingest
from ingest import (
    assemble_index,
    build_commit_document,
    build_index,
    build_issue_document,
    build_pr_document,
    extract_added_lines,
    has_secret,
    is_credential_filename,
    is_excluded_repo,
    parse_git_log,
    parse_numstat,
    parse_remote_url,
    scan_index,
    scan_text,
    select_commits,
    tokenize,
)

FAKE_GH_TOKEN = "ghp_" + "A" * 36
FAKE_JWT = "eyJ" + "a" * 15 + "." + "b" * 15 + "." + "c" * 10
FAKE_KEY_HEADER = "-----BEGIN " + "RSA PRIVATE KEY-----"
SHA = "0123456789abcdef0123456789abcdef01234567"


def make_commit(**overrides):
    commit = {
        "sha": SHA,
        "date": "2026-01-02T03:04:05+05:30",
        "author": "Geltrax69",
        "parents": [],
        "subject": "fix wallpaper flicker on resize",
        "body": "The canvas repainted every frame.\nDebounce resize events.",
        "file_stats": [
            {"path": "src/wallpaper.js", "added": 12, "deleted": 3},
            {"path": "README.md", "added": 2, "deleted": 0},
        ],
    }
    commit.update(overrides)
    return commit


class TokenizeTest(unittest.TestCase):
    def test_matches_reference_examples(self):
        self.assertEqual(
            tokenize("How does Campfire_Cooking simulation work?"),
            ["campfire_cooking", "campfire", "cooking",
             "simulation", "work"])
        self.assertEqual(tokenize("wallpaper"), ["wallpaper"])


class SecretScanTest(unittest.TestCase):
    def test_token_shapes_detected(self):
        self.assertIn("github-token", scan_text(f"leaked {FAKE_GH_TOKEN}"))
        self.assertIn("jwt", scan_text(f"auth {FAKE_JWT}"))
        self.assertIn("private-key", scan_text(FAKE_KEY_HEADER))
        self.assertIn("aws-access-key",
                      scan_text("key AKIA" + "B" * 16))
        self.assertIn("api-key-sk", scan_text("sk-" + "x" * 30))

    def test_credential_assignment_detected_placeholders_allowed(self):
        self.assertTrue(has_secret('password = "hunter2hunter2"'))
        self.assertFalse(has_secret('password = "your-password-here"'))
        self.assertFalse(has_secret("the password field is required"))

    def test_clean_text_passes(self):
        self.assertEqual(scan_text("fix token refresh on expiry"), [])
        # Mid-word "sk-" is not a token shape (real corpus false positive).
        self.assertEqual(
            scan_text(".agents/tasks/task-zombie-apocalypse-game/task.json"),
            [])

    def test_credential_filenames(self):
        for path in (".env", "config/.env.production", "credentials.json",
                     "certs/server.pem", "id_rsa", "app/google-services.json",
                     "src/secret_keys.py"):
            self.assertTrue(is_credential_filename(path), path)
        for path in ("src/main.py", "README.md", "src/tokenizer.py"):
            self.assertFalse(is_credential_filename(path), path)


class ExclusionTest(unittest.TestCase):
    def test_excluded_repos(self):
        self.assertTrue(is_excluded_repo("scoreboard-pro"))
        self.assertTrue(is_excluded_repo("ScoreCast"))
        self.assertTrue(is_excluded_repo("score-cast-app"))
        self.assertFalse(is_excluded_repo("Campfire_Cooking"))

    def test_parse_remote_url(self):
        self.assertEqual(
            parse_remote_url("git@ssh.github.com:Geltrax69/Foo.git"),
            ("Geltrax69", "Foo"))
        self.assertEqual(
            parse_remote_url("https://github.com/Geltrax69/Foo"),
            ("Geltrax69", "Foo"))
        self.assertIsNone(parse_remote_url(""))


class GitParsingTest(unittest.TestCase):
    def test_parse_git_log(self):
        raw = ("\x1e" + SHA + "\x1f2026-01-02T03:04:05+05:30\x1fGeltrax69"
               "\x1fparent1\x1ffix flicker\x1fBody line one.\nLine two.\n")
        commits = parse_git_log(raw)
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0]["sha"], SHA)
        self.assertEqual(commits[0]["subject"], "fix flicker")
        self.assertIn("Line two.", commits[0]["body"])
        self.assertEqual(commits[0]["parents"], ["parent1"])

    def test_parse_numstat_binary_and_rename(self):
        raw = (f"\x1e{SHA}\n\n12\t3\tsrc/wallpaper.js\n"
               "-\t-\tassets/logo.png\n1\t1\told/name.py => new/name.py\n")
        stats = parse_numstat(raw)[SHA]
        self.assertEqual(stats[0], {"path": "src/wallpaper.js",
                                    "added": 12, "deleted": 3})
        self.assertIsNone(stats[1]["added"])
        self.assertEqual(stats[2]["path"], "new/name.py")

    def test_extract_added_lines(self):
        patch = ("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n"
                 "@@ -1 +1 @@\n-old line\n+new line here\n"
                 "+" + "y" * 400 + "\n")
        self.assertEqual(extract_added_lines(patch), "new line here")


class DocumentTest(unittest.TestCase):
    def test_commit_document_shape_and_url(self):
        doc = build_commit_document("Crazy_Wallpaper", make_commit(),
                                    added_lines="debounce(resize, 120)")
        self.assertEqual(doc["id"], f"Crazy_Wallpaper:commit:{SHA}")
        self.assertEqual(
            doc["url"],
            f"https://github.com/Geltrax69/Crazy_Wallpaper/commit/{SHA}")
        self.assertEqual(doc["sha"], SHA)
        self.assertIsNone(doc["number"])
        self.assertEqual(doc["files"], ["src/wallpaper.js", "README.md"])
        self.assertIn("Debounce resize events.", doc["text"])

    def test_field_weighting(self):
        # "wallpaper": title x3 + path token x2 = 5 (body has none).
        # "flicker": title only = 3. "debounce": body x1 + added x1 = 2.
        # "crazy_wallpaper" repo token x2 (plus sub-tokens crazy/wallpaper).
        doc = build_commit_document("Crazy_Wallpaper", make_commit(),
                                    added_lines="debounce(resize, 120)")
        tf = doc["_tf"]
        self.assertEqual(tf["flicker"], 3)
        self.assertEqual(tf["debounce"], 2)
        self.assertEqual(tf["crazy_wallpaper"], 2)
        self.assertGreaterEqual(tf["wallpaper"], 5)
        self.assertEqual(doc["_len"], sum(tf.values()))

    def test_credential_files_excluded_from_files(self):
        commit = make_commit(file_stats=[
            {"path": ".env", "added": 3, "deleted": 0},
            {"path": "src/main.py", "added": 5, "deleted": 1},
        ])
        doc = build_commit_document("Repo", commit)
        self.assertEqual(doc["files"], ["src/main.py"])

    def test_planted_token_drops_commit_document(self):
        doc = build_commit_document(
            "Repo", make_commit(),
            added_lines=f'const t = "{FAKE_GH_TOKEN}";')
        self.assertIsNone(doc)
        doc = build_commit_document(
            "Repo", make_commit(body=f"oops {FAKE_JWT}"))
        self.assertIsNone(doc)

    def test_issue_and_pr_documents(self):
        issue = {"number": 7, "title": "Crash on save", "body": "Steps...",
                 "created_at": "2026-02-01T00:00:00Z",
                 "user": {"login": "Geltrax69"},
                 "labels": [{"name": "bug"}]}
        doc = build_issue_document("Repo", issue)
        self.assertEqual(doc["id"], "Repo:issue:7")
        self.assertEqual(doc["url"],
                         "https://github.com/Geltrax69/Repo/issues/7")
        self.assertEqual(doc["number"], 7)
        self.assertIsNone(doc["sha"])
        self.assertEqual(doc["_tf"]["crash"], 3)  # title weight
        self.assertEqual(doc["_tf"]["bug"], 1)    # label, body weight

        pr = dict(issue, number=9, title="Fix crash")
        doc = build_pr_document("Repo", pr)
        self.assertEqual(doc["id"], "Repo:pr:9")
        self.assertEqual(doc["url"],
                         "https://github.com/Geltrax69/Repo/pull/9")

        bad = dict(issue, body=f"token {FAKE_GH_TOKEN}")
        self.assertIsNone(build_issue_document("Repo", bad))


class QuotaTest(unittest.TestCase):
    def _commits(self, repo, count, rich_at=None):
        commits = []
        for i in range(count):
            body = "rich rationale " * 20 if i == rich_at else ""
            commits.append({
                "sha": f"{repo}-{i:04d}",
                "date": f"2026-01-{(i % 28) + 1:02d}T00:00:00Z",
                "subject": f"commit {i}", "body": body,
                "file_stats": [],
            })
        # Dates must be monotonic for bucket logic; use index order.
        for i, commit in enumerate(commits):
            commit["date"] = f"2026-{1 + i // 28:02d}-{i % 28 + 1:02d}T00:00:00Z"
        return commits

    def test_under_budget_keeps_everything(self):
        by_repo = {"A": self._commits("A", 5), "B": self._commits("B", 3)}
        selected = select_commits(by_repo, budget=100)
        self.assertEqual(len(selected["A"]), 5)
        self.assertEqual(len(selected["B"]), 3)

    def test_sqrt_quotas_and_time_spread(self):
        by_repo = {"Big": self._commits("Big", 400),
                   "Small": self._commits("Small", 25)}
        selected = select_commits(by_repo, budget=100)
        # sqrt(400):sqrt(25) = 4:1 -> Big ~80, Small ~20 (floor/cap aside).
        self.assertGreater(len(selected["Big"]), len(selected["Small"]))
        self.assertLessEqual(len(selected["Big"]), 90)
        self.assertGreaterEqual(len(selected["Small"]), 10)
        dates = [c["date"] for c in selected["Big"]]
        self.assertEqual(dates, sorted(dates))
        # Spread: earliest and latest eras both represented.
        self.assertLess(dates[0], "2026-03-01")
        self.assertGreater(dates[-1], "2026-12-01")

    def test_message_rich_wins_its_bucket(self):
        commits = self._commits("A", 40, rich_at=5)
        selected = select_commits({"A": commits, "B": self._commits("B", 400)},
                                  budget=50)
        self.assertIn("A-0005", [c["sha"] for c in selected["A"]])


class IndexAssemblyTest(unittest.TestCase):
    def test_schema_shape_stats_df_avg_len(self):
        docs = [
            build_commit_document("Repo", make_commit()),
            build_issue_document("Repo", {
                "number": 1, "title": "Wallpaper flicker",
                "body": "It flickers.", "created_at": "2026-02-01T00:00:00Z",
                "user": {"login": "Geltrax69"}, "labels": []}),
        ]
        index = assemble_index(docs, generated="2026-12-12T00:00:00Z")
        self.assertEqual(index["version"], 1)
        self.assertEqual(index["owner"], "Geltrax69")
        self.assertEqual(index["stats"], {"repos": 1, "commits": 1,
                                          "prs": 0, "issues": 1,
                                          "documents": 2})
        expected_keys = {"id", "repo", "type", "date", "title", "text",
                         "url", "sha", "number", "author", "files",
                         "len", "tf"}
        for doc in index["documents"]:
            self.assertEqual(set(doc), expected_keys)
            self.assertLessEqual(len(doc["text"]), ingest.TEXT_CAP)
        self.assertAlmostEqual(
            index["avg_len"],
            sum(d["len"] for d in index["documents"]) / 2)
        for term, df in index["df"].items():
            self.assertEqual(
                df, sum(1 for d in index["documents"] if term in d["tf"]))
        json.dumps(index)  # serialisable
        self.assertEqual(scan_index(index), [])

    def test_scan_index_catches_dirty_document(self):
        index = assemble_index([build_commit_document("Repo", make_commit())])
        index["documents"][0]["text"] = f"leaked {FAKE_GH_TOKEN}"
        findings = scan_index(index)
        self.assertTrue(any(f["pattern"] == "github-token"
                            for f in findings))


class EndToEndTest(unittest.TestCase):
    """Real git repo in a temp dir + fake GitHub fetcher; no network."""

    def _git(self, cwd, *args):
        subprocess.run(["git", "-C", str(cwd), *args], check=True,
                       capture_output=True, text=True)

    def test_build_index_from_fixture_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "checked"
            repo = corpus / "FixtureRepo"
            repo.mkdir(parents=True)
            self._git(repo, "init", "-q", "-b", "main")
            self._git(repo, "config", "user.name", "Geltrax69")
            self._git(repo, "config", "user.email", "fixture@example.com")
            (repo / "main.py").write_text(
                "# debounce resize to stop wallpaper flicker\n")
            self._git(repo, "add", ".")
            self._git(repo, "commit", "-q", "-m",
                      "fix wallpaper flicker", "-m",
                      "Debounce resize events so the canvas stops repainting.")
            # A credential-named file in a second commit: path excluded,
            # its content never fetched.
            (repo / ".env").write_text("SOME_SETTING=not-a-real-value\n")
            self._git(repo, "add", ".")
            self._git(repo, "commit", "-q", "-m", "add local settings file")
            # Excluded clone and a non-repo entry are skipped.
            (corpus / "scoreboard-pro").mkdir()
            (corpus / "loose.txt").write_text("hi")

            def fake_fetcher(repo_name, kind):
                if kind == "issues":
                    return [{"number": 3, "title": "Flicker returns",
                             "body": "On ultrawide monitors.",
                             "created_at": "2026-03-01T00:00:00Z",
                             "user": {"login": "Geltrax69"}, "labels": []}]
                return []

            index, report = build_index(
                corpus, cache_dir=Path(tmp) / "cache",
                github_fetcher=fake_fetcher)
            self.assertEqual(report["commits_raw"], 2)
            self.assertIn({"name": "scoreboard-pro", "reason": "excluded"},
                          report["skipped"])
            self.assertEqual(index["stats"]["commits"], 2)
            self.assertEqual(index["stats"]["issues"], 1)
            self.assertEqual(scan_index(index), [])
            payload = json.dumps(index)
            self.assertNotIn("not-a-real-value", payload)
            self.assertNotIn(".env", payload)
            commit_docs = [d for d in index["documents"]
                           if d["type"] == "commit"]
            flicker = next(d for d in commit_docs
                           if "flicker" in d["title"])
            self.assertIn("debounce", flicker["tf"])
            self.assertEqual(flicker["files"], ["main.py"])


if __name__ == "__main__":
    unittest.main()
