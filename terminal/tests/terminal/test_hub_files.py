"""`strata models files REPO` and `strata downloads add-hub`: the sizes of one Hugging Face repository and the download of one of them. The network is a
stand-in (no packet is sent) and the download queue is replaced: nothing is fetched or written here."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

from strata_cli import hub_files as H
from strata_control import acquisition, netpolicy
from tests.terminal.launch_support import run_cli

SHA = "a" * 40
H256 = lambda c: c * 64          # noqa: E731


def lfs(path, size, sha=None):
    return {"type": "file", "path": path, "size": 134, "lfs": {"oid": sha or H256("b"), "size": size, "pointerSize": 134}}


TREE = [
    {"type": "directory", "path": "Q8_0"},
    {"type": "file", "path": "README.md", "size": 900},
    lfs("Model-Q4_K_M.gguf", 20_000_000_000, H256("1")),
    lfs("Model-UD-IQ3_XXS.gguf", 13_000_000_000, H256("2")),
    lfs("Q8_0/Model-Q8_0-00001-of-00002.gguf", 30_000_000_000, H256("3")),
    lfs("Q8_0/Model-Q8_0-00002-of-00002.gguf", 7_000_000_000, H256("4")),
    lfs("BF16/Model-BF16-00001-of-00003.gguf", 40_000_000_000),       # part 2 and 3 missing
    {"type": "file", "path": "Model-F16.gguf", "size": 70_000_000_000},  # no LFS pointer: no SHA-256
    lfs("mmproj-F16.gguf", 900_000_000, H256("5")),
    lfs("../escape.gguf", 1_000),
    lfs("Tiny.strata", 5_000_000_000, H256("6")),
]


class Hub:
    """Stands in for netpolicy.urlopen: the model info and its tree."""

    def __init__(self, repo="someone/Model-GGUF", tree=TREE, gated=False, sha=SHA):
        self.repo, self.tree, self.gated, self.sha, self.urls = repo, tree, gated, sha, []

    def __call__(self, request, timeout=None):
        self.urls.append(request.full_url)
        path = urllib.parse.urlsplit(request.full_url).path
        if path == f"/api/models/{self.repo}":
            body = {"id": self.repo, "sha": self.sha, "gated": self.gated, "tags": ["gguf", "license:apache-2.0"]}
        elif path.startswith(f"/api/models/{self.repo}/tree/"):
            body = self.tree
        else:
            raise AssertionError(request.full_url)
        return io.BytesIO(json.dumps(body).encode())


class Sizes(unittest.TestCase):
    def test_sizes_are_grouped_and_smallest_first(self):
        got = H.files("someone/Model-GGUF", open_fn=Hub(), mirror="")
        offered = [(c["title"], c["parts"], c["bytes"]) for c in got["sizes"] if c["offered"]]
        self.assertEqual(offered, [("Tiny.strata", 1, 5_000_000_000), ("UD-IQ3_XXS", 1, 13_000_000_000),
                                   ("Q4_K_M", 1, 20_000_000_000), ("Q8_0", 2, 37_000_000_000)])
        why = {c["title"]: c["why_not"] for c in got["sizes"] if not c["offered"]}
        self.assertEqual(why["BF16"], "2 of its 3 parts are not in the repository")
        self.assertIn("no SHA-256", why["F16"])
        self.assertEqual([f["name"] for f in got["picture_readers"]], ["mmproj-F16.gguf"])
        self.assertNotIn("../escape.gguf", json.dumps(got))
        self.assertEqual((got["revision"], got["license"], got["no_download"], got["downloaded"]), (SHA, "apache-2.0", None, False))

    def test_the_list_is_read_at_one_commit(self):
        net = Hub()
        H.files("someone/Model-GGUF", open_fn=net, mirror="")
        self.assertTrue(net.urls[1].startswith(f"https://huggingface.co/api/models/someone/Model-GGUF/tree/{SHA}?"))

    def test_own_and_gated_repositories_offer_nothing(self):
        own = H.files("strata-engine/Qwen4-Strata", open_fn=Hub("strata-engine/Qwen4-Strata"), mirror="")
        self.assertEqual(own["no_download"], H.OWN)
        self.assertFalse(any(c["offered"] for c in own["sizes"]))
        gated = H.files("someone/Model-GGUF", open_fn=Hub(gated="manual"), mirror="")
        self.assertEqual(gated["no_download"], H.GATED)

    def test_paths_that_could_leave_the_folder_are_refused(self):
        for bad in ("../a.gguf", "/abs.gguf", "a\\b.gguf", "a/../b.gguf", "C:x.gguf", "a|b.gguf", "", None, ".hidden/x.gguf"):
            self.assertIsNone(H.safe_path(bad), bad)
        self.assertEqual(H.safe_path("Q8_0/Model-Q8_0-00001-of-00002.gguf"), "Q8_0/Model-Q8_0-00001-of-00002.gguf")

    def test_a_bad_repository_name_and_a_refused_start(self):
        with self.assertRaises(H.HubError):
            H.files("not a repo", open_fn=Hub())
        net = Hub()
        with acquisition.forbidden(), self.assertRaises(acquisition.AcquisitionRefused):
            H.files("someone/Model-GGUF", open_fn=net)
        self.assertEqual(net.urls, [])


class Plan(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="strata-hub-")
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        p = mock.patch.object(H, "_free", lambda path: 10 ** 15)
        p.start()
        self.addCleanup(p.stop)

    def test_a_split_size_goes_in_the_repository_folder_with_its_hashes(self):
        got = H.plan("someone/Model-GGUF", SHA, "Q8_0/Model-Q8_0", self.dest, open_fn=Hub(), mirror="")
        home = self.dest / "someone--Model-GGUF"
        self.assertEqual([f["to"] for f in got["files"]], [str(home / "Q8_0" / "Model-Q8_0-00001-of-00002.gguf"), str(home / "Q8_0" / "Model-Q8_0-00002-of-00002.gguf")])
        self.assertEqual([f["sha256"] for f in got["files"]], [H256("3"), H256("4")])
        self.assertEqual([f["bytes"] for f in got["files"]], [30_000_000_000, 7_000_000_000])
        self.assertEqual(got["files"][0]["key"], f"hub|someone/Model-GGUF|{SHA}|Q8_0/Model-Q8_0-00001-of-00002.gguf")
        self.assertEqual((got["first"], got["title"]), (got["files"][0]["to"], "someone/Model-GGUF · Q8_0"))
        self.assertFalse(home.exists(), "a plan writes nothing")

    def test_what_cannot_be_downloaded_says_why(self):
        cases = [("someone/Model-GGUF", SHA, "BF16/Model-BF16", Hub(), "parts are not in the repository"),
                 ("someone/Model-GGUF", SHA, "Model-F16.gguf", Hub(), "no SHA-256"),
                 ("someone/Model-GGUF", SHA, "nope", Hub(), "has no size"),
                 ("someone/Model-GGUF", "main", "Model-Q4_K_M.gguf", Hub(), "commit"),
                 ("strata-engine/Qwen4-Strata", SHA, "Tiny.strata", Hub("strata-engine/Qwen4-Strata"), "model list"),
                 ("someone/Model-GGUF", SHA, "Model-Q4_K_M.gguf", Hub(gated="auto"), "access request")]
        for repo, rev, choice, net, words in cases:
            with self.assertRaises(H.HubError) as ctx:
                H.plan(repo, rev, choice, self.dest, open_fn=net, mirror="")
            self.assertIn(words, str(ctx.exception), choice)
        with self.assertRaises(H.HubError):
            H.plan("someone/Model-GGUF", SHA, "Model-Q4_K_M.gguf", "relative/folder", open_fn=Hub(), mirror="")

    def test_not_enough_room(self):
        with mock.patch.object(H, "_free", lambda path: 5_000_000_000), self.assertRaises(H.HubError) as ctx:
            H.plan("someone/Model-GGUF", SHA, "Model-Q4_K_M.gguf", self.dest, open_fn=Hub(), mirror="")
        self.assertIn("not enough free space", str(ctx.exception))


class Address(unittest.TestCase):
    def test_the_address_is_the_file_at_the_commit(self):
        key = f"hub|someone/Model-GGUF|{SHA}|Q8_0/Model-Q8_0-00001-of-00002.gguf"
        self.assertEqual(H.url_of(key, ""), f"https://huggingface.co/someone/Model-GGUF/resolve/{SHA}/Q8_0/Model-Q8_0-00001-of-00002.gguf")
        with mock.patch.dict(os.environ, {"HF_ENDPOINT": "https://hf-mirror.example"}):
            self.assertTrue(H.url_of(key).startswith("https://hf-mirror.example/someone/"))
        for bad in ("hub|someone/Model|main|a.gguf", f"hub|bad repo|{SHA}|a.gguf", f"hub|someone/Model|{SHA}|../a.gguf", "qwen|x|y|z", ""):
            self.assertIsNone(H.url_of(bad, ""), bad)

    def test_the_downloader_asks_it(self):
        from strata_control import download_files
        key = f"hub|someone/Model-GGUF|{SHA}|Model-Q4_K_M.gguf"
        with mock.patch.dict(os.environ, {"HF_ENDPOINT": ""}):
            self.assertEqual(download_files.urls_for(object(), {}, {"key": key, "name": "Model-Q4_K_M.gguf"}),
                             [f"https://huggingface.co/someone/Model-GGUF/resolve/{SHA}/Model-Q4_K_M.gguf"])
            self.assertEqual(download_files.urls_for(object(), {}, {"key": "hub|x", "name": "a"}), [])


class Commands(unittest.TestCase):
    def test_models_files_words_and_json(self):
        with mock.patch.object(netpolicy, "urlopen", Hub()), mock.patch.dict(os.environ, {"HF_ENDPOINT": ""}):
            code, out, _ = run_cli(["models", "files", "someone/Model-GGUF"])
            self.assertEqual(code, 0)
            self.assertIn("Q8_0", out)
            self.assertIn("--choice Q8_0/Model-Q8_0", out)
            self.assertIn("37.0 GB", out)
            code, out, _ = run_cli(["models", "files", "someone/Model-GGUF", "--output", "json"])
            self.assertEqual((code, json.loads(out)["revision"]), (0, SHA))
            code, out, _ = run_cli(["models", "files", "bad", "--output", "json"])
            self.assertEqual((code, json.loads(out)["ok"]), (5, False))

    def test_add_hub_queues_the_planned_files(self):
        from strata_control import download_service as svc
        with tempfile.TemporaryDirectory() as dest, mock.patch.object(netpolicy, "urlopen", Hub()), mock.patch.dict(os.environ, {"HF_ENDPOINT": ""}), \
                mock.patch.object(H, "_free", lambda path: 10 ** 15), \
                mock.patch.object(svc, "add", side_effect=lambda title, files, **kw: {"id": "d1", "title": title, "total_bytes": sum(f["bytes"] for f in files),
                                                                                    "files": files, "then": kw.get("then")}) as add:
            code, out, _ = run_cli(["downloads", "add-hub", "someone/Model-GGUF", "--revision", SHA, "--choice", "Model-Q4_K_M.gguf", "--dest", dest,
                                    "--owner-pid", "42", "--output", "json"])
            doc = json.loads(out)
            self.assertEqual((code, doc["ok"]), (0, True))
            self.assertEqual(doc["first"], str(Path(dest) / "someone--Model-GGUF" / "Model-Q4_K_M.gguf"))
            title, files = add.call_args.args
            self.assertEqual((title, files[0]["sha256"], add.call_args.kwargs["owner_pid"]), ("someone/Model-GGUF · Q4_K_M", H256("1"), 42))
            self.assertEqual(add.call_args.kwargs["then"], {"use": doc["first"], "folder": doc["folder"]})
            code, out, _ = run_cli(["downloads", "add-hub", "someone/Model-GGUF", "--revision", SHA, "--choice", "BF16/Model-BF16", "--dest", dest, "--output", "json"])
            self.assertEqual((code, json.loads(out)["ok"]), (5, False))


if __name__ == "__main__":
    unittest.main()
