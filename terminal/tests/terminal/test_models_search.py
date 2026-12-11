"""`strata models search`: the Hugging Face repositories with the tag `strata` or "strata" in the name, as a list. The network is a stand-in: every
test gives its own answers, so no packet is sent. The command only lists: it writes nothing and downloads nothing."""

from __future__ import annotations

import io
import json
import os
import unittest
import urllib.error
import urllib.parse
from unittest import mock

from strata_cli import models_search as MS
from strata_control import acquisition, netpolicy
from tests.terminal.launch_support import run_cli


def repo(name, *, tags=(), files=(), downloads=0, **more):
    return {"id": name, "tags": list(tags), "siblings": [{"rfilename": f} for f in files], "downloads": downloads, **more}


OFFICIAL = repo("strata-engine/Qwen4-35B-A3B-Strata", tags=["strata", "license:apache-2.0"], downloads=900, likes=7,
                files=["Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-PLE-Q4.gguf", "README.md"], lastModified="2026-11-02T10:00:00.000Z")
TAGGED = repo("someone/Tiny-Tune", tags=["Strata", "gguf"], files=["tiny.Q4_K_M.gguf"], downloads=5000)
NAMED = repo("other/qwen4-strata-merge", files=["merge.strata"], downloads=12, gated="auto")
NO_FILES = repo("lab/substrata-bert", files=["model.safetensors"], downloads=99999)
UNRELATED = repo("lab/plain-model", tags=["gguf"], files=["a.gguf"])


class Net:
    """Stands in for netpolicy.urlopen: the tag read answers `tagged`, the name read `named`."""

    def __init__(self, tagged=(), named=(), fail=None):
        self.tagged, self.named, self.fail, self.urls = list(tagged), list(named), fail, []

    def __call__(self, request, timeout=None):
        self.urls.append(request.full_url)
        self.headers = dict(request.header_items())
        if self.fail is not None:
            raise self.fail
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
        return io.BytesIO(json.dumps(self.tagged if "filter" in query else self.named).encode())


class Answer(io.BytesIO):
    def __init__(self, data: bytes, link: str | None = None):
        super().__init__(data)
        self.headers = {"Link": link} if link else {}


class Pages:
    """A model list that answers in pages of `size`, linked with the Link header as Hugging Face does (Codex's case on PR 1: a match below the
    first 100 of a download-sorted list)."""

    def __init__(self, entries, size=100, host="https://huggingface.co", next_host=None):
        self.entries, self.size, self.host, self.next_host, self.urls = entries, size, host, next_host or host, []

    def __call__(self, request, timeout=None):
        self.urls.append(request.full_url)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query).items()}
        rows = [e for e in self.entries if (q.get("filter") is None or q["filter"] in e["tags"])
                and (q.get("search") is None or q["search"].lower() in e["id"].lower())
                and (q.get("author") is None or e["id"].split("/")[0] == q["author"])]
        at = int(q.get("cursor", 0))
        page = rows[at:at + self.size]
        link = None
        if at + self.size < len(rows):
            nxt = dict(q, cursor=str(at + self.size))
            link = f'<{self.next_host}/api/models?{urllib.parse.urlencode(nxt)}>; rel="next"'
        return Answer(json.dumps(page).encode(), link)


CROWD = [repo(f"crowd/strata-{i:03d}", tags=["strata"], files=["m.gguf"], downloads=10_000 - i) for i in range(150)]
LOW = repo("strata-engine/Rare-Strata", tags=["strata"], files=["Rare.strata"], downloads=3)


class Paging(unittest.TestCase):
    def test_a_match_below_the_first_page_is_found(self):
        net = Pages(CROWD + [LOW])
        got = MS.search(["rare"], open_fn=net, mirror="")
        self.assertEqual([r["repo"] for r in got["repositories"]], ["strata-engine/Rare-Strata"])
        self.assertTrue(got["complete"])

    def test_official_and_words_are_sent_with_the_request(self):
        net = Pages(CROWD + [LOW])
        got = MS.search(["rare", "x"], official=True, open_fn=net, mirror="")
        self.assertEqual(got["repositories"], [])           # "x" is not in the name
        queries = [urllib.parse.parse_qs(urllib.parse.urlsplit(u).query) for u in net.urls]
        self.assertTrue(all(q["author"] == ["strata-engine"] for q in queries))
        self.assertEqual([q.get("search") for q in queries], [["rare"], ["strata"]])
        self.assertEqual(len(net.urls), 2)                   # one page each: the author filter leaves one repository

    def test_every_page_is_read_and_joined(self):
        got = MS.search(open_fn=Pages(CROWD + [LOW]), limit=100, mirror="")
        self.assertEqual(got["repository_count"] + got["more"], 151)
        self.assertEqual(got["repositories"][0]["repo"], "strata-engine/Rare-Strata")   # official first, whatever its downloads

    def test_a_list_cut_at_the_page_cap_says_so(self):
        got = MS.search(["nothing"], open_fn=Pages(CROWD + [LOW], size=10), mirror="", max_pages=2)
        self.assertFalse(got["complete"])
        self.assertIn("there may be more further down", MS.words(got))
        got = MS.search(open_fn=Pages(CROWD, size=10), mirror="", max_pages=2)
        self.assertIn("a less downloaded match may be missing", MS.words(got))

    def test_a_next_link_to_another_host_is_not_followed(self):
        net = Pages(CROWD + [LOW], next_host="https://elsewhere.example")
        got = MS.search(open_fn=net, mirror="")
        self.assertEqual(len(net.urls), 2)
        self.assertTrue(all(u.startswith("https://huggingface.co/") for u in net.urls))
        self.assertFalse(got["complete"])                    # not read, so not claimed
        self.assertIsNone(MS.next_page('<http://huggingface.co/api/models?cursor=1>; rel="next"', "https://huggingface.co"))
        self.assertEqual(MS.next_page('<https://huggingface.co/api/models?cursor=1>; rel="next"', "https://huggingface.co"),
                         "https://huggingface.co/api/models?cursor=1")


class Rows(unittest.TestCase):
    def test_a_tag_or_a_name_is_a_match_and_nothing_else(self):
        self.assertEqual(MS.row(TAGGED)["matched"], ["tag"])
        self.assertEqual(MS.row(NAMED)["matched"], ["name"])
        self.assertEqual(MS.row(OFFICIAL)["matched"], ["tag", "name"])
        self.assertIsNone(MS.row(UNRELATED))

    def test_the_row_counts_the_files_strata_reads(self):
        r = MS.row(OFFICIAL)
        self.assertEqual((r["strata_files"], r["gguf_files"], r["license"], r["last_modified"], r["official"]), (1, 1, "apache-2.0", "2026-11-02", True))
        self.assertFalse(MS.row(TAGGED)["official"])
        self.assertTrue(MS.row(NAMED)["gated"])

    def test_an_entry_that_is_not_well_formed_is_left_out(self):
        for bad in (None, "x", {}, {"id": 7}, {"id": "strata\x1b[2J/evil"}, {"id": "no-slash-strata"}, {"id": "a/strata\nofficial"}):
            self.assertIsNone(MS.row(bad), bad)

    def test_odd_values_do_not_reach_the_screen(self):
        r = MS.row({"id": "a/strata-x", "tags": ["license:\x1b[31mred", 5], "downloads": "many", "likes": -3, "lastModified": "\x07now", "siblings": "none"})
        self.assertEqual((r["license"], r["downloads"], r["likes"], r["last_modified"], r["strata_files"]), (None, 0, 0, None, None))
        self.assertTrue(MS.has_model_files(r), "an answer without a file list hides nothing")


class Search(unittest.TestCase):
    def test_both_reads_are_joined_official_first_then_by_downloads(self):
        net = Net(tagged=[TAGGED, OFFICIAL], named=[NAMED, OFFICIAL, NO_FILES, UNRELATED])
        got = MS.search(open_fn=net, mirror="")
        self.assertEqual([r["repo"] for r in got["repositories"]], ["strata-engine/Qwen4-35B-A3B-Strata", "someone/Tiny-Tune", "other/qwen4-strata-merge"])
        self.assertEqual((got["hidden_without_model_files"], got["downloaded"], got["more"]), (1, False, 0))
        self.assertEqual(len(net.urls), 2)
        for url in net.urls:
            self.assertTrue(url.startswith("https://huggingface.co/api/models?"), url)

    def test_all_shows_the_matches_without_model_files(self):
        got = MS.search(open_fn=Net(named=[NO_FILES]), show_all=True, mirror="")
        self.assertEqual([r["repo"] for r in got["repositories"]], ["lab/substrata-bert"])

    def test_words_official_and_limit_narrow_the_list(self):
        net = Net(tagged=[TAGGED, OFFICIAL], named=[NAMED])
        self.assertEqual([r["repo"] for r in MS.search(["QWEN4"], open_fn=net, mirror="")["repositories"]],
                         ["strata-engine/Qwen4-35B-A3B-Strata", "other/qwen4-strata-merge"])
        self.assertEqual([r["repo"] for r in MS.search(official=True, open_fn=net, mirror="")["repositories"]], ["strata-engine/Qwen4-35B-A3B-Strata"])
        one = MS.search(limit=1, open_fn=net, mirror="")
        self.assertEqual((one["repository_count"], one["more"]), (1, 2))
        for bad in (0, 101):
            with self.assertRaises(ValueError):
                MS.search(limit=bad, open_fn=net)

    def test_hf_endpoint_names_the_host(self):
        net = Net()
        with mock.patch.dict(os.environ, {"HF_ENDPOINT": "https://hf-mirror.example/"}):
            got = MS.search(open_fn=net)
        self.assertEqual(got["source"], "https://hf-mirror.example")
        self.assertTrue(all(u.startswith("https://hf-mirror.example/api/models?") for u in net.urls))

    def test_the_request_says_nothing_about_the_person(self):
        net = Net()
        MS.search(open_fn=net, mirror="")
        self.assertEqual({k.lower() for k in net.headers}, {"user-agent", "accept"})
        self.assertEqual(net.headers["User-agent"], "strata")

    def test_a_failure_is_one_typed_error(self):
        memory = mock.patch.object(netpolicy, "HOSTS", netpolicy.HostMemory())
        for fail in (urllib.error.HTTPError("u", 404, "no", {}, io.BytesIO()), ConnectionRefusedError(111, "refused")):
            with memory, mock.patch.object(netpolicy, "REFUSALS", mock.Mock(refused_recently=lambda key: False)):
                with self.assertRaises(MS.SearchError):
                    MS.search(open_fn=Net(fail=fail), mirror="")
        with self.assertRaises(MS.SearchError):
            MS.search(open_fn=lambda request, timeout=None: io.BytesIO(b'{"error": "x"}'), mirror="")

    def test_it_is_refused_where_acquiring_is_forbidden(self):
        net = Net()
        with acquisition.forbidden(), self.assertRaises(acquisition.AcquisitionRefused):
            MS.search(open_fn=net)
        self.assertEqual(net.urls, [])


class Command(unittest.TestCase):
    def run_it(self, argv, net):
        with mock.patch.object(netpolicy, "urlopen", net), mock.patch.dict(os.environ, {"HF_ENDPOINT": ""}):
            return run_cli(["models", "search", *argv])

    def test_the_words_name_each_repository_and_say_nothing_was_downloaded(self):
        code, out, _err = self.run_it([], Net(tagged=[OFFICIAL, TAGGED], named=[NO_FILES]))
        self.assertEqual(code, 0)
        self.assertIn("strata-engine/Qwen4-35B-A3B-Strata  official   1 .strata, 1 .gguf  900 downloads  apache-2.0  updated 2026-11-02", out)
        self.assertIn("https://huggingface.co/someone/Tiny-Tune", out)
        self.assertIn("community  1 .gguf  5,000 downloads", out)
        self.assertIn("Nothing was downloaded.", out)
        self.assertIn("Strata has not checked its files", out)
        self.assertIn("1 more have no .strata or .gguf file", out)

    def test_json_and_an_empty_list(self):
        code, out, _err = self.run_it(["nothing-like-this", "--output", "json"], Net(tagged=[OFFICIAL]))
        doc = json.loads(out)
        self.assertEqual((code, doc["ok"], doc["repositories"], doc["query"]["words"]), (0, True, [], ["nothing-like-this"]))
        code, out, _err = self.run_it(["--official"], Net())
        self.assertEqual(code, 0)
        self.assertIn("under Strata's own account.", out)

    def test_a_bad_limit_is_a_usage_error_and_a_failed_read_exit_5(self):
        self.assertEqual(self.run_it(["--limit", "0"], Net())[0], 2)
        code, out, _err = self.run_it(["--output", "json"], Net(fail=urllib.error.HTTPError("u", 500, "down", {}, io.BytesIO())))
        doc = json.loads(out)
        self.assertEqual((code, doc["ok"], doc["error"]["code"]), (5, False, 5))


if __name__ == "__main__":
    unittest.main()


class Architecture(unittest.TestCase):
    """The list asks for each repository's GGUF architecture and hides those Strata does not run (the list Use local model files checks against)."""

    def test_the_list_is_asked_for_the_architecture(self):
        tagged, named = MS.urls("https://huggingface.co", ["qwen4"])
        for url in (tagged, named):
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
            self.assertEqual(query["expand[]"], list(MS.EXPAND))
            self.assertNotIn("full", query)
        self.assertIn("full=true", MS.urls("https://huggingface.co", expand=False)[0])

    def test_a_kind_strata_does_not_run_is_hidden_and_counted(self):
        runs = repo("someone/Qwen36-strata-GGUF", tags=["strata"], files=["a.gguf"], gguf={"architecture": "qwen35moe", "total": 1})
        llama = repo("someone/Llama-strata-GGUF", tags=["strata"], files=["b.gguf"], gguf={"architecture": "llama"}, downloads=10_000)
        own = repo("someone/x-strata", tags=["strata"], files=["x.strata"])
        odd = repo("someone/y-strata", tags=["strata"], files=["y.gguf"], gguf={"architecture": "x\nFAKE LINE"})
        got = MS.search(open_fn=Net(tagged=[runs, llama, own, odd]), mirror="")
        by = {r["repo"]: r for r in got["repositories"]}
        self.assertEqual(set(by), {"someone/Qwen36-strata-GGUF", "someone/x-strata", "someone/y-strata"})
        self.assertEqual((by["someone/Qwen36-strata-GGUF"]["architecture"], by["someone/Qwen36-strata-GGUF"]["runs"]), ("qwen35moe", True))
        self.assertEqual((by["someone/x-strata"]["runs"], by["someone/y-strata"]["architecture"]), (None, None))
        self.assertEqual(got["hidden_not_runnable"], 1)
        self.assertIn("1 more hold a kind of model Strata does not run", MS.words(got))
        every = MS.search(open_fn=Net(tagged=[runs, llama]), mirror="", show_all=True)
        self.assertEqual(len(every["repositories"]), 2)
        self.assertEqual(every["hidden_not_runnable"], 0)

    def test_a_mirror_that_refuses_expand_still_lists(self):
        class Mirror(Net):
            def __call__(self, request, timeout=None):
                if "expand" in request.full_url:
                    self.urls.append(request.full_url)
                    raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, None)
                return super().__call__(request, timeout)
        net = Mirror(tagged=[TAGGED])
        got = MS.search(open_fn=net, mirror="")
        self.assertEqual([r["repo"] for r in got["repositories"]], ["someone/Tiny-Tune"])
        self.assertTrue(all("full=true" in u for u in net.urls if "expand" not in u))
