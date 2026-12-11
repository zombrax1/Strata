"""`strata models search [WORDS]`: the model repositories on Hugging Face that carry the tag `strata` or have "strata" in their name.

    strata models search                    every match that holds .strata or .gguf files, most downloaded first
    strata models search qwen4              only those whose name also has "qwen4"
    strata models search --official         only the repositories of Strata's own account (strata-engine)
    strata models search --all              also the matches that hold no model file Strata reads
    strata models search --output json      one JSON object

It only lists. Nothing is downloaded, installed or written, and nothing about this computer or its user is sent: two plain requests to the public
model list (a mirror named in the environment is used, as for every other Hugging Face read). A repository that is not Strata's own is somebody else's upload:
Strata has no pinned size or SHA-256 for its files and has not checked them. `strata scan FOLDER` says what downloaded files are.

Exit codes: 0 listed (also when nothing matched), 2 usage, 5 the list could not be read.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

HF_DEFAULT = "https://huggingface.co"
WORD = "strata"                              # the tag, and the part of a name
OFFICIAL_OWNER = "strata-engine"             # the account of Strata's own model repositories (terminal/data/*-sources.json)
DEFAULT_LIMIT = 30
MAX_LIMIT = 100                              # one page of the model list
MAX_PAGES = 10                               # pages followed per read (1,000 repositories): past that the list says it may be incomplete
MAX_ANSWER_BYTES = 16 * 1024 * 1024
CONNECT_LIMITS = (12.0,)                     # one try: a list a person asked for, not a download
WHAT = "the list of Strata models on Hugging Face"

_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_LICENSE = re.compile(r"license:([a-z0-9][a-z0-9._+-]{0,39})")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


class SearchError(RuntimeError):
    """The list could not be read (no connection, an HTTP error, an answer that is not the model list)."""


def endpoint(endpoint: str | None = None) -> str:
    """The Hugging Face host: a mirror named in the environment, read as setup reads it (chosen on purpose), else the default.  The read is the
    line strata_control/drafting.py and pictures.py use, word for word: the runtime's model-host check (test_setup_model_pins) knows it."""
    base = (endpoint if endpoint is not None else (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/") or HF_DEFAULT)
    return base.strip().rstrip("/") or HF_DEFAULT


#: the fields of each repository the list is asked for: those `full=true` gives that a row uses, and `gguf` (the architecture of its GGUF files)
EXPAND = ("siblings", "downloads", "likes", "lastModified", "tags", "gated", "gguf")
_ARCH = re.compile(r"[a-z0-9_]{1,40}")


def urls(base: str, words=(), official: bool = False, page: int = MAX_LIMIT, expand: bool = True) -> tuple[str, str]:
    """The two reads: the repositories tagged `strata`, and those with "strata" in the name.  The filters the model list itself takes are sent
    with them, so a match is not lost behind more downloaded repositories: --official as the author, and for the tag read the longest of the
    words as the name search.  The name read already searches for "strata", so its other words are checked here, on every page it returns."""
    common = {"sort": "downloads", "direction": "-1", "limit": str(page)}
    if not expand:
        common["full"] = "true"
    if official:
        common["author"] = OFFICIAL_OWNER
    tagged = {"filter": WORD, **common}
    longest = max((w for w in words if w), key=len, default="")
    if longest:
        tagged["search"] = longest
    more = "".join("&" + urllib.parse.urlencode({"expand[]": e}) for e in EXPAND) if expand else ""
    return (f"{base}/api/models?" + urllib.parse.urlencode(tagged) + more,
            f"{base}/api/models?" + urllib.parse.urlencode({"search": WORD, **common}) + more)


_NEXT = re.compile(r'<([^<>\s]+)>\s*;\s*rel="?next"?', re.IGNORECASE)


def next_page(link: str | None, base: str) -> str | None:
    """The next page from a Link header, only on the host that answered (a link to anywhere else is not followed)."""
    m = _NEXT.search(link or "")
    if not m:
        return None
    url, home = urllib.parse.urlsplit(m.group(1)), urllib.parse.urlsplit(base)
    return m.group(1) if (url.scheme, url.netloc.lower()) == (home.scheme, home.netloc.lower()) else None


def _read(url: str, open_fn) -> tuple[list, str | None]:
    """One page of a model list and its Link header. SearchError when it cannot be read or is not a list."""
    from strata_control import netpolicy
    doc, link = _read_any(url, open_fn)
    if not isinstance(doc, list):
        raise SearchError(f"{netpolicy.host_of(url)} did not answer with a model list, so {WHAT} could not be read.")
    return doc, link


def _read_any(url: str, open_fn) -> tuple[object, str | None]:
    """One JSON answer of the Hugging Face API and its Link header. SearchError when it cannot be read or is not JSON."""
    from strata_control import netpolicy
    request = urllib.request.Request(url, headers={"User-Agent": "strata", "Accept": "application/json"})
    try:
        with netpolicy.open_url(open_fn or netpolicy.urlopen, request, limits=CONNECT_LIMITS) as answer:
            raw = answer.read(MAX_ANSWER_BYTES + 1)
            headers = getattr(answer, "headers", None)
            link = headers.get("Link") if headers is not None else None
    except netpolicy.NetFailure as exc:
        raise SearchError(str(exc)) from None
    except urllib.error.HTTPError as exc:
        raise SearchError(f"{netpolicy.host_of(url)} answered with HTTP {exc.code}, so {WHAT} could not be read.") from None
    except OSError as exc:
        raise SearchError(f"{WHAT} could not be read: {exc}") from None
    if len(raw) > MAX_ANSWER_BYTES:
        raise SearchError(f"{netpolicy.host_of(url)} sent more than {MAX_ANSWER_BYTES // (1024 * 1024)} MB, so {WHAT} was not read.")
    try:
        return json.loads(raw.decode("utf-8")), link
    except (UnicodeDecodeError, ValueError):
        raise SearchError(f"{netpolicy.host_of(url)} did not answer with JSON, so {WHAT} could not be read.") from None


def read_all(url: str, base: str, open_fn, max_pages: int = MAX_PAGES):
    """Every entry of one read, page after page.  Also True when the last page still named a next one (the read stopped at max_pages)."""
    entries: list = []
    for _ in range(max_pages):
        doc, link = _read(url, open_fn)
        entries += doc
        if not doc or not _NEXT.search(link or ""):
            return entries, False
        url = next_page(link, base)
        if url is None:                     # a next page on another host: not followed, so the list may be incomplete
            return entries, True
    return entries, True


def _count(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def row(entry, base: str = HF_DEFAULT) -> dict | None:
    """One repository of the model list as a row, or None when it is not a match (or not a well-formed entry). Every string that is
    shown comes through a strict pattern, so a repository cannot put control characters or a made-up line on the screen."""
    if not isinstance(entry, dict):
        return None
    repo = entry.get("id") or entry.get("modelId")
    if not isinstance(repo, str) or not _REPO.fullmatch(repo):
        return None
    tags = [t for t in (entry.get("tags") or []) if isinstance(t, str)] if isinstance(entry.get("tags"), list) else []
    by_tag = any(t.lower() == WORD for t in tags)
    by_name = WORD in repo.lower()
    if not (by_tag or by_name):
        return None
    licence = next((m.group(1) for m in (_LICENSE.fullmatch(t) for t in tags) if m), None)
    siblings = entry.get("siblings")
    names = None
    if isinstance(siblings, list):
        names = [s["rfilename"].lower() for s in siblings if isinstance(s, dict) and isinstance(s.get("rfilename"), str)]
    gguf = entry.get("gguf") if isinstance(entry.get("gguf"), dict) else {}
    arch = gguf.get("architecture").strip().lower() if isinstance(gguf.get("architecture"), str) else ""
    arch = arch if _ARCH.fullmatch(arch) else None
    modified = entry.get("lastModified")
    date = _DATE.match(modified) if isinstance(modified, str) else None
    return {
        "repo": repo,
        "url": f"{base}/{repo}",
        "official": repo.split("/", 1)[0] == OFFICIAL_OWNER,
        "matched": [w for w, hit in (("tag", by_tag), ("name", by_name)) if hit],
        "strata_files": None if names is None else sum(n.endswith(".strata") for n in names),
        "gguf_files": None if names is None else sum(n.endswith(".gguf") for n in names),
        "downloads": _count(entry.get("downloads")),
        "likes": _count(entry.get("likes")),
        "license": licence,
        "last_modified": date.group(0) if date else None,
        "gated": bool(entry.get("gated")),
        "architecture": arch,
        "runs": None if arch is None else arch in _runnable(),
    }


def _runnable() -> frozenset:
    """The architectures Strata runs: the list `Use local model files` checks a GGUF against (models.IMPORT_ARCHS)."""
    from strata_control.models import IMPORT_ARCHS
    return IMPORT_ARCHS


def has_model_files(r: dict) -> bool:
    """False only when the file list was given and names no .strata and no .gguf file (an answer without a file list hides nothing)."""
    return r["strata_files"] is None or bool(r["strata_files"] or r["gguf_files"])


def search(words=(), *, limit: int = DEFAULT_LIMIT, official: bool = False, show_all: bool = False, mirror: str | None = None, open_fn=None,
           max_pages: int = MAX_PAGES) -> dict:
    """The matches as a dict (the JSON of --output json). SearchError when the list could not be read; ValueError for a bad limit."""
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"--limit is a number from 1 to {MAX_LIMIT}")
    from strata_control import acquisition
    acquisition.require(WHAT, "strata models search")
    base = endpoint(mirror)
    wanted = [w.strip().lower() for w in words if w.strip()]
    rows: dict[str, dict] = {}
    incomplete = False
    pair = urls(base, wanted, official)
    try:
        first = read_all(pair[0], base, open_fn, max_pages)
    except SearchError as exc:
        if "HTTP 400" not in str(exc):
            raise
        pair = urls(base, wanted, official, expand=False)     # a mirror that does not take `expand`: the list without architectures
        first = None
    for i, url in enumerate(pair):
        entries, cut = first if (i == 0 and first is not None) else read_all(url, base, open_fn, max_pages)
        incomplete = incomplete or cut
        for entry in entries:
            r = row(entry, base)
            if r is not None:
                rows.setdefault(r["repo"].lower(), r)
    found = [r for r in rows.values() if all(w in r["repo"].lower() for w in wanted)]
    if official:
        found = [r for r in found if r["official"]]
    hidden = other = 0
    if not show_all:
        kept = [r for r in found if has_model_files(r)]
        hidden = len(found) - len(kept)
        runs = [r for r in kept if r["runs"] is not False]
        other = len(kept) - len(runs)
        found = runs
    found.sort(key=lambda r: (not r["official"], -r["downloads"], r["repo"].lower()))
    return {"source": base, "query": {"words": wanted, "official": official, "all": show_all, "limit": limit},
            "repositories": found[:limit], "repository_count": len(found[:limit]), "more": max(0, len(found) - limit),
            "hidden_without_model_files": hidden, "hidden_not_runnable": other, "complete": not incomplete, "downloaded": False,
            "note": "A list only. A repository that is not official is not checked by Strata."}


def _files(r: dict) -> str:
    if r["strata_files"] is None:
        return "files not listed"
    parts = [f"{n} {ext}" for n, ext in ((r["strata_files"], ".strata"), (r["gguf_files"], ".gguf")) if n]
    return ", ".join(parts) or "no .strata or .gguf file"


def words(result: dict) -> str:
    rows = result["repositories"]
    q = result["query"]
    asked = (" with " + " and ".join(f'"{w}"' for w in q["words"]) + " in the name") if q["words"] else ""
    if not rows and not result.get("complete", True):
        out = [f'No match{asked} in the first {MAX_PAGES * MAX_LIMIT:,} repositories of each list: there may be more further down. Add a word '
               "that narrows the list."]
    elif not rows:
        out = [f'No model repository on Hugging Face has the tag "{WORD}" or "{WORD}" in its name{asked}'
               + (" under Strata's own account." if q["official"] else ".")]
    else:
        out = [f'Model repositories on Hugging Face with the tag "{WORD}" or "{WORD}" in the name{asked}: {len(rows)}', ""]
        width = max(len(r["repo"]) for r in rows)
        for r in rows:
            bits = ["official " if r["official"] else "community", _files(r), f"{r['downloads']:,} downloads"]
            bits += [r["license"]] if r["license"] else []
            bits += [f"updated {r['last_modified']}"] if r["last_modified"] else []
            bits += ["access on request"] if r["gated"] else []
            out.append(f"{r['repo']:<{width}}  " + "  ".join(bits))
            out.append(f"  {r['url']}")
    out.append("")
    if result["more"]:
        out.append(f"{result['more']} more: use --limit (up to {MAX_LIMIT}) or add a word.")
    if rows and not result.get("complete", True):
        out.append(f"Only the first {MAX_PAGES * MAX_LIMIT:,} repositories of each list were read: a less downloaded match may be missing.")
    if result["hidden_without_model_files"]:
        out.append(f"{result['hidden_without_model_files']} more have no .strata or .gguf file: --all shows them.")
    if result.get("hidden_not_runnable"):
        out.append(f"{result['hidden_not_runnable']} more hold a kind of model Strata does not run: --all shows them.")
    out.append("Nothing was downloaded. Official models are set up with `strata launch`.")
    if any(not r["official"] for r in rows):
        out.append("A community repository is somebody else's upload: Strata has not checked its files. Download them yourself, then "
                   "`strata scan FOLDER` says what they are and `strata launch --model-path FOLDER` serves files Strata can run.")
    return "\n".join(out)
