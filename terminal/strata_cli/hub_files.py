"""The sizes of one Hugging Face model repository, and the download of one of them (`strata models files REPO`, `strata downloads add-hub REPO`).

    strata models files someone/Model-GGUF                  the sizes: each .gguf build (split parts together) and each .strata file, with its download size
    strata models files someone/Model-GGUF --output json
    strata downloads add-hub someone/Model-GGUF --revision SHA --choice ID [--dest FOLDER]   queue that size in the background downloads

The list is read at one commit of the repository (its `sha`), and a download names that commit: the files cannot change between the list and the
download. Every file of a size has the SHA-256 and the size Hugging Face publishes for it (its LFS pointer); the downloader checks both after the file
arrives and deletes a file that differs, as for Strata's own files. A size with a file that has no published SHA-256 is listed but not offered.
That check says the file is the one the repository holds, not that the file is good: a community repository is somebody else's upload.

A repository that needs an access request on Hugging Face (gated) or is Strata's own (strata-engine, installed from the model list with all its
parts) is listed without download choices, with the reason. Nothing is downloaded by `models files`.
"""

from __future__ import annotations

import os
import re
import shutil
import urllib.parse
from pathlib import Path, PurePosixPath

from strata_cli import models_search as MS

_SHA = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,159}")
_SHARD = re.compile(r"^(?P<base>.+)-(?P<i>\d{5})-of-(?P<n>\d{5})\.gguf$", re.IGNORECASE)
_QUANT = re.compile(r"(?i)(?<![A-Za-z0-9])((?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_K(?:_(?:XL|S|M|L))?|Q[4-8]_[01]|TQ[12]_0|MXFP4|BF16|F16|F32))(?![A-Za-z0-9])")
MAX_FILES = 20000                       # entries of one repository read (the tree is paged)
SPACE_MARGIN = 1 << 30                  # free space kept beyond the download (1 GiB)
OWN = "own"                             # the reasons a repository has no choices
GATED = "gated"
LAYOUT = "layout"
LAYOUT_WORDS = ("This model is made of more than .gguf and .strata files ({}): Strata cannot tell which of them a size needs, "
                "so it does not download it from here.")
HEADER_BYTES = 1 << 20                  # the first bytes of a .gguf read to learn its architecture (general.architecture is among its first keys)
MAX_HEADERS = 24                        # sizes whose header is read per listing; more are listed as not checked
FOREIGN_BYTES = 100_000_000             # a file this large that is not .gguf/.strata is part of the model, not a picture of the model card


class HubError(RuntimeError):
    """The repository could not be read, or a download could not be queued. The message is for the person."""


def check_repo(repo: str) -> str:
    if not isinstance(repo, str) or not MS._REPO.fullmatch(repo):
        raise HubError("That is not a Hugging Face repository name (owner/name).")
    return repo


def safe_path(path: object) -> str | None:
    """A file path of the repository that may become a path on this computer: plain parts, no "..", no drive, no backslash. None otherwise."""
    if not isinstance(path, str) or not path or len(path) > 400 or "\\" in path or "|" in path:
        return None
    parts = PurePosixPath(path).parts
    if not parts or any(p in (".", "..") or not _PART.fullmatch(p) for p in parts):
        return None
    return "/".join(parts)


def quant_of(name: str) -> str | None:
    found = _QUANT.findall(name)
    return found[-1].upper() if found else None


def _file(entry) -> dict | None:
    """One model file of the tree: {path, name, bytes, sha256}. None for anything else (a folder, a small file, an unsafe path)."""
    if not isinstance(entry, dict) or entry.get("type") != "file":
        return None
    path = safe_path(entry.get("path"))
    if path is None or not path.lower().endswith((".gguf", ".strata")):
        return None
    lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
    size = lfs.get("size", entry.get("size"))
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        return None
    sha = lfs.get("oid") if isinstance(lfs.get("oid"), str) and _SHA256.fullmatch(lfs.get("oid")) else None
    return {"path": path, "name": PurePosixPath(path).name, "bytes": size, "sha256": sha}


def role_of(name: str) -> str:
    """What a file of the repository is, by its name, with the rules `strata scan` uses when a file's content does not decide (model_scan.role_from_content):
    "picture" (mmproj, a .strata Vision shard), "ple" (the per-layer embeddings table a Qwen4-family model reads beside it), "mtp" (a draft layer),
    else "model".  Only "model" files are sizes; the scan still checks every file by its content before it is used."""
    low = name.lower()
    words = set(re.split(r"[-_.]", low))
    if low.startswith("mmproj") or "mmproj" in words or (low.endswith(".strata") and "vision" in words):
        return "picture"
    if "ple" in words:
        return "ple"
    if "mtp" in words:
        return "mtp"
    return "model"


def _groups(files: list[dict]) -> list[dict]:
    """The files as downloads: a split .gguf (NAME-00001-of-00003.gguf ...) is one group, any other file a group of its own.  Each says whether it can be
    downloaded: every part there, and a published SHA-256 for each."""
    groups: dict[str, dict] = {}
    for f in files:
        m = _SHARD.match(f["path"])
        key = m.group("base") if m else f["path"]
        g = groups.setdefault(key.lower(), {"id": key, "files": [], "parts": int(m.group("n")) if m else 1})
        g["files"].append(f)
    out = []
    for g in groups.values():
        g["files"].sort(key=lambda f: f["path"])
        name = PurePosixPath(g["id"]).name
        missing = g["parts"] - len(g["files"])
        unchecked = [f["name"] for f in g["files"] if not f["sha256"]]
        kind = "strata" if g["files"][0]["name"].lower().endswith(".strata") else "gguf"
        role = role_of(name)
        g["files"] = [{**f, "role": role} for f in g["files"]]
        out.append({"id": g["id"], "title": quant_of(name) or name, "name": name, "kind": kind, "parts": g["parts"], "files": g["files"],
                    "bytes": sum(f["bytes"] for f in g["files"]), "role": role,
                    "offered": not missing and not unchecked,
                    "why_not": (f"{missing} of its {g['parts']} parts are not in the repository" if missing else
                                "Hugging Face publishes no SHA-256 for " + ", ".join(unchecked) if unchecked else None),
                    # The same reason as a word, for the app to say in the reader's language.
                    "why": "parts" if missing else "hash" if unchecked else None, "missing": missing})
    return out


def choices(entries) -> tuple[list[dict], list[dict], list[dict]]:
    """The sizes a person can pick from the tree's entries, smallest first; the picture readers; and the draft layers.

    Only a model file is a size.  When the repository has a per-layer embeddings (PLE) table, the model cannot start without one, so every size takes
    one with it (`with`): the smallest that can be downloaded, as the tables are interchangeable (Strata's own default is its smaller Q4 table).  A
    picture reader or a draft layer is listed apart and not downloaded with the model (so is a Loop adapter: `loops`).  A size with a missing part,
    or a file without a published SHA-256, is kept with `offered: false` and the reason."""
    groups = _groups([f for f in (_file(e) for e in entries) if f is not None])
    tables = sorted((g for g in groups if g["role"] == "ple"), key=lambda g: (not g["offered"], g["bytes"], g["id"].lower()))
    table = tables[0] if tables else None
    out = []
    for g in groups:
        if g["role"] != "model":
            continue
        size = {k: v for k, v in g.items() if k != "role"}
        size["with"] = []
        if table is not None:
            size["with"] = [{"id": table["id"], "name": table["name"], "role": "ple", "bytes": table["bytes"], "parts": table["parts"]}]
            size["files"] = g["files"] + table["files"]
            size["bytes"] = g["bytes"] + table["bytes"]
            if size["offered"] and not table["offered"]:
                size.update(offered=False, why_not=f"its per-layer embeddings file {table['name']}: {table['why_not']}", why=table["why"], missing=table["missing"])
        out.append(size)
    out.sort(key=lambda c: (not c["offered"], c["bytes"], c["id"].lower()))
    side = lambda role: [{"name": f["name"], "bytes": f["bytes"]} for g in groups if g["role"] == role for f in g["files"]]
    return out, side("picture"), side("mtp")


def _loop(entry) -> dict | None:
    """The Loop adapter of a Qwen4-family model, when an entry of the tree is one: {name, bytes}.  None for anything else.

    It is the one file of the family that is neither .gguf nor .strata (Qwen4-35B-A3B-Loop.safetensors, 147 MB), and it is optional: the model starts
    without it, and Strata reads it only when Loop is on.  It is told by its name, as the other companions are here: a .safetensors file with Loop as
    a word of its name (`strata scan` calls any .safetensors file with "loop" in its name a Loop file, model_scan.role_from_content; this is stricter).
    A file inside a `pack/` folder belongs to the pack."""
    if not isinstance(entry, dict) or entry.get("type") != "file":
        return None
    path = safe_path(entry.get("path"))
    if path is None or PurePosixPath(path).parts[0].lower() == "pack":
        return None
    name = PurePosixPath(path).name
    if not name.lower().endswith(".safetensors") or "loop" not in re.split(r"[-_.]", name.lower()):
        return None
    lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
    size = lfs.get("size", entry.get("size"))
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        return None
    return {"name": name, "bytes": size}


def loops(entries) -> list[dict]:
    """The Loop adapters of the repository ({name, bytes}): listed apart, as a draft layer is, and not downloaded with a size."""
    return [f for f in (_loop(e) for e in entries) if f is not None]


def foreign(entries) -> list[str]:
    """The files that say the model is not a set of .gguf/.strata files, one per size: a `pack/` folder (an NVFP4 Strata pack: experts.bin,
    dense.bin, index.txt, its tokenizer, beside a dense GGUF, the PLE table and the token embedding) or any other large file (.bin, .safetensors ...).
    Such a model needs files this list cannot pair with a size, so none is offered: a part of it would download and not start.
    A Loop adapter (`_loop`) is not such a file: the model starts without it, so it is listed apart and the sizes stay offered."""
    out = []
    for e in entries:
        if not isinstance(e, dict) or e.get("type") != "file" or not isinstance(e.get("path"), str):
            continue
        path = e["path"]
        if path.lower().endswith((".gguf", ".strata")):
            continue
        lfs = e.get("lfs") if isinstance(e.get("lfs"), dict) else {}
        size = lfs.get("size", e.get("size"))
        big = isinstance(size, int) and not isinstance(size, bool) and size >= FOREIGN_BYTES
        if (big and _loop(e) is None) or PurePosixPath(path).parts[0].lower() == "pack":
            out.append(path)
    return sorted(out, key=lambda p: (not p.lower().startswith("pack/"), p.lower()))


_GGUF_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def arch_of(head: bytes) -> str | None:
    """`general.architecture` from the first bytes of a GGUF file, or None when they are not a GGUF header or end before the key."""
    import struct
    if len(head) < 24 or head[:4] != b"GGUF":
        return None
    pos, end = 24, len(head)
    n_kv = struct.unpack_from("<Q", head, 16)[0]

    def string(at):
        if at + 8 > end:
            raise IndexError
        n = struct.unpack_from("<Q", head, at)[0]
        if at + 8 + n > end:
            raise IndexError
        return head[at + 8:at + 8 + n], at + 8 + n

    def skip(kind, at):
        if kind in _GGUF_FIXED:
            return at + _GGUF_FIXED[kind]
        if kind == 8:
            return string(at)[1]
        if kind == 9:
            if at + 12 > end:
                raise IndexError
            inner, count = struct.unpack_from("<IQ", head, at)
            at += 12
            if inner in _GGUF_FIXED:
                return at + _GGUF_FIXED[inner] * count
            for _ in range(count):
                at = skip(inner, at)
                if at > end:
                    raise IndexError
            return at
        raise ValueError(kind)
    try:
        for _ in range(min(n_kv, 100_000)):
            key, pos = string(pos)
            if pos + 4 > end:
                return None
            kind = struct.unpack_from("<I", head, pos)[0]
            pos += 4
            if key == b"general.architecture" and kind == 8:
                value, _ = string(pos)
                return value.decode("utf-8", "replace").strip().lower() or None
            pos = skip(kind, pos)
            if pos > end:
                return None
    except (IndexError, ValueError):
        return None
    return None


def _head(url: str, open_fn) -> bytes | None:
    """The first HEADER_BYTES of a file of the repository (a Range read; a server that sends the whole file is read no further). None when it cannot be read."""
    from strata_control import netpolicy
    request = urllib.request.Request(url, headers={"User-Agent": "strata", "Range": f"bytes=0-{HEADER_BYTES - 1}"})
    try:
        with netpolicy.open_url(open_fn or netpolicy.urlopen, request, limits=MS.CONNECT_LIMITS) as answer:
            return answer.read(HEADER_BYTES)
    except (netpolicy.NetFailure, OSError, ValueError):
        return None


def check_runs(sizes: list[dict], base: str, repo: str, sha: str, open_fn) -> None:
    """Whether Strata runs each size: its architecture, read from the header of its first .gguf file, against the ones a local file may have
    (models.IMPORT_ARCHS, the rule `Use local model files` applies). A .strata file is Strata's own format. A size Strata does not run, or whose
    header could not be read, is not offered. This says the kind of model, not that every tensor of it loads: the scan checks that after the download."""
    from strata_control.models import IMPORT_ARCHS
    read = 0
    for c in sizes:
        c.setdefault("architecture", None)
        if c["kind"] == "strata":
            c["runs"] = True
            continue
        if read >= MAX_HEADERS:
            c["runs"] = None
        else:
            read += 1
            head = _head(f"{base}/{repo}/resolve/{sha}/{urllib.parse.quote(c['files'][0]['path'])}", open_fn)
            c["architecture"] = arch_of(head) if head else None
            c["runs"] = None if c["architecture"] is None else c["architecture"] in IMPORT_ARCHS
        if c["runs"] is not True and c["offered"]:
            c.update(offered=False, why="arch" if c["runs"] is False else "unread", missing=0,
                     why_not=(f"Strata does not run {c['architecture']} models" if c["runs"] is False else "its header could not be read, so Strata cannot tell what model it is"))


def _get(url: str, open_fn):
    doc, _link = MS._read_any(url, open_fn)
    return doc


def files(repo: str, *, revision: str | None = None, mirror: str | None = None, open_fn=None) -> dict:
    """The sizes of `repo` at `revision` (default: its current commit). HubError when it cannot be read."""
    from strata_control import acquisition
    repo = check_repo(repo)
    acquisition.require("the file list of a Hugging Face repository", "strata models files")
    base = MS.endpoint(mirror)
    try:
        info = _get(f"{base}/api/models/{urllib.parse.quote(repo, safe='/')}", open_fn)
    except MS.SearchError as exc:
        raise HubError(str(exc)) from None
    if not isinstance(info, dict):
        raise HubError(f"Hugging Face did not describe {repo}.")
    sha = revision or info.get("sha")
    if not isinstance(sha, str) or not _SHA.fullmatch(sha):
        raise HubError(f"{repo} has no commit to download from.")
    gated = bool(info.get("gated"))
    tree_url = f"{base}/api/models/{urllib.parse.quote(repo, safe='/')}/tree/{sha}?recursive=true"
    try:
        entries, cut = MS.read_all(tree_url, base, open_fn, max_pages=MAX_FILES // 1000 or 1)
    except MS.SearchError as exc:
        raise HubError(str(exc)) from None
    sizes, readers, drafts = choices(entries)
    official = repo.split("/", 1)[0] == MS.OFFICIAL_OWNER
    others = foreign(entries)
    reason = OWN if official else GATED if gated else LAYOUT if others else None
    if reason is None:
        check_runs(sizes, base, repo, sha, open_fn)
        sizes.sort(key=lambda c: (not c["offered"], c["bytes"], c["id"].lower()))
    if reason:
        for c in sizes:
            c["offered"] = False
    tags = [t for t in (info.get("tags") or []) if isinstance(t, str)] if isinstance(info.get("tags"), list) else []
    licence = next((m.group(1) for m in (MS._LICENSE.fullmatch(t) for t in tags) if m), None)
    return {"repo": repo, "url": f"{base}/{repo}", "revision": sha, "official": official, "gated": gated, "license": licence,
            "no_download": reason, "other_files": others[:5], "sizes": sizes, "picture_readers": readers, "draft_layers": drafts, "loop_files": loops(entries),
            "complete": not cut, "downloaded": False}


def folder_for(dest: Path, repo: str) -> Path:
    """Where a repository's files go: <dest>/<owner>--<name> (its own folder, so two repositories never mix)."""
    return Path(dest) / repo.replace("/", "--")


def _free(path: Path) -> int | None:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def plan(repo: str, revision: str, choice: str, dest: str | os.PathLike, *, mirror: str | None = None, open_fn=None) -> dict:
    """The download of one size: the files with where they go, their size and SHA-256, read again from the repository at `revision` (nothing the caller
    says about sizes or hashes is used). HubError for a size that is not offered or a folder without room."""
    if not isinstance(revision, str) or not _SHA.fullmatch(revision):
        raise HubError("A download names the commit it was listed at (40 hexadecimal characters).")
    if not dest or not Path(dest).is_absolute():
        raise HubError("Choose the full path of the folder the model goes in.")
    listing = files(repo, revision=revision, mirror=mirror, open_fn=open_fn)
    pick = next((c for c in listing["sizes"] if c["id"] == choice), None)
    if pick is None:
        raise HubError(f"{repo} has no size {choice!r} at that commit.")
    if listing["no_download"] == OWN:
        raise HubError("This is one of Strata's own models: choose it in the model list, where Strata downloads every part it needs.")
    if listing["no_download"] == GATED:
        raise HubError("This repository needs an access request on Hugging Face, so Strata cannot download it.")
    if listing["no_download"] == LAYOUT:
        raise HubError(LAYOUT_WORDS.format(", ".join(listing["other_files"][:3])))
    if not pick["offered"]:
        raise HubError(f"{pick['title']} cannot be downloaded: {pick['why_not']}.")
    home = folder_for(Path(dest), listing["repo"])
    out = [{"name": f["name"], "to": str(home / Path(*PurePosixPath(f["path"]).parts)), "bytes": f["bytes"], "sha256": f["sha256"],
            "key": f"hub|{listing['repo']}|{revision}|{f['path']}", "role": f["role"]} for f in pick["files"]]
    room = _free(home)
    if room is not None and room < pick["bytes"] + SPACE_MARGIN:
        raise HubError(f"There is not enough free space in {dest}: {pick['bytes'] / 1e9:.1f} GB are needed and {room / 1e9:.1f} GB are free.")
    return {"title": f"{listing['repo']} · {pick['title']}", "files": out, "bytes": pick["bytes"], "folder": str(home), "first": out[0]["to"],
            "repo": listing["repo"], "revision": revision, "choice": pick["id"]}


def url_of(key: str, mirror: str | None = None) -> str | None:
    """The address of a file queued by `plan` (its key "hub|owner/name|commit|path"), on the Hugging Face host (or the mirror the environment names). None for any other key."""
    parts = str(key or "").split("|")
    if len(parts) != 4 or parts[0] != "hub" or not MS._REPO.fullmatch(parts[1]) or not _SHA.fullmatch(parts[2]) or safe_path(parts[3]) != parts[3]:
        return None
    return f"{MS.endpoint(mirror)}/{parts[1]}/resolve/{parts[2]}/{urllib.parse.quote(parts[3])}"


def gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.0f} MB"


def words(result: dict) -> str:
    out = [f"{result['repo']} at {result['revision'][:12]}" + (f"  {result['license']}" if result["license"] else ""), ""]
    if result["no_download"] == OWN:
        out.append("One of Strata's own models: choose it in the model list (strata launch), where every part it needs is downloaded.")
    elif result["no_download"] == GATED:
        out.append("This repository needs an access request on Hugging Face: Strata cannot download it.")
    elif result["no_download"] == LAYOUT:
        out.append(LAYOUT_WORDS.format(", ".join(result["other_files"][:3])))
    if not result["sizes"]:
        out.append("No .gguf or .strata model file is in this repository.")
    for c in result["sizes"]:
        parts = f"{c['parts']} parts" if c["parts"] > 1 else c["name"]
        parts += "".join(f" + {w['name']}" for w in c.get("with", []))
        out.append(f"{c['title']:<14} {gb(c['bytes']):>9}  {parts}" + ("" if c["offered"] or result["no_download"] else f"  (not offered: {c['why_not']})"))
        out.append(f"  --choice {c['id']}")
    if result["picture_readers"]:
        out.append("")
        out.append("Picture readers (not downloaded with a size): " + ", ".join(f["name"] for f in result["picture_readers"]))
    if result.get("draft_layers"):
        out.append("Draft layers (not downloaded with a size): " + ", ".join(f["name"] for f in result["draft_layers"]))
    if result.get("loop_files"):
        out.append("Loop files (not downloaded with a size): " + ", ".join(f["name"] for f in result["loop_files"]))
    if not result["complete"]:
        out.append("")
        out.append("The repository has more files than were read: some sizes may be missing.")
    if any(c["offered"] for c in result["sizes"]):
        out.append("")
        out.append(f"Download one: strata downloads add-hub {result['repo']} --revision {result['revision']} --choice ID --dest FOLDER")
    return "\n".join(out)
