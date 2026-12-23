"""MCP server for a code folder: list_dir, find_files, grep, read_file, read_image, git, edit_file, write_file,
run_command.

Usage: code.py [root] [--read-only DIR ...] [--images-only DIR ...] [--undo-dir DIR] [--scratch DIR]
(default root ~/code). The
file tools can't reach outside root and the read-only folders, and only write inside root. In images-only
folders (e.g. ~/Desktop, for screenshots, which also holds personal documents) they see only images.
run_command can do anything the user can, so its approval is the real safeguard. Every write is shown to the
user as a diff, and every command as text, for approval (MCP elicitation); a client that can't ask can't
change anything. Questions about destructive-looking commands start with ⚠ so auto-approving clients still
ask. With --undo-dir, each write first saves what it replaces there (ollama-web's /undo puts it back). With
--scratch (a folder under root), the model keeps its temporary files there instead of in a project; files
there older than SCRATCH_DAYS are deleted when the server starts. The
first tool used in a folder also returns its instruction file (OLLAMA.md, AGENTS.md or CLAUDE.md; see
instructions.py), and ollama-web drops the ones a chat already has.
"""

import argparse
import asyncio
import atexit
import contextlib
import difflib
import fcntl
import fnmatch
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from documents import doc_text, is_binary_document, is_bundle
import instructions
from images import find_file, is_image, is_picture, load_image, parse_region
from mcp.server.mcpserver import Context, Elicit, ElicitationResult, Image, MCPServer, Resolve
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field


def _true_case(p, start=None):
    """p (absolute, symlinks resolved) with each part after start named as on disk. macOS disks ignore case (and
    Unicode forms), so 'src/main.py' opens Src/Main.py; but git, grep's pathspecs and the instruction-file blocks
    compare names exactly, and found nothing for it."""
    out = start or Path(p.anchor)
    for part in p.parts[len(out.parts):]:
        try:
            names = os.listdir(out)
        except OSError:  # e.g. not there yet (a folder write_file creates), or no permission
            names = []
        if names and part not in names:
            key = unicodedata.normalize("NFC", part).casefold()
            same = [n for n in names if unicodedata.normalize("NFC", n).casefold() == key]
            part = same[0] if len(same) == 1 else part
        out = out / part
    return out


_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("root", nargs="?", default="~/code")
_ap.add_argument("--read-only", nargs="*", default=[])
_ap.add_argument("--images-only", nargs="*", default=[])
_ap.add_argument("--undo-dir")
_ap.add_argument("--scratch")
_opts, _ = _ap.parse_known_args()
_folder = lambda a: _true_case(Path(a).expanduser().resolve())
ROOT = _folder(_opts.root)
# Folders the file tools may read but never write, e.g. ~/Desktop for screenshots.
READ_ONLY = [p for p in map(_folder, _opts.read_only) if p.is_dir() and p != ROOT]
# Read-only folders where the file tools see only images and folders: no documents, no searching file contents.
IMAGES_ONLY = [p for p in map(_folder, _opts.images_only) if p.is_dir() and p != ROOT]
READ_ONLY = [p for p in READ_ONLY if p not in IMAGES_ONLY] + IMAGES_ONLY
UNDO_DIR = Path(_opts.undo_dir).expanduser() if _opts.undo_dir else None
SCRATCH = _folder(_opts.scratch) if _opts.scratch else None
if SCRATCH and ROOT not in SCRATCH.parents:
    SCRATCH = None  # the file tools must be able to read and write it
SCRATCH_DAYS = 7
MAX_UNDO = 50  # changes kept for /undo; older backups are deleted
TIME_BUDGET = 25  # seconds per search; searching all of a big monorepo takes ~17s
MAX_MATCHES = 100
MAX_FILES = 200
MAX_ENTRIES = 300
MAX_LINE_CHARS = 300
MAX_READ_LINES = 400
MAX_READ_LINE = 1000  # characters of one line read_file shows
MAX_READ_CHARS = 16000
READ_MARK = "→"  # read_file shows each line as its number, this, then the line
READ_NUMBER = re.compile(rf"^ *\d+{READ_MARK}")  # that start of a line, if a model copies it into old_text
MAX_DIFF_LINES = 150  # shown to the user when asking to approve a write
# Generated or vendored folders, skipped when searching outside git (git already skips untracked output).
SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", ".gradle", ".idea", ".mypy_cache",
    ".pytest_cache", ".tox", ".next", "build", "dist", "target",
}
# Never shown to the model: it can also reach the internet, so secrets could leak through a web request.
SECRET_FILES = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore", "id_rsa*", "id_ed25519*",
    "id_ecdsa*", ".netrc", ".npmrc", ".pypirc", ".git-credentials", "credentials.json",
)


def _pick_git():
    """Return (git, supports -P). Perl regex makes \\w and \\d work; some installs (old /usr/local git) lack it."""
    candidates = list(dict.fromkeys(filter(None, [shutil.which("git"), "/usr/bin/git", "/opt/homebrew/bin/git"])))
    for git in candidates:
        try:
            # --no-index rejects absolute paths ("outside the directory tree"), so probe from this file's folder.
            here = Path(__file__).resolve()
            probe = [git, "grep", "--no-index", "-q", "-P", "-e", r"\w", "--", here.name]
            if subprocess.run(probe, cwd=here.parent, capture_output=True, timeout=10).returncode == 0:
                return git, True
        except (OSError, subprocess.TimeoutExpired):
            continue
    return (candidates[0] if candidates else None), False


GIT, GIT_PCRE = _pick_git()


def _top_folders():
    try:
        return sorted(p.name for p in ROOT.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        return []


def _tilde(p):
    home = Path.home()
    return f"~/{p.relative_to(home)}" if home in p.parents else str(p)


SCRATCH_MARK = ".ollama-web-scratch"  # in a scratch folder this server made; only such a folder is cleaned


def _clean_scratch():
    """Create the scratch folder, and delete what in it is older than SCRATCH_DAYS (symlinks, not their targets).
    A folder that exists already must be empty or one this server made: never a project's files."""
    if not SCRATCH.exists():
        SCRATCH.mkdir(parents=True)
    if not (SCRATCH / SCRATCH_MARK).exists():
        if any(SCRATCH.iterdir()):
            raise OSError(f"{SCRATCH} isn't empty and isn't a scratch folder")
        (SCRATCH / SCRATCH_MARK).write_text("Temporary files of the code server; it deletes old ones.\n")
    cutoff = time.time() - SCRATCH_DAYS * 86400
    for top, dirs, files in os.walk(SCRATCH, topdown=False):
        for name in files + dirs:
            p = Path(top) / name
            if p == SCRATCH / SCRATCH_MARK:
                continue
            try:
                st = p.lstat()
                # ctime too: when it came here. tar, unzip and cp -p give a file its original, older mtime.
                if max(st.st_mtime, st.st_ctime) >= cutoff:
                    continue
                if p.is_dir() and not p.is_symlink():
                    p.rmdir()  # only once it's empty
                else:
                    p.unlink()
            except OSError:
                pass


if SCRATCH:
    try:
        _clean_scratch()
    except OSError as e:
        print(f"no scratch folder: {e}", file=sys.stderr)
        SCRATCH = None


_readable = [p for p in READ_ONLY if p not in IMAGES_ONLY]
_read_only_note = (
    (f" You can also read (never change) {', '.join(_tilde(p) for p in _readable)}: pass paths like "
     f"'{_tilde(_readable[0])}/file'." if _readable else "")
    + (f" In {', '.join(_tilde(p) for p in IMAGES_ONLY)} you can see only images: list_dir, find_files and "
       f"read_image, e.g. '{_tilde(IMAGES_ONLY[0])}/name.png'." if IMAGES_ONLY else "")
    + (" To find the newest files, e.g. the latest screenshot, use list_dir with newest_first." if READ_ONLY else "")
    + (f" Keep temporary files (test scripts and their output, screenshots, logs) in {SCRATCH.relative_to(ROOT)}/, "
       f"never in a project's folder; they are deleted after {SCRATCH_DAYS} days." if SCRATCH else "")
)

mcp = MCPServer(
    "code",
    instructions=(
        f"You can read files under {ROOT} with list_dir, find_files, grep, read_file (text and common documents) and "
        f"read_image (to look at pictures and screenshots); paths are relative to it. Searching all of it is "
        f"slow, so pass a project folder as path. Top-level folders: {', '.join(_top_folders())}.{_read_only_note} "
        f"Change files only when the user asks: read the file first, prefer edit_file with exact current text "
        f"(read_file shows each line as its number, →, then the line: copy only what follows the →), and use "
        f"write_file for new files. For git history use the git tool (status, log, diff, show, blame; "
        f"no approval needed). run_command runs other shell commands (tests, builds) in a folder under {ROOT}. "
        f"The user approves every change and command. Pass file names as you have them: names that differ only "
        f"in spacing, case or a missing extension still match (macOS screenshot names contain a special space), "
        f"so never copy or rename a file to read it. A tool result may end with a folder's instructions (its "
        f"OLLAMA.md, AGENTS.md or CLAUDE.md): follow them for work in that folder, except steps that need tools "
        f"you don't have."
    ),
    log_level="WARNING",
)

READS = ToolAnnotations(read_only_hint=True, open_world_hint=False)


def _root_of(p):
    """The allowed folder (ROOT or a read-only one) that contains p, or None."""
    return next((r for r in (ROOT, *READ_ONLY) if p == r or r in p.parents), None)


def _images_only(p):
    """Whether p is in an images-only folder (and not in the code root, should that be inside one)."""
    return _root_of(p) in IMAGES_ONLY


def _visible(p):
    """Whether the file tools may show or open p: in an images-only folder, only folders (not document bundles)
    and pictures (images and SVG drawings)."""
    return not _images_only(p) or (p.is_dir() and not is_bundle(p)) or is_picture(p)


def _rel(p):
    if p == ROOT:
        return "."
    return str(p.relative_to(ROOT)) if ROOT in p.parents else _tilde(p)


def _on_disk(path):
    """The absolute path for a path the model gave: symlinks followed (so they can't escape the folders), and each
    name spelled as on disk (_true_case)."""
    p = Path(os.path.expanduser(path or "."))
    p = (p if p.is_absolute() else ROOT / p).resolve()
    return _true_case(p, _root_of(p))


def _resolve(path):
    p = _on_disk(path)
    if not _root_of(p):
        allowed = ", ".join(_tilde(r) for r in (ROOT, *READ_ONLY))
        raise ToolError(f"{path}: outside the folders you can read ({allowed})")
    if not p.exists():
        # A name typed without macOS's special spaces (screenshots) or without its extension still matches.
        found = find_file(p)
        found = found and found.resolve()
        if not found or not _root_of(found):  # the match may be a symlink out of the allowed folders
            raise ToolError(f"{_rel(p)}: no such file or folder")
        p = found
    if not _visible(p):
        raise ToolError(f"{_rel(p)}: only images can be opened in {_tilde(_root_of(p))}")
    return p


def _is_secret(name):
    # macOS disks are case-insensitive (.ENV opens .env), so compare lowercased; the patterns are lowercase.
    return any(fnmatch.fnmatchcase(name.lower(), pattern) for pattern in SECRET_FILES)


def _inside(p):
    """Whether p, after following symlinks, is in an allowed folder; a symlink can point anywhere."""
    try:
        target = p.resolve()
        return _root_of(target) is not None and _visible(target)
    except OSError:
        return False


def _instructions(p):
    """The instruction files of p's folder and the folders above it in the code root, to add to a tool result."""
    if not (p == ROOT or ROOT in p.parents):
        return ""
    try:
        folder = p if p.is_dir() else p.parent
    except OSError:
        return ""
    allowed = lambda f: _root_of(f) is not None and not _images_only(f) and not _is_secret(f.name)
    return "".join("\n\n" + b for b in instructions.blocks(instructions.chain(folder, ROOT), allowed, skip=p))


def _repo_of(p):
    if not GIT:
        return None  # without git, repos are searched like any other folder
    top = _root_of(p)
    for d in [p, *p.parents]:
        if (d / ".git").exists():
            return d
        if d == top:
            return None
    return None


def _units(top, deadline):
    """Split a search into git repos (searched with git) and loose files outside any repo."""
    repo = _repo_of(top)
    if repo:
        yield repo, top
        return
    if top.is_file():
        yield None, top
        return
    for dirpath, dirnames, filenames in os.walk(top):
        if time.monotonic() > deadline:
            return
        here = Path(dirpath)
        # os.walk doesn't enter symlinked folders, but git would follow a symlinked repo anywhere.
        repos = [n for n in dirnames if GIT and (here / n / ".git").exists() and _inside(here / n)]
        for name in sorted(repos):
            yield here / name, here / name
        dirnames[:] = sorted(
            n for n in dirnames
            if n not in repos and n not in SKIP_DIRS and not n.startswith((".", "bazel-"))
        )
        for name in sorted(filenames):
            yield None, here / name


def _run_lines(cmd, limit, deadline):
    """Run cmd, returning up to limit output lines; stops it once there are enough or time is up."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    timer = threading.Timer(max(0.1, deadline - time.monotonic()), proc.kill)
    timer.start()
    lines = []
    try:
        for line in proc.stdout:
            lines.append(line.rstrip("\n"))
            if len(lines) >= limit:
                break
    finally:
        timer.cancel()
        proc.kill()
        err = proc.stderr.read()
        proc.wait()
    if not lines and proc.returncode not in (0, 1, -9) and err.strip():
        raise ToolError(err.strip().splitlines()[-1])
    return lines


def _git(*args):
    """A git command line that prints file names as they are: by default git quotes non-ASCII names
    ("caf\\303\\251.md"), which then match no pattern and can't be opened."""
    return [GIT, "-c", "core.quotePath=false", *args]


def _repo_files(repo, target, deadline):
    """Tracked and untracked-but-not-ignored files under target (177k in the biggest repo, still fast)."""
    spec = "." if target == repo else str(target.relative_to(repo))
    cmd = _git("-C", str(repo), "ls-files", "--cached", "--others", "--exclude-standard", "--", spec)
    return [repo / rel for rel in _run_lines(cmd, 10**7, deadline)]


def _grep_file(path, rx, limit):
    out = []
    if path.is_symlink() and (not _inside(path) or _is_secret(path.resolve().name)):  # read_file refuses these too
        return out
    try:
        if not path.is_file():  # a FIFO would block the search for good
            return out
        with open(path, "rb") as f:
            if b"\0" in f.read(8192):
                return out
        with open(path, errors="replace") as f:
            for n, text in enumerate(f, 1):
                if rx.search(text):
                    out.append(f"{_rel(path)}:{n}:{text.rstrip()[:MAX_LINE_CHARS]}")
                    if len(out) >= limit:
                        break
    except OSError:
        pass
    return out


def _braces(pattern):
    """Expand shell braces, which models use but fnmatch and git don't: '*.{py,md}' -> ['*.py', '*.md']."""
    m = re.search(r"\{([^{}]*,[^{}]*)\}", pattern)
    if not m:
        return [pattern]
    return [p for alt in m.group(1).split(",") for p in _braces(pattern[:m.start()] + alt + pattern[m.end():])]


def _pathspecs(repo, target, glob):
    spec = "." if target == repo else str(target.relative_to(repo))
    if glob and target.is_dir():
        # The folder's own name is literal: "app/[id]" is a folder, not "app/i" or "app/d"
        prefix = "" if spec == "." else re.sub(r"([*?\[])", r"[\1]", spec) + "/"
        return [f":(glob){prefix}**/{g}" for g in _braces(glob)]  # several pathspecs match any of them
    return [spec]


def _finish(lines, limit, deadline, what, skipped=()):
    notes = [f"not searched, git failed there: {s}" for s in skipped]
    if len(lines) >= limit:
        notes.append(f"showing the first {limit} {what}; narrow the search for more")
    if time.monotonic() > deadline:
        notes.append(f"search stopped after {TIME_BUDGET}s, so results may be incomplete; pass a narrower path")
    body = "\n".join(lines[:limit]) or f"No {what}."
    return body + "".join(f"\n[{n}]" for n in notes)


@mcp.tool(structured_output=False, annotations=READS)
def grep(
    pattern: Annotated[str, Field(description="Perl-style regular expression, e.g. 'def load_\\w+'")],
    path: Annotated[str, Field(description="Folder or file to search, relative to the code root")] = ".",
    glob: Annotated[str, Field(description="Only files whose name matches, e.g. '*.py'")] = "",
    ignore_case: bool = False,
) -> str:
    """Search file contents, like grep -rn. Returns 'path:line: text' per match."""
    top = _resolve(path)
    if _images_only(top):
        raise ToolError(f"{_rel(top)}: can't search file contents in {_tilde(_root_of(top))}, where only images "
                        f"can be opened; use list_dir or find_files")
    deadline = time.monotonic() + TIME_BUDGET
    try:
        rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as e:
        raise ToolError(f"bad pattern: {e}") from e
    globs = _braces(glob) if glob else []
    out, skipped = [], []
    for repo, target in _units(top, deadline):
        if repo and GIT_PCRE:  # git grep is far faster than reading files one by one
            # --untracked: also the files not committed yet (e.g. the one the model just wrote), as _repo_files
            cmd = _git("-C", str(repo), "grep", "--untracked", "-n", "-I", "--no-color", "-P",
                       *(["-i"] if ignore_case else []))
            cmd += ["-e", pattern, "--", *_pathspecs(repo, target, glob)]
            try:
                lines = _run_lines(cmd, MAX_MATCHES - len(out), deadline)
            except ToolError as e:  # one broken repo (e.g. a stale worktree) doesn't stop the whole search
                skipped.append(f"{_rel(repo)}: {e}")
                continue
            for line in lines:
                file, _, rest = line.partition(":")
                if not _is_secret(Path(file).name):
                    out.append(f"{_rel(repo / file)}:{rest[:MAX_LINE_CHARS]}")
        else:
            try:
                files = _repo_files(repo, target, deadline) if repo else [target]
            except ToolError as e:
                skipped.append(f"{_rel(repo)}: {e}")
                continue
            for f in files:
                if (not globs or any(fnmatch.fnmatch(f.name, g) for g in globs)) and not _is_secret(f.name):
                    out += _grep_file(f, rx, MAX_MATCHES - len(out))
                if len(out) >= MAX_MATCHES or time.monotonic() > deadline:
                    break
        if len(out) >= MAX_MATCHES or time.monotonic() > deadline:
            break
    return _finish(out, MAX_MATCHES, deadline, "matches", skipped) + _instructions(top)


@mcp.tool(structured_output=False, annotations=READS)
def find_files(
    pattern: Annotated[str, Field(description="Glob on the file name, e.g. '*.py', '*.{png,jpg}' or 'Dockerfile'; include '/' to match the path")],
    path: Annotated[str, Field(description="Folder to search, relative to the code root")] = ".",
) -> str:
    """Find files by name. Returns paths relative to the code root."""
    top = _resolve(path)
    deadline = time.monotonic() + TIME_BUDGET
    patterns = _braces(pattern)
    if "/" in pattern:  # match the end of the path, so 'src/**/Foo*.java' works anywhere below path
        matches = lambda rel: any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(rel, "*/" + p) for p in patterns)
    else:
        matches = lambda rel: any(fnmatch.fnmatch(rel.rsplit("/", 1)[-1], p) for p in patterns)
    out, skipped = [], []
    for repo, target in _units(top, deadline):
        try:
            files = _repo_files(repo, target, deadline) if repo else [target]
        except ToolError as e:  # one broken repo (e.g. a stale worktree) doesn't stop the whole search
            skipped.append(f"{_rel(repo)}: {e}")
            continue
        for f in files:
            if matches(_rel(f)) and _visible(f):
                out.append(_rel(f))
                if len(out) >= MAX_FILES:
                    break
        if len(out) >= MAX_FILES or time.monotonic() > deadline:
            break
    return _finish(out, MAX_FILES, deadline, "files", skipped) + _instructions(top)


def _mtime(p):
    try:
        return p.lstat().st_mtime
    except OSError:
        return 0


@mcp.tool(structured_output=False, annotations=READS)
def list_dir(
    path: Annotated[str, Field(description="Folder relative to the code root; '.' is the root")] = ".",
    newest_first: Annotated[bool, Field(description="Sort by last modified, newest first, with times")] = False,
) -> str:
    """List a folder. Subfolders end with '/', symlinks with '@'; files show their size."""
    top = _resolve(path)
    if not top.is_dir():
        raise ToolError(f"{_rel(top)} is a file; use {'read_image' if is_image(top) else 'read_file'}")
    try:
        entries = list(top.iterdir())
    except PermissionError as e:  # e.g. macOS privacy settings for ~/Desktop
        raise ToolError(f"{_rel(top)}: {e.strerror}; the terminal app may need access in System Settings > "
                        "Privacy & Security") from e
    hidden = ""
    if _images_only(top):
        shown = [p for p in entries if _visible(p)]
        if len(shown) < len(entries):
            hidden = f"\n[{len(entries) - len(shown)} other files not shown: only images can be opened here]"
        entries = shown
    if newest_first:
        entries.sort(key=_mtime, reverse=True)
    else:
        entries.sort(key=lambda p: (not p.is_dir(), p.name.lower()))
    lines = []
    for p in entries[:MAX_ENTRIES]:
        when = time.strftime("  %Y-%m-%d %H:%M", time.localtime(_mtime(p))) if newest_first else ""
        if p.is_symlink():
            lines.append(p.name + "@" + when)
        elif p.is_dir():
            lines.append(p.name + "/" + when)
        else:
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            lines.append(f"{p.name}  ({size / 1024:.1f} KB)" if size >= 1024 else f"{p.name}  ({size} B)")
            lines[-1] += when
    more = f"\n[{len(entries) - MAX_ENTRIES} more entries not shown]" if len(entries) > MAX_ENTRIES else ""
    return f"{_rel(top)}/ ({len(entries)} entries)\n" + "\n".join(lines) + more + hidden + _instructions(top)


_doc_cache = {}  # (path, mtime) -> extracted text, so paging through a document extracts it once


def _doc_lines(p):
    key = (p, p.stat().st_mtime)
    if key not in _doc_cache:
        try:
            _doc_cache.clear()
            _doc_cache[key] = doc_text(p)[0]
        except ValueError as e:
            raise ToolError(f"{_rel(p)}: {e}") from e
    return _doc_cache[key].splitlines(keepends=True)


@mcp.tool(structured_output=False, annotations=READS)
def read_file(
    path: Annotated[str, Field(description="File relative to the code root")],
    start_line: int = 1,
    max_lines: Annotated[int, Field(description=f"Default 200, at most {MAX_READ_LINES}")] = 200,
) -> str:
    """Read a text file or a document's text with line numbers. Use start_line to page through long files."""
    p = _resolve(path)
    if p.is_dir() and not is_bundle(p):
        raise ToolError(f"{_rel(p)} is a folder; use list_dir")
    if not is_bundle(p) and not p.is_file():
        raise ToolError(f"{_rel(p)} isn't a regular file")
    if _is_secret(p.name):
        raise ToolError(f"{_rel(p)} looks like a secrets file; not shown")
    if is_image(p):
        raise ToolError(f"{_rel(p)} is an image; use read_image")
    if is_binary_document(p):
        lines = _doc_lines(p)
    else:
        if p.stat().st_size > 20_000_000:
            raise ToolError(f"{_rel(p)} is {p.stat().st_size / 1e6:.0f} MB; use grep to find the part you need")
        with open(p, "rb") as f:
            if b"\0" in f.read(8192):
                raise ToolError(f"{_rel(p)} is a binary file")
        lines = None
    start, limit = max(1, start_line), min(max(1, max_lines), MAX_READ_LINES)
    shown, chars, total = [], 0, 0
    with open(p, errors="replace") if lines is None else contextlib.nullcontext(lines) as f:
        for total, text in enumerate(f, 1):
            if start <= total < start + limit and chars < MAX_READ_CHARS:
                # An arrow, not spaces, after the number: models counted 2 spaces of gap into the indentation
                # of edit_file's old_text (75 of 95 failed edits in real chats).
                text = text.rstrip()
                if len(text) > MAX_READ_LINE:  # said, or a rewrite of the file from this would drop the rest
                    text = f"{text[:MAX_READ_LINE]} …[line cut: {len(text):,} characters; see the rest with grep or run_command]"
                line = f"{total:>5}{READ_MARK}{text}"
                shown.append(line)
                chars += len(line)
    if not shown:
        return f"{_rel(p)} has {total} lines; start_line {start} is past the end."
    end = start + len(shown) - 1
    more = f"\n[call again with start_line={end + 1} for more]" if end < total else ""
    return f"{_rel(p)} (lines {start}-{end} of {total})\n" + "\n".join(shown) + more + _instructions(p)


@mcp.tool(structured_output=False, annotations=READS)
def read_image(
    path: Annotated[str, Field(description="Image file relative to the code root")],
    region: Annotated[str, Field(description="Only this part, enlarged to see small details: 'left,top,right,bottom' "
                                             "in the image's pixels, e.g. '40,640,240,690'")] = "",
) -> list:
    """Look at an image file (PNG, JPEG, GIF, WebP, HEIC, PPM, ...) or an SVG drawing, and get its size. Large
    images are scaled down first, and an SVG is drawn 1024 px long; pass region to see part of one up close."""
    p = _resolve(path)
    if p.is_dir():
        raise ToolError(f"{_rel(p)} is a folder; use list_dir")
    try:
        data, kind, note = load_image(p, parse_region(region) if region else None)
    except (ValueError, OSError, subprocess.SubprocessError) as e:
        raise ToolError(str(e)) from e
    return [f"{_rel(p)}: {note}", Image(data=data, format=kind)]


class Approval(BaseModel):
    approve: bool = Field(description="Apply this change")


WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)


def _writable(path):
    """Like _resolve, but the file may not exist yet; never inside .git or a secrets file."""
    p = _on_disk(path)
    if ROOT not in p.parents:
        raise ToolError(f"{path}: {'read-only' if _root_of(p) else 'outside ' + str(ROOT)}; "
                        f"files can only be changed under {ROOT}")
    if ".git" in (part.lower() for part in p.relative_to(ROOT).parts):  # .GIT is .git on macOS disks
        raise ToolError(f"{_rel(p)}: won't write inside .git")
    if _is_secret(p.name):
        raise ToolError(f"{_rel(p)} looks like a secrets file; won't write it")
    if p.is_dir():
        raise ToolError(f"{_rel(p)} is a folder")
    return p


def _current_text(p):
    """The file's text, or None if it doesn't exist. Refuses files it couldn't write back unchanged."""
    if not p.exists():
        return None
    if not p.is_file():
        raise ToolError(f"{_rel(p)} isn't a regular file")
    data = p.read_bytes()
    if b"\0" in data[:8192]:
        raise ToolError(f"{_rel(p)} is a binary file")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ToolError(f"{_rel(p)} isn't UTF-8 text; won't rewrite it") from e


def _diff(rel, old, new):
    lines = list(difflib.unified_diff(
        (old or "").splitlines(keepends=True), new.splitlines(keepends=True),
        "/dev/null" if old is None else f"a/{rel}", f"b/{rel}",
    ))
    text = "".join(line if line.endswith("\n") else line + "\n" for line in lines[:MAX_DIFF_LINES])
    if len(lines) > MAX_DIFF_LINES:
        text += f"... ({len(lines) - MAX_DIFF_LINES} more diff lines)\n"
    return text


@dataclass(frozen=True)
class Change:
    path: Path
    old: str | None  # None when the file doesn't exist yet
    new: str
    note: str = ""  # for the model, e.g. that its old_text matched only with the file's own indentation


def _change(p, old, new, note=""):
    if old == new:
        raise ToolError(f"No change needed: {_rel(p)} already has this content.")
    return Change(p, old, new, note)


def _line_spans(text):
    """Where each line of text starts and ends, without its line break (\\n or \\r\\n)."""
    spans, pos = [], 0
    for line in text.split("\n"):
        end = pos + len(line)
        spans.append((pos, end - 1 if line.endswith("\r") else end))
        pos = end + 1
    return spans


def _indent(line):
    return line[:len(line) - len(line.lstrip(" \t"))]


def _shift(want, have, repl):
    """new_text's lines (repl) indented as the file's: (lines, how), if old_text's lines (want) are all off from
    the file's (have) by the same indentation; else why not, as text.

    Its first line may start inside its indentation, as an exact old_text may: then new_text's first line, if
    it has the same indentation, gets the file's."""
    pairs = [(_indent(w), _indent(h)) for w, h in zip(want, have) if w.strip()]
    body = pairs[1:] if want[0].strip() and len(pairs) > 1 else pairs
    if all(w.endswith(h) for w, h in body) and len({w[:len(w) - len(h)] for w, h in body}) == 1:
        cut, add = body[0][0][:len(body[0][0]) - len(body[0][1])], ""  # old_text indented more than the file
    elif all(h.endswith(w) for w, h in body) and len({h[:len(h) - len(w)] for w, h in body}) == 1:
        cut, add = "", body[0][1][:len(body[0][1]) - len(body[0][0])]  # less
    else:
        return "its lines' indentation differs from the file's by different amounts (or tabs for spaces)"
    w0, h0 = pairs[0]
    first_apart = body is not pairs and (cut + h0 != w0 if cut else add + w0 != h0)
    if first_apart and not h0.endswith(w0):  # not just started inside its indentation: off by another amount
        return "its first line's indentation differs from the file's by another amount than the other lines'"
    size = lambda s: f"{len(s)} space{'s' if len(s) > 1 else ''}" if set(s) == {" "} else "some indentation"
    lines = []
    for k, line in enumerate(repl):
        if not line.strip():
            lines.append("")
        elif k == 0 and first_apart:
            if _indent(line) != w0:
                return "its first line starts inside the file's indentation, and new_text's first line doesn't match it"
            lines.append(h0 + line.lstrip(" \t"))
        elif not line.startswith(cut):
            return (f"its lines have {size(cut)} more indentation than the file's, but new_text's lines don't all "
                    f"have them, so where they go is unclear")
        else:
            lines.append(add + line[len(cut):])
    how = (f"old_text had {size(cut)} more on each line" if cut else f"old_text had {size(add)} less on each line"
           if add else "its first line's indentation differed" if first_apart else "")
    return lines, how


def _closest(lines, keys, at=None):
    """The lines of the file (lines) most like old_text's (keys: its lines, stripped), numbered as read_file shows
    them, for an error message; at: where they start, if known."""
    stripped = [line.strip() for line in lines]
    if at is None and len(lines) * len(keys) > 3_000_000:  # a huge file: comparing would take seconds
        return "read_file to get the exact current text."
    if at is None:
        # Lines of old_text found in a stretch of the file, twice when in the same place (a line added or left out
        # in old_text moves the rest). Not "}", "" and the like, which are everywhere.
        wanted = {k for k in keys if len(k) > 2}
        score = lambda i: sum((s in wanted) + 2 * (s == k and s in wanted) for s, k in zip(stripped[i:i + len(keys)], keys))
        scores = [score(i) for i in range(max(1, len(lines) - len(keys) + 1))]
        at = scores.index(max(scores))
        if not scores[at]:  # no line is the same: the one most like old_text's first real line
            first = next((k for k in keys if len(k) > 2), "")
            close = difflib.get_close_matches(first, stripped, n=1, cutoff=0.6) if first else []
            if not close:
                return "read_file to get the exact current text."
            at = max(0, stripped.index(close[0]) - keys.index(first))
    shown = lines[at:at + min(len(keys) + 2, 40)]
    numbered = "\n".join(f"{at + k + 1:>5}{READ_MARK}{line}" for k, line in enumerate(shown))
    return (f"The closest lines, {at + 1}-{at + len(shown)} (old_text is the text after each {READ_MARK}, exactly):\n"
            + numbered[:3000])


def _loose_edit(p, old, old_text, new_text, replace_all=False):
    """An edit whose old_text isn't in the file as it is, as (start, end, replacement, note) in old.

    Models often get old_text's indentation wrong by the same amount on every line (e.g. counting read_file's
    number column into it). If its lines are in the file once, indentation apart, and all off by the same
    indentation, new_text is shifted by it too, so the edit lands as meant; the user still sees the exact diff.
    Otherwise a ToolError shows the file's closest lines, to copy exactly."""
    rel = _rel(p)
    want = old_text.replace("\r\n", "\n").split("\n")
    repl = new_text.replace("\r\n", "\n").split("\n")
    numbered = all(READ_NUMBER.match(w) for w in want if w.strip())  # read_file's numbers copied in too
    if numbered:
        want, repl = [READ_NUMBER.sub("", w) for w in want], [READ_NUMBER.sub("", r) for r in repl]
    through_break = len(want) > 1 and not want[-1]  # old_text ends with a line break
    if through_break:
        want = want[:-1]
    keys = [w.strip() for w in want]
    spans = _line_spans(old)
    lines = [old[s:e] for s, e in spans]
    if not any(keys):
        raise ToolError(f"old_text not found in {rel}; it is only blank lines")
    stripped = [line.strip() for line in lines]
    n = len(keys)
    places = [i for i in range(len(lines) - n + 1) if stripped[i] == keys[0] and stripped[i:i + n] == keys]
    if len(places) > 1:
        fix = "for replace_all, give old_text exactly as in the file" if replace_all else "include more lines around it"
        raise ToolError(f"old_text not found in {rel} as it is; with other indentation it appears {len(places)} "
                        f"times: {fix}")
    if not places:
        raise ToolError(f"old_text not found in {rel}. {_closest(lines, keys)}")
    i = places[0]
    shifted = _shift(want, lines[i:i + n], repl)
    if isinstance(shifted, str):
        raise ToolError(f"old_text not found in {rel} as it is: {shifted}. {_closest(lines, keys, at=i)}")
    replacement, how = shifted
    start, end = spans[i][0], spans[i + n - 1][1]
    if through_break:
        end = spans[i + n][0] if i + n < len(spans) else len(old)
    if how:
        note = (f"[old_text matched only with the file's own indentation ({how}), so new_text was indented the "
                f"same way. read_file's line numbers and {READ_MARK} aren't part of the file.]")
    elif numbered:
        note = "[old_text had read_file's line numbers in it, which aren't part of the file: they were left out.]"
    else:
        note = "[old_text matched once spaces at the ends of lines were ignored.]"
    return start, end, ("\r\n" if "\r\n" in old else "\n").join(replacement), note


def _plan_edit(path: str, old_text: str, new_text: str, replace_all: bool = False) -> Change:
    p = _writable(path)
    old = _current_text(p)
    if old is None:
        raise ToolError(f"{_rel(p)}: no such file; use write_file to create it")
    if not old_text:
        raise ToolError("old_text is empty")
    if "\r\n" in old:
        # read_file shows CRLF (Windows) files with plain newlines; match and keep the file's line endings, also
        # when a one-line old_text matched as written.
        if old_text not in old and "\r" not in old_text:
            old_text = old_text.replace("\n", "\r\n")
        if "\r" not in new_text:
            new_text = new_text.replace("\n", "\r\n")
    count = old.count(old_text)
    if count == 0:
        start, end, replacement, note = _loose_edit(p, old, old_text, new_text, replace_all)
        return _change(p, old, old[:start] + replacement + old[end:], note)
    if count > 1 and not replace_all:
        raise ToolError(f"old_text appears {count} times in {_rel(p)}; include more surrounding lines")
    return _change(p, old, old.replace(old_text, new_text, -1 if replace_all else 1))


def _plan_write(path: str, content: str) -> Change:
    p = _writable(path)
    old = _current_text(p)
    if old and "\r\n" in old and "\r" not in content:  # keep a CRLF file's line endings
        content = content.replace("\n", "\r\n")
    return _change(p, old, content)


def _question(change):
    rel = _rel(change.path)
    verb = "create" if change.old is None else "change"
    return Elicit(f"Allow the model to {verb} {rel}?\n{_diff(rel, change.old, change.new)}", Approval)


# Resolvers run before the tool body. The SDK asks via the negotiated protocol (an input-required
# round trip on 2026-07-28+, a mid-call request before) and ties the answer to the exact question
# shown, so if the file changes between rounds the new diff is asked again.
def _ask_edit(change: Annotated[Change, Resolve(_plan_edit)]) -> Elicit[Approval]:
    return _question(change)


def _ask_write(change: Annotated[Change, Resolve(_plan_write)]) -> Elicit[Approval]:
    return _question(change)


def undo_log_lock(folder):
    """An exclusive lock on the undo log (fcntl.flock), for as long as the with block runs."""
    @contextlib.contextmanager
    def held():
        with open(folder / "log.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
    return held()


def write_atomic(path, data):
    """Write data to path through a temporary file beside it, so a full disk or a kill midway leaves the file as
    it was, not cut off. The file keeps its permissions."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        with contextlib.suppress(FileNotFoundError):
            os.chmod(tmp, path.stat().st_mode & 0o7777)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _save_undo(change):
    """Keep what change replaces in UNDO_DIR: log.jsonl lists changes, oldest first, each with its backup."""
    UNDO_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = f"{time.time():.6f}"
    backup = None
    if change.old is not None:
        backup = f"{stamp}.bak"
        (UNDO_DIR / backup).write_bytes(change.old.encode("utf-8"))
    entry = {"time": time.time(), "path": str(change.path), "backup": backup,
             "session": os.environ.get("OLLAMA_WEB_SESSION", ""),  # the ollama-web that made it: its /undo
             "after_sha256": hashlib.sha256(change.new.encode("utf-8")).hexdigest()}
    log = UNDO_DIR / "log.jsonl"
    with undo_log_lock(UNDO_DIR):  # two ollama-web sessions can change files at once
        lines = (log.read_text().splitlines() if log.exists() else []) + [json.dumps(entry)]
        for old in lines[:-MAX_UNDO]:
            with contextlib.suppress(ValueError, OSError, TypeError):
                if name := json.loads(old).get("backup"):
                    (UNDO_DIR / name).unlink()
        log.write_text("\n".join(lines[-MAX_UNDO:]) + "\n")


def _apply(change, approval):
    rel = _rel(change.path)
    if approval.action != "accept" or not approval.data.approve:
        raise ToolError(f"the user declined this change to {rel}; don't retry it unless they ask")
    if _current_text(change.path) != change.old:
        raise ToolError(f"{rel} changed after the diff was shown; read it again before editing")
    if UNDO_DIR:
        try:
            _save_undo(change)
        except OSError as e:  # e.g. disk full: don't change a file that /undo couldn't restore
            raise ToolError(f"couldn't save an undo copy, so {rel} wasn't changed: {e}") from e
    change.path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(change.path, change.new.encode("utf-8"))
    n = len(change.new.splitlines())
    summary = f"{'Created' if change.old is None else 'Updated'} {rel} ({n} line{'' if n == 1 else 's'})."
    if change.old is None:
        return summary
    # The applied diff lets the model check what actually changed instead of assuming its edit landed.
    note = f" {change.note}" if change.note else ""
    return f"{summary}{note} Applied diff:\n{_diff(rel, change.old, change.new)}"


@mcp.tool(structured_output=False, annotations=WRITES)
def edit_file(
    path: Annotated[str, Field(description="File relative to the code root")],
    old_text: Annotated[str, Field(description="Exact current text to replace, including indentation (not "
                                               "read_file's line numbers)")],
    new_text: Annotated[str, Field(description="Replacement text")],
    change: Annotated[Change, Resolve(_plan_edit)],
    approval: Annotated[ElicitationResult[Approval], Resolve(_ask_edit)],
    replace_all: Annotated[bool, Field(description="Replace every occurrence instead of exactly one")] = False,
) -> str:
    """Replace exact text in an existing file. The user sees the diff and must approve it."""
    return _apply(change, approval) + _instructions(change.path)


@mcp.tool(structured_output=False, annotations=WRITES)
def write_file(
    path: Annotated[str, Field(description="File relative to the code root; folders are created as needed")],
    content: Annotated[str, Field(description="The complete new file content")],
    change: Annotated[Change, Resolve(_plan_write)],
    approval: Annotated[ElicitationResult[Approval], Resolve(_ask_write)],
) -> str:
    """Create a file, or replace a file's whole content. Prefer edit_file to change part of a file."""
    return _apply(change, approval) + _instructions(change.path)


COMMAND_TIMEOUT = 120  # default seconds; the model may ask for up to MAX_COMMAND_TIMEOUT
MAX_COMMAND_TIMEOUT = 600
MAX_OUTPUT_CHARS = 12000  # head and tail of long output are kept; errors are usually at the end
KEEP_OUTPUT_BYTES = 4 * MAX_OUTPUT_CHARS  # of each, while it runs (a UTF-8 character is 1-4 bytes)
# Asked about even when the client auto-approves (ollama-web --yes); a heuristic, not a sandbox.
_GIT = r"\bgit\b(?:\s+(?:-[Cc]\s+\S+|--?[\w-]+(?:=\S+)?))*\s+"  # git, then global options like -C dir
DANGEROUS = re.compile(
    r"\bsudo\b|\bsu\s|\brm(\s|$)|\bfind\b.*\s-delete\b|\bmkfs|\bdd\s+if=|\b(shutdown|reboot|halt)\b"
    rf"|{_GIT}(push|reset\b[^;&|]*--hard|clean\b|checkout\s+(--\s|\.(\s|$))|restore\b|rebase|filter-branch"
    r"|branch\s+-D|stash\s+(drop|clear))"
    r"|\b(curl|wget)\b[^|]*\|\s*\w*sh\b|[$<]\(\s*(curl|wget)\b"  # piping or substituting a download into a shell
    # Uploads, which can send files out: curl -d @f / -F x=@f / -T f, wget --post-file, scp, rsync to a host, nc.
    r"|\bcurl\b.*(\s-d\s*@|\s--data[\w-]*[= ]\s*@|\s-F\s*\S*=@|\s--form\b|\s-T\s|\s--upload-file\b)"
    r"|\bwget\b.*--post-(file|data)|\bscp\b|\brsync\b.*\S:|\b(nc|ncat|netcat)\b"
    r"|\bchmod\s+-R|\bchown\s+-R|>\s*/dev/(disk|rdisk|sd)"
    r"|\b(kill|killall|pkill|launchctl|crontab|osascript)\b|\bdefaults\s+write\b"
)


@dataclass(frozen=True)
class Command:
    command: str
    cwd: Path
    dangerous: bool


def _plan_command(command: str, cwd: str = ".") -> Command:
    folder = _resolve(cwd)
    if _root_of(folder) != ROOT:
        raise ToolError(f"{_rel(folder)} is read-only; commands run in folders under {ROOT}")
    if not folder.is_dir():
        raise ToolError(f"{_rel(folder)} is a file; cwd must be a folder")
    if not command.strip():
        raise ToolError("command is empty")
    return Command(command.strip(), folder, bool(DANGEROUS.search(command)))


def _ask_command(plan: Annotated[Command, Resolve(_plan_command)]) -> Elicit[Approval]:
    # A leading ⚠ tells ollama-web to ask even when the user started it with --yes.
    warning = "⚠ This looks destructive. " if plan.dangerous else ""
    return Elicit(f"{warning}Allow the model to run this in {_rel(plan.cwd)}/?\n$ {plan.command}", Approval)


@mcp.tool(
    structured_output=False,
    annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=True),
)
async def run_command(
    command: Annotated[str, Field(description="Shell command, e.g. 'pytest -x tests/test_conf.py'")],
    plan: Annotated[Command, Resolve(_plan_command)],
    approval: Annotated[ElicitationResult[Approval], Resolve(_ask_command)],
    ctx: Context,
    cwd: Annotated[str, Field(description="Folder to run in, relative to the code root")] = ".",
    timeout: Annotated[int, Field(description=f"Seconds before it is stopped; at most {MAX_COMMAND_TIMEOUT}")] = COMMAND_TIMEOUT,
) -> str:
    """Run a shell command in a folder under the code root; returns its output and exit code.

    The user approves each command. Commands can't read input, so use non-interactive flags.
    """
    if approval.action != "accept" or not approval.data.approve:
        raise ToolError("the user declined this command; don't retry it unless they ask")
    limit = min(max(1, timeout), MAX_COMMAND_TIMEOUT)
    start = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        os.environ.get("SHELL") or "/bin/zsh", "-c", plan.command, cwd=plan.cwd, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,  # own group, killed as one
    )
    RUNNING.add(proc.pid)
    # Only the start and the end are kept (the model gets MAX_OUTPUT_CHARS of them): a command printing in a loop
    # (`yes`, a stuck test) writes GBs in its 2 minutes.
    head, tail, size = bytearray(), bytearray(), 0

    async def read_output():
        nonlocal size
        unsent, sent_at = b"", 0.0
        while chunk := await proc.stdout.read(65536):
            size += len(chunk)
            room = KEEP_OUTPUT_BYTES - len(head)
            if room > 0:
                head.extend(chunk[:room])
            tail.extend(chunk[max(room, 0):])
            if len(tail) > 2 * KEEP_OUTPUT_BYTES:
                del tail[:-KEEP_OUTPUT_BYTES]
            unsent = (unsent + chunk)[-65536:]  # the live view shows the last lines anyway
            # Live output for the user (the model gets the output at the end), at most ~3 updates a second.
            if b"\n" in unsent and time.monotonic() - sent_at > 0.3:
                lines, _, unsent = unsent.rpartition(b"\n")
                await _progress(ctx, size, lines)
                sent_at = time.monotonic()
        if unsent.strip():
            await _progress(ctx, size, unsent)
        await proc.wait()

    try:
        await asyncio.wait_for(read_output(), limit)
        status = f"exit code {proc.returncode}"
    except (TimeoutError, asyncio.TimeoutError):  # one class since Python 3.11
        _kill_group(proc.pid)
        await proc.wait()
        status = f"stopped after {limit}s timeout"
    except asyncio.CancelledError:  # the user pressed Ctrl-C, or the client is closing
        _kill_group(proc.pid)
        with contextlib.suppress(BaseException):
            await proc.wait()
        raise
    finally:
        RUNNING.discard(proc.pid)
    end = bytes(tail[-KEEP_OUTPUT_BYTES:])
    text = (bytes(head) + end).decode("utf-8", errors="replace")
    first, last = MAX_OUTPUT_CHARS // 3, MAX_OUTPUT_CHARS * 2 // 3
    if size > len(head) + len(end):  # more than was kept: say how much in all
        opening, ending = head.decode("utf-8", errors="replace")[:first], end.decode("utf-8", errors="replace")[-last:]
        cut = size - len(opening.encode("utf-8")) - len(ending.encode("utf-8"))
        text = f"{opening}\n...[{cut:,} bytes of output cut]...\n{ending}"
    elif len(text) > MAX_OUTPUT_CHARS:
        text = f"{text[:first]}\n...[{len(text) - first - last:,} chars cut]...\n{text[-last:]}"
    return f"$ {plan.command}\n[{status}, {time.monotonic() - start:.1f}s, in {_rel(plan.cwd)}/]\n{text}" + \
        _instructions(plan.cwd)


async def _progress(ctx, done, output):
    try:
        await ctx.report_progress(done, None, output.decode("utf-8", errors="replace"))
    except Exception:  # live output is a courtesy; never let it break the command
        pass


RUNNING = set()  # process groups of commands still running, killed if the server stops


def _kill_group(pgid):
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)


def _kill_running(*_):
    for pgid in list(RUNNING):
        _kill_group(pgid)


# Commands run in their own process group (so a timeout kills all of a command's children), which the
# client's shutdown (SIGTERM to this server's group, then SIGKILL) doesn't reach: kill them on the way out.
atexit.register(_kill_running)
signal.signal(signal.SIGTERM, lambda *_: (_kill_running(), os._exit(143)))


def _git_output(repo, args):
    """Run read-only git args in repo; output trimmed like run_command's."""
    # No pager, no external diff or textconv programs, no fsmonitor hook: a repo's config can't run code here.
    cmd = _git("-c", "core.pager=cat", "-c", "core.fsmonitor=false", "-c", "diff.external=", "--no-pager",
               "-C", str(repo), *args)
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"}
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=30, env=env, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        raise ToolError("git took over 30s; narrow it with path or ref") from e
    if res.returncode:
        raise ToolError((res.stderr.decode(errors="replace").strip().splitlines() or ["git failed"])[-1])
    text = res.stdout.decode("utf-8", errors="replace") or "(no output)"
    if len(text) > MAX_OUTPUT_CHARS:
        head, tail = MAX_OUTPUT_CHARS // 3, MAX_OUTPUT_CHARS * 2 // 3
        text = f"{text[:head]}\n...[{len(text) - head - tail:,} chars cut; pass path or ref to narrow it]...\n{text[-tail:]}"
    return text


@mcp.tool(structured_output=False, annotations=READS)
def git(
    action: Annotated[Literal["status", "log", "diff", "show", "blame"], Field(
        description="status: changed files; log: commits; diff: uncommitted changes, or against ref; "
                    "show: one commit; blame: who last changed each line of a file")],
    path: Annotated[str, Field(description="A folder or file in the repo, relative to the code root")] = ".",
    ref: Annotated[str, Field(description="Commit, branch or range, e.g. HEAD~3 or main..HEAD")] = "",
    search: Annotated[str, Field(description="log: only commits whose message contains this")] = "",
    max_count: Annotated[int, Field(description="log: number of commits (default 20)")] = 20,
    staged: Annotated[bool, Field(description="diff: staged changes instead of unstaged ones")] = False,
    start_line: Annotated[int, Field(description="blame: first line (0 = whole file)")] = 0,
    end_line: Annotated[int, Field(description="blame: last line")] = 0,
) -> str:
    """Read-only git for a repo under the code root: status, log, diff, show or blame. Needs no approval."""
    if not GIT:
        raise ToolError("git isn't installed")
    target = _resolve(path)
    if _images_only(target):
        raise ToolError(f"{_rel(target)}: no git in {_tilde(_root_of(target))}, where only images can be opened")
    repo = _repo_of(target if target.is_dir() else target.parent)
    if not repo:
        raise ToolError(f"{_rel(target)} isn't in a git repo")
    if ref and (ref.startswith("-") or not re.fullmatch(r"[\w./~^@{}+-]+", ref)):
        raise ToolError(f"{ref!r} isn't a commit, branch or range")  # also no ':', so no ref:secret-file
    rel = "." if target == repo else str(target.relative_to(repo))
    # Secret files stay hidden here too, in any letter case.
    hide = [f":(exclude,glob,icase)**/{pattern}" for pattern in SECRET_FILES]
    if action == "status":
        args = ["status", "--short", "--branch", "--", rel]
    elif action == "log":
        args = ["log", f"--max-count={max(1, min(max_count, 200))}", "--date=short", "--format=%h %ad %an  %s",
                *(["-i", "--fixed-strings", f"--grep={search}"] if search else []), *([ref] if ref else []), "--", rel]
    elif action in ("diff", "show"):
        args = [action, "--no-ext-diff", "--no-textconv", "--stat", "--patch",
                *(["--cached"] if action == "diff" and staged else []),
                *(["--format=fuller"] if action == "show" else []),
                *([ref] if ref else (["HEAD"] if action == "show" else [])), "--", rel, *hide]
    else:  # blame
        if not target.is_file():
            raise ToolError("blame needs a file as path")
        if _is_secret(target.name):
            raise ToolError(f"{_rel(target)} looks like a secrets file; not shown")
        lines = ["-L", f"{max(1, start_line)},{end_line or ''}"] if start_line else []
        args = ["blame", "--date=short", *lines, *([ref] if ref else []), "--", rel]
    return _git_output(repo, args) + _instructions(target)


if __name__ == "__main__":
    mcp.run()
