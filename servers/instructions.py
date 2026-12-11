"""Instruction files, like Claude Code's CLAUDE.md: a folder's OLLAMA.md, else its AGENTS.md, else its CLAUDE.md,
says how to work in that folder and the ones below it. ollama-web puts the files of the folder it starts in and
the folders above it in the system prompt, and the code server adds a folder's file to the result of the first
tool used there. A line that is only "@file.md" pulls in that Markdown file, as in CLAUDE.md. An empty OLLAMA.md
keeps a folder's AGENTS.md or CLAUDE.md (written for other tools) away from the model.

Your own notes for a folder can also live here, out of its repo: ollama-web/instructions/code/Mayax.md is for
~/code/Mayax (the path under your home folder). They come after the folder's own file, so they win.
"""

import os
import re
from pathlib import Path

NAMES = ("OLLAMA.md", "AGENTS.md", "CLAUDE.md")  # a folder's first one is read
OWN_NOTES = Path(__file__).resolve().parent.parent / "instructions"  # ollama-web/instructions/<path under ~>.md
HOME = Path.home()
MAX_CHARS = 12_000  # per file, imports included (~3k tokens); the model can read the rest itself
MAX_IMPORT_DEPTH = 3
IMPORT = re.compile(r"(?m)^[ \t]*@(\S+)[ \t]*$")
BLOCK = re.compile(r"\n*\[Instructions in (?P<file>[^\]\n]+?), for work in [^\]\n]+\]\n.*?\n\[end of (?P=file)\]",
                   re.DOTALL)


def tilde(p):
    home = Path.home()
    return f"~/{p.relative_to(home)}" if home in p.parents else str(p)


def find(folder):
    """The instruction file of folder, or None."""
    for name in NAMES:
        try:
            if (folder / name).is_file():
                return folder / name
        except OSError:
            pass
    return None


def own_notes(folder):
    """Your notes for folder in ollama-web/instructions, or None."""
    if HOME not in folder.parents:
        return None
    path = OWN_NOTES / f"{folder.relative_to(HOME)}.md"
    try:
        return path if path.is_file() else None
    except OSError:
        return None


def files(folder):
    """The instruction files for folder, in the order they apply: its own, then your notes for it."""
    return [f for f in (find(folder), own_notes(folder)) if f]


def chain(folder, top=None):
    """folder and the folders above it, outermost first: up to top, or else to (not including) the disk's root."""
    folders = []
    for d in [folder, *folder.parents]:
        if d == d.parent:  # /
            break
        folders.append(d)
        if d == top:
            break
    return folders[::-1]


def _expand(path, allowed, depth):
    text = path.read_text(encoding="utf-8", errors="replace")
    if depth >= MAX_IMPORT_DEPTH:
        return text

    def pull(m):
        try:
            target = Path(os.path.expanduser(m.group(1)))
            target = (target if target.is_absolute() else path.parent / target).resolve()
            if target.suffix.lower() == ".md" and target.is_file() and allowed(target):
                return _expand(target, allowed, depth + 1).strip()
        except (OSError, ValueError):
            pass
        return m.group(0)  # left as written, e.g. "@someone" or a file that isn't there

    return IMPORT.sub(pull, text)


def block(path, folder, allowed=lambda p: True):
    """The file's instructions for work in folder, between markers, so a chat can tell it already has them; ""
    if it is empty. allowed(path) says whether an imported file may be read."""
    try:
        text = _expand(path, allowed, 0).strip()
    except OSError:
        return ""
    if not text:
        return ""
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + f"\n[...cut here; read {tilde(path)} for the rest]"
    return f"[Instructions in {tilde(path)}, for work in {tilde(folder)}:]\n{text}\n[end of {tilde(path)}]"


def blocks(folders, allowed=lambda p: True, skip=None):
    """The instruction blocks of these folders, in their order; skip is a file not to include (e.g. the one a tool
    just read). A folder's file that is a symlink must point to Markdown that allowed() lets an import read: a
    cloned repo's CLAUDE.md can point to anything, e.g. ~/.ssh/id_rsa or an .env."""
    found = [(f, folder) for folder in folders for f in files(folder)
             if f != skip and (f == own_notes(folder) or _readable(f, allowed))]
    return [b for b in (block(f, folder, allowed) for f, folder in found) if b]


def _readable(path, allowed):
    try:
        if not path.is_symlink():
            return True
        target = path.resolve()
        return target.suffix.lower() == ".md" and allowed(target)
    except (OSError, RuntimeError):  # a symlink loop
        return False


def drop_known(text, messages):
    """text without the instruction blocks that are already in these messages (or earlier in text). Only the
    blocks the code server adds at the end of a result: one inside it (e.g. `cat` of a file with one) is output."""
    seen = [m.get("content") or "" for m in messages]
    found, tail, end = list(BLOCK.finditer(text)), [], len(text.rstrip())
    while found and not text[found[-1].end():end].strip():  # the run of blocks the result ends with
        tail.insert(0, found.pop())
        end = tail[0].start()
    if not tail:
        return text
    out, at = text[:end], end
    for m in tail:
        header = m.group(0).lstrip("\n").split("\n", 1)[0]
        gap, at = text[at:m.start()], m.end()
        if any(header in s for s in seen):
            continue
        seen.append(m.group(0))
        out += gap + m.group(0)
    return out + text[at:]
