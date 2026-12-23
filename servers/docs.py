"""MCP server for common document formats: doc_info, doc_read, doc_render, doc_create, doc_edit, doc_convert.

Usage: docs.py [root ...] [--read-only DIR ...] [--undo-dir DIR]
(default root ~/code).

Handles PDF, Word (.docx, .doc, .rtf, .rtfd), Spreadsheets (.xlsx, .xls, .ods, .csv, .tsv), Presentations
(.pptx, .ppt, .odp), Apple iWork (.pages, .numbers, .key), Ebooks (.epub), Email (.eml, .msg), Safari WebArchive
(.webarchive), and Jupyter Notebooks (.ipynb).

Every write, edit, or conversion shows a preview/diff for approval (MCP elicitation) and saves an undo backup in
--undo-dir so ollama-web's /undo can restore it.
"""

import argparse
import contextlib
import difflib
import fcntl
import fnmatch
import hashlib
import json
import os
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from documents import (
    ALL_DOC_EXTENSIONS,
    CREATABLE_EXTENSIONS,
    EDITABLE_EXTENSIONS,
    RENDERABLE_EXTENSIONS,
    build_document,
    convert_document,
    doc_info as _doc_info,
    doc_read as _doc_read,
    edit_document,
    is_bundle,
    is_document,
    is_keynote,
    render_pages,
)
from images import find_file
from mcp.server.mcpserver import Elicit, ElicitationResult, Image, MCPServer, Resolve
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field


def _true_case(p: Path, start: Path | None = None) -> Path:
    out = start or Path(p.anchor)
    for part in p.parts[len(out.parts):]:
        try:
            names = os.listdir(out)
        except OSError:
            names = []
        if names and part not in names:
            key = unicodedata.normalize("NFC", part).casefold()
            same = [n for n in names if unicodedata.normalize("NFC", n).casefold() == key]
            part = same[0] if len(same) == 1 else part
        out = out / part
    return out


_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("roots", nargs="*")
_ap.add_argument("--read-only", nargs="*", default=[])
_ap.add_argument("--undo-dir")
_opts, _ = _ap.parse_known_args()
_folder = lambda a: _true_case(Path(a).expanduser().resolve())
_raw_roots = _opts.roots or ["~/code"]
WRITABLE = list(dict.fromkeys(p for p in map(_folder, _raw_roots) if p.is_dir()))
if not WRITABLE:
    WRITABLE = [_folder(_raw_roots[0])]
ROOT = WRITABLE[0]
READ_ONLY = list(dict.fromkeys(p for p in map(_folder, _opts.read_only) if p.is_dir() and p not in WRITABLE))
UNDO_DIR = Path(_opts.undo_dir).expanduser() if _opts.undo_dir else None

MAX_UNDO = 50
MAX_READ_CHARS = 24000
MAX_DIFF_LINES = 120
SECRET_FILES = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore", "id_rsa*", "id_ed25519*",
    "id_ecdsa*", ".netrc", ".npmrc", ".pypirc", ".git-credentials", "credentials.json",
)


def _tilde(p: Path) -> str:
    home = Path.home()
    return f"~/{p.relative_to(home)}" if home in p.parents else str(p)


def _root_of(p: Path) -> Path | None:
    return next((r for r in (*WRITABLE, *READ_ONLY) if p == r or r in p.parents), None)


def _writable_root_of(p: Path) -> Path | None:
    return next((r for r in WRITABLE if p == r or r in p.parents), None)


def _rel(p: Path) -> str:
    if p == ROOT:
        return "."
    return str(p.relative_to(ROOT)) if ROOT in p.parents else _tilde(p)


def _on_disk(path: str) -> Path:
    p = Path(os.path.expanduser((path or "").strip() or "."))
    p = (p if p.is_absolute() else ROOT / p).resolve()
    return _true_case(p, _root_of(p))


def _is_secret(p: Path, *, for_write: bool = False) -> bool:
    name = p.name.lower()
    if name.endswith(".key"):
        # Allow reading genuine Apple Keynote files/bundles; never allow reading private keys or writing .key.
        return True if for_write else not is_keynote(p)
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in SECRET_FILES)


def _resolve_read(path: str, *, allow_text: bool = False) -> Path:
    p = _on_disk(path)
    if not _root_of(p):
        allowed = ", ".join(_tilde(r) for r in (*WRITABLE, *READ_ONLY))
        raise ToolError(f"{path}: outside the allowed folders ({allowed})")
    if not p.exists():
        found = find_file(p)
        found = found and found.resolve()
        if not found or not _root_of(found):
            raise ToolError(f"{_rel(p)}: no such file")
        p = _true_case(found, _root_of(found))
    if _is_secret(p, for_write=False):
        raise ToolError(f"{_rel(p)} looks like a secrets file; not shown")
    if p.is_dir() and not is_bundle(p):
        raise ToolError(f"{_rel(p)} is a folder, not a document")
    if not is_bundle(p) and not p.is_file():
        raise ToolError(f"{_rel(p)} isn't a regular file")
    if not allow_text and not is_document(p):
        exts = ", ".join(sorted(ALL_DOC_EXTENSIONS))
        raise ToolError(f"{_rel(p)}: unsupported document format ({p.suffix or 'no extension'}); supported: {exts}")
    return p


def _resolve_write(path: str, *, must_exist: bool = False) -> Path:
    p = _on_disk(path)
    wroot = _writable_root_of(p)
    if not wroot or p == wroot:
        if _root_of(p):
            raise ToolError(f"{path}: read-only folder; writable folders: {', '.join(_tilde(r) for r in WRITABLE)}")
        raise ToolError(f"{path}: outside writable folders ({', '.join(_tilde(r) for r in WRITABLE)})")
    if must_exist:
        if not p.exists():
            found = find_file(p)
            found = found and found.resolve()
            if not found or not _writable_root_of(found):
                raise ToolError(f"{_rel(p)}: no such file")
            p = _true_case(found, _writable_root_of(found))
            wroot = _writable_root_of(p)
        if p.is_dir():
            raise ToolError(f"{_rel(p)} is a folder/bundle; convert it to a modern format like .docx/.xlsx/.pptx to edit")
        if not p.is_file():
            raise ToolError(f"{_rel(p)} isn't a regular file")
    else:
        if p.exists() and p.is_dir():
            raise ToolError(f"{_rel(p)} is a folder")
        if p.exists() and not p.is_file():
            raise ToolError(f"{_rel(p)} isn't a regular file")
    if ".git" in (part.lower() for part in p.relative_to(wroot).parts):
        raise ToolError(f"{_rel(p)}: won't write inside .git")
    if _is_secret(p, for_write=True):
        raise ToolError(f"{_rel(p)} looks like a secrets file; won't write it")
    return p


_rw_list = ", ".join(_tilde(r) for r in WRITABLE)
_ro_note = f" Read-only: {', '.join(_tilde(r) for r in READ_ONLY)}." if READ_ONLY else ""

mcp = MCPServer(
    "docs",
    instructions=(
        f"You can inspect, read, render, create, edit and convert common document formats under {_rw_list}.{_ro_note} "
        f"Supported formats: PDF (.pdf), Word (.docx, .doc, .rtf, .rtfd), Spreadsheets (.xlsx, .xls, .ods, .csv, .tsv), "
        f"Presentations (.pptx, .ppt, .odp), Apple iWork (.pages, .numbers, .key), Ebooks (.epub), Email (.eml, .msg), "
        f"Safari WebArchive (.webarchive), and Jupyter Notebooks (.ipynb). "
        f"For unfamiliar or large documents, call doc_info first to see page/sheet/slide counts and structure, then "
        f"doc_read with section/start/max_items. For scanned PDFs or visual layout checks, call doc_render (at most 4 "
        f"pages per call). Paths relative to {_tilde(ROOT)} or ~/... work. Every create, edit, or convert asks the "
        f"user for approval and saves an undo copy."
    ),
    log_level="WARNING",
)

READS = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)


class Approval(BaseModel):
    approve: bool = Field(description="Apply this change")


@dataclass(frozen=True)
class DocChange:
    path: Path
    old_bytes: bytes | None
    new_bytes: bytes
    summary: str
    preview: str


def _safe_preview_text(data: bytes, ext: str) -> str | None:
    """Extract readable text from document bytes for diff/preview; returns None if not text-extractable."""
    e = ext.lower()
    if e in (".md", ".txt", ".html", ".htm", ".json", ".csv", ".tsv", ".eml", ".ipynb"):
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if e in ALL_DOC_EXTENSIONS:
        try:
            text, _ = _doc_read(data, ext=e)
            return text
        except Exception:
            return None
    return None


def _make_preview(path: Path, old_bytes: bytes | None, new_bytes: bytes) -> str:
    ext = path.suffix.lower()
    rel = _rel(path)
    new_txt = _safe_preview_text(new_bytes, ext)
    if old_bytes is None:
        if new_txt:
            lines = new_txt.splitlines()
            head = "\n".join(lines[:40])
            more = f"\n... ({len(lines) - 40} more lines)" if len(lines) > 40 else ""
            return f"New {ext.lstrip('.').upper()} file ({len(new_bytes):,} bytes):\n{head}{more}"
        return f"New {ext.lstrip('.').upper()} file ({len(new_bytes):,} bytes)"
    old_txt = _safe_preview_text(old_bytes, ext)
    if old_txt is not None and new_txt is not None and old_txt != new_txt:
        diff_lines = list(difflib.unified_diff(
            old_txt.splitlines(keepends=True), new_txt.splitlines(keepends=True),
            f"a/{rel}", f"b/{rel}",
        ))
        shown = "".join(l if l.endswith("\n") else l + "\n" for l in diff_lines[:MAX_DIFF_LINES])
        if len(diff_lines) > MAX_DIFF_LINES:
            shown += f"... ({len(diff_lines) - MAX_DIFF_LINES} more diff lines)\n"
        return shown.rstrip()
    return f"Binary update: {len(old_bytes):,} bytes -> {len(new_bytes):,} bytes"


def _read_existing(p: Path) -> bytes | None:
    if not p.exists():
        return None
    return p.read_bytes()


def write_atomic(path: Path, data: bytes):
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


def _save_undo(change: DocChange):
    UNDO_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = f"{time.time_ns()}-{os.getpid()}"
    backup = None
    if change.old_bytes is not None:
        backup = f"{stamp}.bak"
        (UNDO_DIR / backup).write_bytes(change.old_bytes)
    entry = {
        "time": time.time(),
        "path": str(change.path),
        "backup": backup,
        "session": os.environ.get("OLLAMA_WEB_SESSION", ""),
        "after_sha256": hashlib.sha256(change.new_bytes).hexdigest(),
    }
    log = UNDO_DIR / "log.jsonl"
    with open(UNDO_DIR / "log.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lines = (log.read_text().splitlines() if log.exists() else []) + [json.dumps(entry)]
        for old in lines[:-MAX_UNDO]:
            with contextlib.suppress(ValueError, OSError, TypeError):
                if name := json.loads(old).get("backup"):
                    (UNDO_DIR / name).unlink()
        log.write_text("\n".join(lines[-MAX_UNDO:]) + "\n")


def _ask_change(change: DocChange) -> Elicit[Approval]:
    rel = _rel(change.path)
    verb = "create" if change.old_bytes is None else "change"
    return Elicit(f"Allow the model to {verb} {rel} ({change.summary})?\n{change.preview}", Approval)


def _apply(change: DocChange, approval: ElicitationResult[Approval]) -> str:
    rel = _rel(change.path)
    if approval.action != "accept" or not approval.data.approve:
        raise ToolError(f"the user declined this change to {rel}; don't retry it unless they ask")
    if _read_existing(change.path) != change.old_bytes:
        raise ToolError(f"{rel} changed after the preview was shown; inspect it again before editing")
    if UNDO_DIR:
        try:
            _save_undo(change)
        except OSError as e:
            raise ToolError(f"couldn't save an undo copy, so {rel} wasn't changed: {e}") from e
    change.path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(change.path, change.new_bytes)
    verb = "Created" if change.old_bytes is None else "Updated"
    return f"{verb} {rel}: {change.summary} ({len(change.new_bytes):,} bytes)."


# --- Read-only tools ---

@mcp.tool(structured_output=False, annotations=READS)
def doc_info(
    path: Annotated[str, Field(description="Document path (relative to root or ~/...)")]
) -> str:
    """Inspect a document's metadata and structure (pages, sheets, slides, chapters, cells, outline, attachments)
    without loading its full content."""
    p = _resolve_read(path)
    try:
        return f"{_rel(p)}\n{_doc_info(p)}"
    except (ValueError, OSError) as e:
        raise ToolError(f"{_rel(p)}: {e}") from e


@mcp.tool(structured_output=False, annotations=READS)
def doc_read(
    path: Annotated[str, Field(description="Document path (relative to root or ~/...)")],
    section: Annotated[str, Field(
        description="Optional section: PDF/slide/chapter/cell range ('1-5', '2,4'), sheet name ('Sales'), "
                    "cell range ('Sales!A1:D20' or 'A1:C10'), heading substring, or notebook type ('code'/'markdown')"
    )] = "",
    start: Annotated[int, Field(description="1-based start page/row/slide/block/cell when section is omitted")] = 1,
    max_items: Annotated[int, Field(description="Max pages/rows/slides/blocks/cells to read (0 = default)")] = 0,
) -> str:
    """Extract readable text, Markdown tables, slides, chapters, or notebook cells from a document."""
    p = _resolve_read(path)
    try:
        text, note = _doc_read(p, section=section, start=start, max_items=max_items)
    except (ValueError, OSError) as e:
        raise ToolError(f"{_rel(p)}: {e}") from e
    header = f"{_rel(p)} ({note})"
    if len(text) > MAX_READ_CHARS:
        cut = len(text) - MAX_READ_CHARS
        text = (
            f"{text[:MAX_READ_CHARS]}\n\n"
            f"...[{cut:,} characters cut; pass section or start/max_items to read specific pages, sheets, rows, or slides]"
        )
    return f"{header}\n{text}"


@mcp.tool(structured_output=False, annotations=READS)
def doc_render(
    path: Annotated[str, Field(description="Document path (.pdf, .epub, .pages, .numbers, .key)")],
    pages: Annotated[str, Field(description="1-based page numbers/ranges, e.g. '1' or '1-3' (max 4 per call)")] = "1",
) -> list:
    """Render document pages to PNG images for visual inspection (great for scanned PDFs, charts, and layouts)."""
    p = _resolve_read(path)
    try:
        rendered = render_pages(p, pages=pages)
    except (ValueError, OSError) as e:
        raise ToolError(f"{_rel(p)}: {e}") from e
    out: list = [f"{_rel(p)}: rendered {len(rendered)} page(s) ({', '.join(n for _, _, n in rendered)})"]
    for _, data, _ in rendered:
        out.append(Image(data=data, format="png"))
    return out


# --- Write / edit / convert tools (with MCP elicitation) ---

def _plan_create(path: str, content: str, title: str = "") -> DocChange:
    p = _resolve_write(path, must_exist=False)
    ext = p.suffix.lower()
    if ext not in (CREATABLE_EXTENSIONS | {".md", ".txt", ".html", ".htm"}):
        raise ToolError(
            f"{_rel(p)}: creating {ext or 'files without extension'} isn't supported; "
            f"supported: {', '.join(sorted(CREATABLE_EXTENSIONS))}"
        )
    try:
        new_bytes = build_document(ext, content, title=title)
    except (ValueError, OSError) as e:
        raise ToolError(f"{_rel(p)}: {e}") from e
    old_bytes = _read_existing(p)
    summary = f"create {ext.lstrip('.').upper()}" if old_bytes is None else f"replace {ext.lstrip('.').upper()}"
    return DocChange(p, old_bytes, new_bytes, summary, _make_preview(p, old_bytes, new_bytes))


def _ask_create(change: Annotated[DocChange, Resolve(_plan_create)]) -> Elicit[Approval]:
    return _ask_change(change)


@mcp.tool(structured_output=False, annotations=WRITES)
def doc_create(
    path: Annotated[str, Field(description="Target file path; extension picks format (.pdf, .docx, .xlsx, .pptx, .odt, .ods, .odp, .epub, .rtf, .doc, .eml, .ipynb, .csv, .tsv, .webarchive)")],
    content: Annotated[str, Field(description="Markdown text (or structured JSON for spreadsheets/slides/email/notebooks)")],
    change: Annotated[DocChange, Resolve(_plan_create)],
    approval: Annotated[ElicitationResult[Approval], Resolve(_ask_create)],
    title: Annotated[str, Field(description="Optional document title metadata / cover heading")] = "",
) -> str:
    """Create or overwrite a document from Markdown or structured JSON. Shows a preview and asks for approval."""
    return _apply(change, approval)


def _plan_edit(
    path: str,
    action: Literal["replace", "append", "set", "delete", "extract", "rotate", "add_sheet"],
    section: str = "",
    old_text: str = "",
    new_text: str = "",
    content: str = "",
    value: str = "",
    replace_all: bool = False,
) -> DocChange:
    p = _resolve_write(path, must_exist=True)
    ext = p.suffix.lower()
    if ext not in EDITABLE_EXTENSIONS:
        raise ToolError(
            f"{_rel(p)}: editing {ext} in place isn't supported; supported: {', '.join(sorted(EDITABLE_EXTENSIONS))}"
        )
    old_bytes = _read_existing(p)
    try:
        new_bytes, summary = edit_document(
            p, action, section=section, old_text=old_text, new_text=new_text,
            content=content, value=value, replace_all=replace_all,
        )
    except (ValueError, OSError) as e:
        raise ToolError(f"{_rel(p)}: {e}") from e
    if new_bytes == old_bytes:
        raise ToolError(f"No change needed: {_rel(p)} is unchanged.")
    return DocChange(p, old_bytes, new_bytes, summary, _make_preview(p, old_bytes, new_bytes))


def _ask_edit(change: Annotated[DocChange, Resolve(_plan_edit)]) -> Elicit[Approval]:
    return _ask_change(change)


@mcp.tool(structured_output=False, annotations=WRITES)
def doc_edit(
    path: Annotated[str, Field(description="Existing document to edit (.docx, .xlsx, .pptx, .pdf, .odt, .ods, .odp, .rtf, .epub, .eml, .ipynb, .csv, .tsv)")],
    action: Annotated[Literal["replace", "append", "set", "delete", "extract", "rotate", "add_sheet"], Field(
        description="replace (old_text->new_text), append (add text/rows/slides/pages/cells), "
                    "set (cell/range like 'Sales!B3', slide notes, or notebook cell), "
                    "delete (pages/slides/rows/sheets/cells/paragraphs via section or old_text), "
                    "extract (PDF keep pages), rotate (PDF degrees in value), add_sheet (XLSX sheet name in section)"
    )],
    change: Annotated[DocChange, Resolve(_plan_edit)],
    approval: Annotated[ElicitationResult[Approval], Resolve(_ask_edit)],
    section: Annotated[str, Field(description="Target page/slide/cell/row range, sheet name, or cell ref (e.g. 'Sales!B3', '2-4')")] = "",
    old_text: Annotated[str, Field(description="Text to find for 'replace' or 'delete'")] = "",
    new_text: Annotated[str, Field(description="Replacement text for 'replace'")] = "",
    content: Annotated[str, Field(description="Markdown/JSON/rows content for 'append' or 'set'")] = "",
    value: Annotated[str, Field(description="Single value (e.g. cell value, rotation degrees, slide notes) for 'set'/'rotate'")] = "",
    replace_all: Annotated[bool, Field(description="Replace every match instead of requiring a unique match")] = False,
) -> str:
    """Edit an existing document in place. Shows a diff/preview and asks for approval."""
    return _apply(change, approval)


def _parse_sources(source: str) -> list[str]:
    s = (source or "").strip()
    if not s:
        raise ToolError("source is empty")
    if s.startswith("["):
        try:
            items = json.loads(s)
            if isinstance(items, list) and all(isinstance(x, str) for x in items):
                return [x.strip() for x in items if x.strip()]
        except json.JSONDecodeError:
            pass
    # Only split on ',' if the whole string isn't itself an existing file (filenames can contain commas).
    candidate = _on_disk(s)
    if candidate.exists() or find_file(candidate):
        return [s]
    if "," in s:
        parts = [part.strip() for part in s.split(",") if part.strip()]
        if len(parts) > 1:
            return parts
    return [s]


def _plan_convert(source: str, target: str, pages: str = "") -> DocChange:
    raw_sources = _parse_sources(source)
    src_paths = []
    for item in raw_sources:
        p = _resolve_read(item, allow_text=True)
        if not is_document(p) and p.suffix.lower() not in (".md", ".txt", ".html", ".htm"):
            raise ToolError(f"{_rel(p)}: unsupported source format for conversion")
        src_paths.append(p)
    dst = _resolve_write(target, must_exist=False)
    tgt_ext = dst.suffix.lower()
    if tgt_ext not in (CREATABLE_EXTENSIONS | {".md", ".txt", ".html", ".htm", ".json"}):
        raise ToolError(f"{_rel(dst)}: unsupported target format {tgt_ext or '(none)'}")
    try:
        new_bytes, summary = convert_document(src_paths, tgt_ext, pages=pages)
    except (ValueError, OSError) as e:
        raise ToolError(f"conversion failed: {e}") from e
    old_bytes = _read_existing(dst)
    return DocChange(dst, old_bytes, new_bytes, summary, _make_preview(dst, old_bytes, new_bytes))


def _ask_convert(change: Annotated[DocChange, Resolve(_plan_convert)]) -> Elicit[Approval]:
    return _ask_change(change)


@mcp.tool(structured_output=False, annotations=WRITES)
def doc_convert(
    source: Annotated[str, Field(description="Source document path (or comma-separated / JSON list of paths to merge into PDF)")],
    target: Annotated[str, Field(description="Target path; extension picks output format (.pdf, .docx, .xlsx, .pptx, .odt, .ods, .odp, .epub, .rtf, .csv, .tsv, .md, .txt, .html, .json, ...)")],
    change: Annotated[DocChange, Resolve(_plan_convert)],
    approval: Annotated[ElicitationResult[Approval], Resolve(_ask_convert)],
    pages: Annotated[str, Field(description="Optional page/slide/sheet/range to extract (e.g. '1-3,5', 'Summary', or 'Summary!A1:D10')")] = "",
) -> str:
    """Convert a document to another format, extract/split PDF pages, or merge multiple documents into one PDF."""
    return _apply(change, approval)


if __name__ == "__main__":
    mcp.run()
