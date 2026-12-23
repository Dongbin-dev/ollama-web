"""Shared constants, format detection, security checks, and parsing helpers for document formats."""

import io
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
import zlib
from html.parser import HTMLParser
from pathlib import Path

MAX_FILE_BYTES = 100_000_000
MAX_ZIP_UNCOMPRESSED = 150_000_000
MAX_ZIP_ENTRIES = 10_000
MAX_PAGES = 300
MAX_ROWS = 2000
MAX_RENDER_PAGES = 4
MAX_RENDER_SIDE = 1568

PDF_EXTENSIONS = frozenset({".pdf"})
WORD_EXTENSIONS = frozenset({".docx", ".doc", ".rtf", ".rtfd"})
SHEET_EXTENSIONS = frozenset({".xlsx", ".xls", ".ods", ".csv", ".tsv"})
SLIDE_EXTENSIONS = frozenset({".pptx", ".ppt", ".odp"})
ODF_TEXT_EXTENSIONS = frozenset({".odt"})
IWORK_EXTENSIONS = frozenset({".pages", ".numbers", ".key"})
EBOOK_EXTENSIONS = frozenset({".epub"})
EMAIL_EXTENSIONS = frozenset({".eml", ".msg"})
WEBARCHIVE_EXTENSIONS = frozenset({".webarchive"})
NOTEBOOK_EXTENSIONS = frozenset({".ipynb"})

BUNDLE_EXTENSIONS = frozenset({".pages", ".numbers", ".key", ".rtfd"})

ALL_DOC_EXTENSIONS = (
    PDF_EXTENSIONS | WORD_EXTENSIONS | SHEET_EXTENSIONS | SLIDE_EXTENSIONS
    | ODF_TEXT_EXTENSIONS | IWORK_EXTENSIONS | EBOOK_EXTENSIONS | EMAIL_EXTENSIONS
    | WEBARCHIVE_EXTENSIONS | NOTEBOOK_EXTENSIONS
)

# Binary/archive/bundle formats that code.py's read_file extracts text from (plain text formats like .csv, .tsv,
# .eml, .ipynb stay raw lines in code.py so edit_file can patch them directly).
BINARY_DOC_EXTENSIONS = ALL_DOC_EXTENSIONS - {".csv", ".tsv", ".eml", ".ipynb"}

CREATABLE_EXTENSIONS = frozenset({
    ".pdf", ".docx", ".doc", ".rtf", ".odt", ".xlsx", ".ods", ".csv", ".tsv",
    ".pptx", ".odp", ".epub", ".eml", ".webarchive", ".ipynb",
})

EDITABLE_EXTENSIONS = frozenset({
    ".pdf", ".docx", ".rtf", ".odt", ".xlsx", ".ods", ".csv", ".tsv",
    ".pptx", ".odp", ".epub", ".eml", ".ipynb",
})

RENDERABLE_EXTENSIONS = frozenset({".pdf", ".epub", ".pages", ".numbers", ".key"})

_KEYNOTE_MARKERS = ("Index/Document.iwa", "Index.zip", "index.apxl", "QuickLook/Preview.pdf")


def is_pdf(path) -> bool:
    return Path(path).suffix.lower() == ".pdf"


def safe_bundle_entry(bundle_root: Path, rel_path: str | Path, *, strict: bool = False) -> Path | None:
    """Resolve rel_path inside bundle_root without allowing any symlink to escape bundle_root.

    Returns the resolved Path if it exists and stays inside bundle_root, else None (or raises ValueError
    when strict=True and a symlink escapes the bundle).
    """
    root = Path(bundle_root).resolve()
    parts = Path(rel_path).parts
    cur = Path(bundle_root)
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            if strict:
                raise ValueError(f"{bundle_root.name}: refuses parent traversal inside bundle")
            return None
        cur = cur / part
        if cur.is_symlink():
            try:
                target = cur.resolve()
            except OSError:
                target = None
            if target is None or (target != root and root not in target.parents):
                if strict:
                    raise ValueError(f"{bundle_root.name}: refuses symlink escaping bundle ({cur.name})")
                return None
            # Reject symlinks even inside bundles to prevent symlink loops or unexpected indirection
            if strict:
                raise ValueError(f"{bundle_root.name}: refuses symlink inside bundle ({cur.name})")
            return None
    if not cur.exists():
        return None
    try:
        resolved = cur.resolve()
    except OSError:
        return None
    if resolved != root and root not in resolved.parents:
        if strict:
            raise ValueError(f"{bundle_root.name}: path escapes bundle ({rel_path})")
        return None
    return resolved


def check_bundle_safe(bundle_root: Path) -> None:
    """Reject any symlink inside a bundle directory that could escape bundle_root."""
    root = Path(bundle_root).resolve()
    for dirpath, dirnames, filenames in os.walk(bundle_root, followlinks=False):
        base = Path(dirpath)
        for name in (*dirnames, *filenames):
            fp = base / name
            if fp.is_symlink():
                try:
                    target = fp.resolve()
                except OSError:
                    target = None
                if target is None or (target != root and root not in target.parents):
                    raise ValueError(f"{bundle_root.name}: refuses symlink escaping bundle ({fp.relative_to(bundle_root)})")


def is_keynote(path) -> bool:
    """True only if path exists and is a genuine Apple Keynote presentation (bundle dir or ZIP archive),
    never a PEM/DER/text private key file."""
    p = Path(path)
    if p.suffix.lower() != ".key":
        return False
    try:
        if p.is_dir():
            for m in _KEYNOTE_MARKERS:
                entry = safe_bundle_entry(p, m)
                if entry is not None and entry.is_file():
                    return True
            idx_dir = safe_bundle_entry(p, "Index")
            if idx_dir is not None and idx_dir.is_dir():
                for child in idx_dir.iterdir():
                    if child.suffix.lower() == ".iwa" and not child.is_symlink() and child.is_file():
                        return True
            return False
        if not p.is_file():
            return False
        with open(p, "rb") as f:
            if f.read(4) != b"PK\x03\x04":
                return False
        with zipfile.ZipFile(p, "r") as zf:
            names = set(zf.namelist())
            return any(m in names for m in _KEYNOTE_MARKERS) or any(
                n.startswith("Index/") and n.endswith(".iwa") for n in names
            )
    except (OSError, zipfile.BadZipFile):
        return False


def is_bundle(path) -> bool:
    """True if path is a macOS document package directory (.pages, .numbers, .key, .rtfd)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in BUNDLE_EXTENSIONS:
        return False
    try:
        if not p.is_dir():
            return False
    except OSError:
        return False
    if ext == ".key":
        return is_keynote(p)
    if ext == ".rtfd":
        txt_rtf = safe_bundle_entry(p, "TXT.rtf")
        if txt_rtf is not None and txt_rtf.is_file():
            return True
        return any(
            child.suffix.lower() == ".rtf" and not child.is_symlink() and child.is_file()
            for child in p.iterdir()
        )
    return True


def is_document(path) -> bool:
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in ALL_DOC_EXTENSIONS:
        return False
    if ext == ".key":
        return is_keynote(p)
    return True


def is_binary_document(path) -> bool:
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in BINARY_DOC_EXTENSIONS:
        return False
    if ext == ".key":
        return is_keynote(p)
    return True


def doc_format(path) -> str:
    return Path(path).suffix.lower().lstrip(".")


def check_source(source) -> Path | bytes:
    """Validate path/bytes size and file type; returns Path or bytes."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        if len(data) > MAX_FILE_BYTES:
            raise ValueError(f"document is {len(data) / 1e6:.0f} MB (limit {MAX_FILE_BYTES // 1_000_000} MB)")
        return data
    p = Path(source)
    if not p.exists():
        raise ValueError(f"{p.name}: file does not exist")
    if is_bundle(p):
        check_bundle_safe(p)
        total = 0
        for root, _, files in os.walk(p, followlinks=False):
            for name in files:
                fp = Path(root) / name
                if fp.is_symlink():
                    continue
                try:
                    total += fp.stat().st_size
                except OSError:
                    pass
                if total > MAX_FILE_BYTES:
                    raise ValueError(f"{p.name}: bundle is over {MAX_FILE_BYTES // 1_000_000} MB")
        return p
    if p.is_dir():
        raise ValueError(f"{p.name}: is a folder, not a document")
    if not p.is_file():
        raise ValueError(f"{p.name}: isn't a regular file")
    size = p.stat().st_size
    if size > MAX_FILE_BYTES:
        raise ValueError(f"{p.name}: {size / 1e6:.0f} MB is too large (limit {MAX_FILE_BYTES // 1_000_000} MB)")
    return p


def check_zip_safety(source, limit: int | None = None) -> None:
    """Verify a ZIP archive's entry count, declared size, and actual decompressed bytes stay within limit."""
    cap = MAX_ZIP_UNCOMPRESSED if limit is None else limit
    fp = io.BytesIO(source) if isinstance(source, (bytes, bytearray, memoryview)) else source
    try:
        zf = zipfile.ZipFile(fp, "r")
    except zipfile.BadZipFile as e:
        raise ValueError(f"corrupt or invalid archive: {e}") from e
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise ValueError(f"archive has {len(infos):,} entries (limit {MAX_ZIP_ENTRIES:,})")
        declared = sum(info.file_size for info in infos)
        if declared > cap:
            raise ValueError(f"archive expands to {declared / 1e6:.1f} MB (limit {cap / 1e6:.1f} MB)")
        # Also verify real decompressed bytes in case central-directory file_size headers are spoofed.
        actual = 0
        try:
            for info in infos:
                if info.is_dir():
                    continue
                with zf.open(info, "r") as member:
                    while True:
                        chunk = member.read(65536)
                        if not chunk:
                            break
                        actual += len(chunk)
                        if actual > cap:
                            raise ValueError(f"archive expanded past {cap / 1e6:.1f} MB limit")
        except (zipfile.BadZipFile, RuntimeError, zlib.error, EOFError) as e:
            raise ValueError(f"corrupt or unreadable archive: {e}") from e


def safe_zip_open(source, limit: int | None = None) -> zipfile.ZipFile:
    """Open a ZIP archive from Path or bytes with uncompressed size guard (zip bomb protection)."""
    check_zip_safety(source, limit=limit)
    fp = io.BytesIO(source) if isinstance(source, (bytes, bytearray, memoryview)) else source
    try:
        return zipfile.ZipFile(fp, "r")
    except zipfile.BadZipFile as e:
        raise ValueError(f"corrupt or invalid archive: {e}") from e


def safe_zip_read(zf: zipfile.ZipFile, name: str, limit: int | None = None) -> bytes:
    cap = MAX_ZIP_UNCOMPRESSED if limit is None else limit
    info = zf.getinfo(name)
    if info.file_size > cap:
        raise ValueError(f"{name}: entry too large ({info.file_size / 1e6:.1f} MB)")
    with zf.open(info, "r") as f:
        data = f.read(cap + 1)
    if len(data) > cap:
        raise ValueError(f"{name}: expanded past {cap / 1e6:.1f} MB limit")
    return data


_XML_DANGEROUS = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def safe_xml_fromstring(data: bytes | str) -> ET.Element:
    """Parse XML while rejecting DOCTYPE/ENTITY declarations (XXE / entity-expansion guard)."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    if _XML_DANGEROUS.search(raw[:4096]):
        # Strip benign XHTML DOCTYPEs without ENTITY definitions; reject any <!ENTITY.
        if re.search(rb"<!ENTITY\b", raw, re.IGNORECASE):
            raise ValueError("XML contains ENTITY declarations; refused for safety")
        raw = re.sub(rb"<!DOCTYPE[^>]*>", b"", raw, count=1, flags=re.IGNORECASE | re.DOTALL)
    try:
        return ET.fromstring(raw)
    except ET.ParseError as e:
        raise ValueError(f"malformed XML: {e}") from e


def parse_range(spec: str, total: int, label: str = "item") -> list[int]:
    """Parse 1-based range string like '1-3,5,8-' into sorted unique ints in 1..total."""
    if total <= 0:
        return []
    spec = (spec or "").strip()
    if not spec or spec.lower() == "all":
        return list(range(1, total + 1))
    picked = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, _, hi_s = part.partition("-")
            try:
                lo = int(lo_s.strip()) if lo_s.strip() else 1
                hi = int(hi_s.strip()) if hi_s.strip() else total
            except ValueError:
                raise ValueError(f"invalid {label} range {spec!r}; use e.g. '1-5' or '1,3,5'") from None
            if lo < 1 or hi < lo:
                raise ValueError(f"invalid {label} range {part!r}")
            for i in range(lo, min(hi, total) + 1):
                picked.add(i)
        else:
            try:
                idx = int(part)
            except ValueError:
                raise ValueError(f"invalid {label} number {part!r}; use e.g. '1-5' or '1,3,5'") from None
            if idx < 1 or idx > total:
                raise ValueError(f"{label} {idx} is out of range (1-{total})")
            picked.add(idx)
    if not picked:
        raise ValueError(f"no {label}s in range {spec!r} (document has {total})")
    return sorted(picked)


_A1_RE = re.compile(r"^\$?([A-Za-z]{1,3})\$?(\d+)$")


def col_index(letters: str) -> int:
    n = 0
    for ch in letters.upper():
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n


def col_letter(idx: int) -> str:
    out = []
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out))


def parse_a1(ref: str) -> tuple[int, int]:
    """Parse 'B3' -> (row=3, col=2)."""
    m = _A1_RE.match(ref.strip())
    if not m:
        raise ValueError(f"invalid cell reference {ref!r}; use e.g. 'B3'")
    r = int(m.group(2))
    if r < 1:
        raise ValueError(f"invalid cell reference {ref!r}")
    return r, col_index(m.group(1))


def parse_a1_range(spec: str) -> tuple[int, int, int, int]:
    """Parse 'A1:D20' or 'B3' -> (r1, c1, r2, c2)."""
    spec = spec.strip()
    if ":" in spec:
        a, _, b = spec.partition(":")
        r1, c1 = parse_a1(a)
        r2, c2 = parse_a1(b)
        return min(r1, r2), min(c1, c2), max(r1, r2), max(c1, c2)
    r, c = parse_a1(spec)
    return r, c, r, c


def coerce_cell(val):
    """Coerce a user-supplied cell value into int/float/bool/formula/str for spreadsheets."""
    if val is None or isinstance(val, (int, float, bool)):
        return val
    s = str(val)
    if not s:
        return ""
    if s.startswith("="):
        return s
    if s.startswith("'") and len(s) > 1:  # Excel convention: leading quote forces literal string
        return s[1:]
    low = s.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    stripped = s.strip()
    if re.fullmatch(r"[+-]?(?:0|[1-9]\d*)", stripped):
        try:
            return int(stripped)
        except ValueError:
            pass
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", stripped):
        try:
            return float(stripped)
        except ValueError:
            pass
    return s


def md_table(rows: list[list], max_cols: int = 50) -> str:
    """Render rows as a clean Markdown table."""
    if not rows:
        return "(empty table)"
    width = min(max((len(r) for r in rows), default=0), max_cols)
    if width == 0:
        return "(empty table)"

    def fmt(cell) -> str:
        if cell is None:
            return ""
        s = str(cell).replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ")
        return s.replace("|", "\\|").strip()

    lines = []
    for idx, row in enumerate(rows):
        cells = [fmt(row[c]) if c < len(row) else "" for c in range(width)]
        lines.append("| " + " | ".join(cells) + " |")
        if idx == 0:
            lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    if any(len(r) > max_cols for r in rows):
        lines.append(f"[table truncated to first {max_cols} columns]")
    return "\n".join(lines)


_DOC_CSS = """
body { font-family: -apple-system, Helvetica, Arial, sans-serif; font-size: 11pt; line-height: 1.45; color: #1a1a1a; }
h1 { font-size: 20pt; margin: 0 0 10pt 0; border-bottom: 1pt solid #ccc; padding-bottom: 4pt; }
h2 { font-size: 15pt; margin: 14pt 0 6pt 0; }
h3 { font-size: 12.5pt; margin: 11pt 0 4pt 0; }
p { margin: 0 0 7pt 0; }
ul, ol { margin: 0 0 8pt 18pt; }
li { margin: 2pt 0; }
table { border-collapse: collapse; margin: 8pt 0; width: 100%; font-size: 9.5pt; }
th, td { border: 0.75pt solid #bbb; padding: 4pt 6pt; text-align: left; vertical-align: top; }
th { background: #f2f2f2; font-weight: bold; }
pre { background: #f6f6f6; padding: 6pt 8pt; font-family: Menlo, Courier, monospace; font-size: 9pt; white-space: pre-wrap; }
code { font-family: Menlo, Courier, monospace; font-size: 9.5pt; background: #f2f2f2; padding: 0 2pt; }
blockquote { border-left: 3pt solid #bbb; margin: 6pt 0; padding: 2pt 0 2pt 10pt; color: #444; }
hr { border: none; border-top: 1pt solid #ccc; margin: 12pt 0; }
"""


def md_to_html(md_text: str, title: str = "", css: str = _DOC_CSS) -> str:
    """Convert Markdown text into a complete styled HTML document."""
    import html as _html
    import markdown

    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    safe_title = _html.escape(title or "")
    heading = f"<h1>{safe_title}</h1>\n" if title and not re.match(r"\s*<h1\b", body, re.I) else ""
    return (
        f"<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
        f"<title>{safe_title}</title><style>{css}</style></head>"
        f"<body>{heading}{body}</body></html>"
    )


class _DocHTMLParser(HTMLParser):
    SKIP = frozenset({"script", "style", "head", "noscript", "svg", "template"})
    VOID = frozenset({"br", "hr", "img", "meta", "link", "input", "col", "area", "base", "embed", "param", "source", "track", "wbr"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0
        self._pre = 0
        self._in_table = False
        self._rows: list[list[str]] = []
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        if tag == "pre":
            self._pre += 1
            self.parts.append("\n```\n")
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in ("p", "div", "section", "article", "blockquote"):
            self.parts.append("\n\n")
        elif tag == "br":
            self.parts.append("\n")
        elif tag == "hr":
            self.parts.append("\n\n---\n\n")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag == "table":
            self._in_table = True
            self._rows = []
        elif tag == "tr" and self._in_table:
            self._rows.append([])
        elif tag in ("td", "th") and self._in_table:
            self._cell = []

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag == "pre":
            self._pre = max(0, self._pre - 1)
            self.parts.append("\n```\n")
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "blockquote"):
            self.parts.append("\n")
        elif tag in ("td", "th") and self._in_table and self._cell is not None:
            if not self._rows:
                self._rows.append([])
            self._rows[-1].append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "table" and self._in_table:
            self._in_table = False
            rows = [r for r in self._rows if any(r)]
            if rows:
                self.parts.append("\n\n" + md_table(rows) + "\n\n")
            self._rows = []

    def handle_data(self, data):
        if self._skip:
            return
        if self._cell is not None:
            self._cell.append(data)
        elif self._pre:
            self.parts.append(data)
        else:
            self.parts.append(re.sub(r"[ \t\r\n]+", " ", data))


def html_to_text(raw_html: str) -> str:
    """Convert HTML into clean Markdown-flavored plain text."""
    p = _DocHTMLParser()
    p.feed(raw_html)
    p.close()
    text = "".join(p.parts)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_md_blocks(md_text: str) -> list[dict]:
    """Parse Markdown into structured blocks: heading, code, table, ul, ol, quote, hr, para."""
    lines = md_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[dict] = []
    i, n = 0, len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            blocks.append({"type": "code", "lang": lang, "text": "\n".join(code_lines)})
            continue
        # Horizontal rule
        if re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,})", stripped):
            blocks.append({"type": "hr"})
            i += 1
            continue
        # Heading
        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            blocks.append({"type": "heading", "level": len(m.group(1)), "text": m.group(2).strip()})
            i += 1
            continue
        # Markdown table
        if "|" in stripped and i + 1 < n and re.fullmatch(r"[\s|:-]+", lines[i + 1].strip()) and "-" in lines[i + 1]:
            rows = []
            while i < n and "|" in lines[i].strip():
                raw = lines[i].strip()
                if raw.startswith("|"):
                    raw = raw[1:]
                if raw.endswith("|"):
                    raw = raw[:-1]
                cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", raw)]
                rows.append(cells)
                i += 1
            if len(rows) >= 2:
                rows.pop(1)  # drop separator line
            blocks.append({"type": "table", "rows": rows})
            continue
        # Blockquote
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            blocks.append({"type": "quote", "text": "\n".join(q_lines)})
            continue
        # Unordered list
        if re.match(r"^\s*[-*+]\s+", line):
            items = []
            while i < n and re.match(r"^\s*[-*+]\s+", lines[i]):
                m_li = re.match(r"^(\s*)[-*+]\s+(.*)$", lines[i])
                items.append((len(m_li.group(1)) // 2, m_li.group(2).strip()))
                i += 1
            blocks.append({"type": "ul", "items": items})
            continue
        # Ordered list
        if re.match(r"^\s*\d+[.)]\s+", line):
            items = []
            while i < n and re.match(r"^\s*\d+[.)]\s+", lines[i]):
                m_li = re.match(r"^(\s*)\d+[.)]\s+(.*)$", lines[i])
                items.append((len(m_li.group(1)) // 2, m_li.group(2).strip()))
                i += 1
            blocks.append({"type": "ol", "items": items})
            continue
        # Paragraph
        p_lines = []
        while i < n and lines[i].strip() and not (
            lines[i].strip().startswith(("```", "#", ">"))
            or re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,})", lines[i].strip())
            or re.match(r"^\s*[-*+]\s+", lines[i])
            or re.match(r"^\s*\d+[.)]\s+", lines[i])
            or ("|" in lines[i] and i + 1 < n and re.fullmatch(r"[\s|:-]+", lines[i + 1].strip()) and "-" in lines[i + 1])
        ):
            p_lines.append(lines[i].strip())
            i += 1
        blocks.append({"type": "para", "text": " ".join(p_lines)})
    return blocks


_INLINE_RE = re.compile(r"(`[^`]+`|\*\*[^*]+\*\*|__[^_]+__|\*[^*]+\*|_[^_]+_)")


def parse_inline(text: str) -> list[tuple[str, str]]:
    """Split inline markdown into (kind, text) tokens: 'text', 'bold', 'italic', 'code'."""
    out = []
    pos = 0
    for m in _INLINE_RE.finditer(text):
        if m.start() > pos:
            out.append(("text", text[pos:m.start()]))
        tok = m.group(0)
        if tok.startswith("`"):
            out.append(("code", tok[1:-1]))
        elif tok.startswith(("**", "__")):
            out.append(("bold", tok[2:-2]))
        else:
            out.append(("italic", tok[1:-1]))
        pos = m.end()
    if pos < len(text):
        out.append(("text", text[pos:]))
    return out or [("text", text)]


def run_textutil(args: list[str], input_bytes: bytes | None = None, timeout: int = 60) -> bytes:
    """Run macOS textutil, returning stdout bytes; raises ValueError on error or missing tool."""
    textutil = shutil.which("textutil")
    if not textutil:
        raise ValueError("macOS textutil is not available on this system")
    try:
        res = subprocess.run(
            [textutil, *args],
            input=input_bytes,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise ValueError("textutil timed out") from e
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip() or "textutil failed"
        raise ValueError(err)
    return res.stdout


_HTML_TOKEN_RE = re.compile(r"(<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|<[^>]+>)", re.DOTALL)
_HTML_TAG_NAME_RE = re.compile(r"^<\s*(/?)\s*([A-Za-z][A-Za-z0-9:-]*)")


def insert_html_fragment(html_str: str, fragment: str) -> str:
    """Insert an HTML fragment just before </body> (or </html>, else at end) preserving existing markup."""
    for pat in (r"</body>", r"</html>"):
        m = re.search(pat, html_str, re.IGNORECASE)
        if m:
            return html_str[:m.start()] + "\n" + fragment + "\n" + html_str[m.start():]
    return html_str.rstrip() + "\n" + fragment + "\n"


def _html_body_spans(html_str: str):
    """Tokenize HTML/XHTML and return (tokens, spans, unesc_by_tok) for visible body text."""
    import html as _html

    tokens = _HTML_TOKEN_RE.split(html_str)
    skip_tags = {"head", "style", "script", "title"}
    skip_depth: dict[str, int] = {}
    spans: list[tuple[int, int, int]] = []  # (global_start, global_end, token_idx)
    unesc_by_tok: dict[int, str] = {}
    pos = 0

    for idx, tok in enumerate(tokens):
        if not tok:
            continue
        if idx % 2 == 1:  # tag / comment / PI
            m = _HTML_TAG_NAME_RE.match(tok)
            if m:
                closing, name = bool(m.group(1)), m.group(2).lower()
                self_closing = tok.rstrip().endswith("/>")
                if name in skip_tags and not self_closing:
                    if closing:
                        if skip_depth.get(name, 0) > 0:
                            skip_depth[name] -= 1
                    else:
                        skip_depth[name] = skip_depth.get(name, 0) + 1
            continue
        if any(skip_depth.values()):
            continue
        u = _html.unescape(tok)
        unesc_by_tok[idx] = u
        spans.append((pos, pos + len(u), idx))
        pos += len(u)

    return tokens, spans, unesc_by_tok


def count_html_text(html_str: str, old_text: str) -> int:
    """Count occurrences of old_text in visible HTML/XHTML body text (ignoring tags/attributes/head/style/script)."""
    _, spans, unesc_by_tok = _html_body_spans(html_str)
    if not spans:
        return 0
    return "".join(unesc_by_tok[t] for _, _, t in spans).count(old_text)


def replace_html_text(html_str: str, old_text: str, new_text: str, replace_all: bool = False) -> tuple[str, int]:
    """Replace visible text in HTML/XHTML body without mutating tags, attributes, <head>, <style>, or <script>.

    Returns (updated_html, replacements_count). Handles matches spanning inline tags (e.g. <b>...</b>)
    and HTML entities (&amp;, &lt;, etc.) while leaving untouched tokens byte-for-byte intact.
    """
    import html as _html

    tokens, spans, unesc_by_tok = _html_body_spans(html_str)
    if not spans:
        return html_str, 0

    full = "".join(unesc_by_tok[t] for _, _, t in spans)
    matches: list[tuple[int, int]] = []
    search_from = 0
    while True:
        found = full.find(old_text, search_from)
        if found < 0:
            break
        matches.append((found, found + len(old_text)))
        search_from = found + len(old_text)
        if not replace_all:
            break
    if not matches:
        return html_str, 0

    modified_tokens: set[int] = set()
    # Apply from back to front so earlier offsets inside the same or earlier tokens never shift.
    for m_start, m_end in reversed(matches):
        first_written = False
        for s_start, s_end, t_idx in spans:
            if s_end <= m_start or s_start >= m_end:
                continue
            cur = unesc_by_tok[t_idx]
            prefix = cur[:max(0, m_start - s_start)]
            suffix = cur[m_end - s_start:] if m_end < s_end else ""
            if not first_written:
                unesc_by_tok[t_idx] = prefix + new_text + suffix
                first_written = True
            else:
                unesc_by_tok[t_idx] = suffix
            modified_tokens.add(t_idx)

    for t_idx in modified_tokens:
        tokens[t_idx] = _html.escape(unesc_by_tok[t_idx], quote=False)
    return "".join(tokens), len(matches)
