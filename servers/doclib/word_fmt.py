"""Word and rich-text formats: .docx (python-docx), .doc, .rtf, and .rtfd (macOS textutil + fallbacks)."""

import io
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import (
    check_source,
    check_zip_safety,
    count_html_text,
    insert_html_fragment,
    md_table,
    md_to_html,
    parse_inline,
    parse_md_blocks,
    parse_range,
    replace_html_text,
    run_textutil,
)


def _open_docx(source):
    import docx

    src = check_source(source)
    check_zip_safety(src)
    fp = io.BytesIO(src) if isinstance(src, bytes) else str(src)
    try:
        return docx.Document(fp)
    except Exception as e:
        raise ValueError(f"can't read DOCX: {e}") from e


def _iter_docx_blocks(doc):
    """Yield ('p', Paragraph) or ('tbl', Table) in true document body order."""
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield "p", Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield "tbl", Table(child, doc)


def _heading_level(para) -> int:
    name = (para.style.name if para.style else "") or ""
    m = re.match(r"Heading\s*(\d+)", name, re.IGNORECASE)
    if m:
        return min(6, max(1, int(m.group(1))))
    if name.lower() == "title":
        return 1
    return 0


def _table_rows(tbl) -> list[list[str]]:
    rows = []
    for row in tbl.rows:
        cells = []
        seen = set()
        for cell in row.cells:
            # python-docx repeats the same _tc for horizontally merged cells; deduplicate adjacent merges
            tc_id = id(cell._tc)
            if tc_id in seen:
                cells.append("")
                continue
            seen.add(tc_id)
            cells.append(" ".join(p.text.strip() for p in cell.paragraphs if p.text.strip()))
        rows.append(cells)
    return rows


def docx_info(source) -> str:
    src = check_source(source)
    doc = _open_docx(src)
    props = doc.core_properties
    paras = [p for p in doc.paragraphs if p.text.strip()]
    words = sum(len(p.text.split()) for p in paras) + sum(
        len(c.text.split()) for t in doc.tables for r in t.rows for c in r.cells
    )
    headings = []
    for p in doc.paragraphs:
        lvl = _heading_level(p)
        if lvl and p.text.strip():
            headings.append((lvl, p.text.strip()))
    lines = [
        "Format: DOCX",
        f"Paragraphs: {len(paras)} (non-empty) / {len(doc.paragraphs)} total",
        f"Tables: {len(doc.tables)}",
        f"Sections: {len(doc.sections)}",
        f"Words (approx): {words:,}",
    ]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    for attr, label in (("title", "Title"), ("author", "Author"), ("subject", "Subject"),
                        ("created", "Created"), ("modified", "Modified")):
        val = getattr(props, attr, None)
        if val:
            lines.append(f"{label}: {val}")
    if headings:
        lines.append(f"Headings ({len(headings)}):")
        for lvl, text in headings[:40]:
            lines.append(f"  {'  ' * (lvl - 1)}- {text}")
        if len(headings) > 40:
            lines.append(f"  ... ({len(headings) - 40} more headings)")
    return "\n".join(lines)


def docx_read(source, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    doc = _open_docx(source)
    blocks: list[tuple[str, str]] = []  # (heading_context, rendered_text)
    current_heading = ""
    for kind, obj in _iter_docx_blocks(doc):
        if kind == "p":
            txt = obj.text.strip()
            if not txt:
                continue
            lvl = _heading_level(obj)
            if lvl:
                current_heading = txt
                blocks.append((current_heading, f"{'#' * lvl} {txt}"))
            else:
                style_name = (obj.style.name if obj.style else "").lower()
                if "list bullet" in style_name:
                    blocks.append((current_heading, f"- {txt}"))
                elif "list number" in style_name:
                    blocks.append((current_heading, f"1. {txt}"))
                else:
                    blocks.append((current_heading, txt))
        else:
            rows = _table_rows(obj)
            if rows:
                blocks.append((current_heading, md_table(rows)))

    total = len(blocks)
    if total == 0:
        return "(empty DOCX document)", "0 blocks"

    if section:
        # Either a 1-based block range ("1-20") or a heading substring filter ("Summary").
        if re.fullmatch(r"[\d,\-\s]+", section.strip()):
            idxs = parse_range(section, total, "block")
            selected = [blocks[i - 1][1] for i in idxs]
            note = f"{len(selected)} of {total} blocks"
        else:
            needle = section.strip().lower()
            selected = [text for h, text in blocks if needle in h.lower() or needle in text.lower()]
            if not selected:
                raise ValueError(f"no section or text matching {section!r} in DOCX")
            note = f"{len(selected)} matching blocks of {total}"
    else:
        s = max(1, start)
        if s > total:
            return f"[start {s} is past the end; DOCX has {total} blocks]", f"{total} blocks"
        end = min(total, s + max_items - 1) if max_items > 0 else total
        selected = [blocks[i - 1][1] for i in range(s, end + 1)]
        note = f"{total} blocks" if s == 1 and end == total else f"blocks {s}-{end} of {total}"

    return "\n\n".join(selected), note


def _add_inline_runs(para, text: str):
    from docx.shared import Pt

    for kind, chunk in parse_inline(text):
        run = para.add_run(chunk)
        if kind == "bold":
            run.bold = True
        elif kind == "italic":
            run.italic = True
        elif kind == "code":
            run.font.name = "Courier New"
            run.font.size = Pt(9.5)


def _append_md_to_docx(doc, md_text: str):
    from docx.shared import Pt

    for block in parse_md_blocks(md_text):
        btype = block["type"]
        if btype == "heading":
            doc.add_heading(block["text"], level=min(block["level"], 4))
        elif btype == "para":
            p = doc.add_paragraph()
            _add_inline_runs(p, block["text"])
        elif btype == "ul":
            for _, item in block["items"]:
                p = doc.add_paragraph(style="List Bullet")
                _add_inline_runs(p, item)
        elif btype == "ol":
            for _, item in block["items"]:
                p = doc.add_paragraph(style="List Number")
                _add_inline_runs(p, item)
        elif btype == "quote":
            p = doc.add_paragraph()
            run = p.add_run(block["text"])
            run.italic = True
        elif btype == "code":
            p = doc.add_paragraph()
            run = p.add_run(block["text"])
            run.font.name = "Courier New"
            run.font.size = Pt(9)
        elif btype == "table":
            rows = block["rows"]
            if not rows:
                continue
            cols = max(len(r) for r in rows)
            tbl = doc.add_table(rows=len(rows), cols=cols)
            tbl.style = "Table Grid"
            for r_idx, row in enumerate(rows):
                for c_idx in range(cols):
                    cell = tbl.cell(r_idx, c_idx)
                    cell.text = ""
                    p = cell.paragraphs[0]
                    val = row[c_idx] if c_idx < len(row) else ""
                    run = p.add_run(val)
                    if r_idx == 0:
                        run.bold = True
        elif btype == "hr":
            doc.add_paragraph("─" * 40)


def docx_build(content: str, title: str = "") -> bytes:
    import docx

    doc = docx.Document()
    if title:
        doc.core_properties.title = title
        if not re.match(r"^\s*#\s+", content):
            doc.add_heading(title, level=0)
    _append_md_to_docx(doc, content)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _para_all_runs(para):
    """All runs contributing to para.text in exact document order (including runs inside w:hyperlink)."""
    from docx.text.run import Run

    return [Run(r, para) for r in para._p.xpath("w:r | w:hyperlink/w:r")]


def _replace_in_paragraph(para, old_text: str, new_text: str, replace_all: bool) -> int:
    """Replace old_text in para preserving run formatting (including runs inside/after hyperlinks)."""
    if old_text not in para.text:
        return 0
    replaced = 0
    search_from = 0
    while True:
        full = para.text
        idx = full.find(old_text, search_from)
        if idx < 0:
            break
        runs = _para_all_runs(para)
        if not runs:
            break
        joined = "".join(r.text for r in runs)
        if joined != full:
            raise ValueError("paragraph contains unsupported inline XML elements; cannot replace safely without losing formatting")
        end = idx + len(old_text)
        spans, pos = [], 0
        for r in runs:
            spans.append((pos, pos + len(r.text), r))
            pos += len(r.text)
        first_written = False
        for r_start, r_end, r in spans:
            if r_end <= idx or r_start >= end:
                continue
            prefix = r.text[:max(0, idx - r_start)]
            suffix = r.text[max(0, end - r_start):] if r_end > end else ""
            if not first_written:
                r.text = prefix + new_text + suffix
                first_written = True
            else:
                r.text = suffix
        replaced += 1
        search_from = idx + len(new_text)
        if not replace_all:
            break
    return replaced


def _all_docx_paragraphs(doc):
    for p in doc.paragraphs:
        yield p
    for tbl in doc.tables:
        for row in tbl.rows:
            seen = set()
            for cell in row.cells:
                if id(cell._tc) in seen:
                    continue
                seen.add(id(cell._tc))
                for p in cell.paragraphs:
                    yield p
    for sec in doc.sections:
        for p in sec.header.paragraphs:
            yield p
        for p in sec.footer.paragraphs:
            yield p


def docx_edit(source, action: str, *, old_text: str = "", new_text: str = "", content: str = "",
              section: str = "", replace_all: bool = False, **_extra) -> tuple[bytes, str]:
    action = (action or "").strip().lower()
    doc = _open_docx(source)
    if action == "replace":
        if not old_text:
            raise ValueError("replace requires non-empty old_text")
        paras = list(_all_docx_paragraphs(doc))
        total_matches = sum(p.text.count(old_text) for p in paras)
        if total_matches == 0:
            raise ValueError(f"old_text not found in DOCX: {old_text!r}")
        if total_matches > 1 and not replace_all:
            raise ValueError(
                f"old_text appears {total_matches} times in DOCX; pass replace_all=true or include more context"
            )
        done = 0
        for p in paras:
            n = _replace_in_paragraph(p, old_text, new_text, replace_all)
            done += n
            if done and not replace_all:
                break
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue(), f"replaced {done} occurrence(s) in DOCX"
    if action == "append":
        text = content or new_text
        if not text.strip():
            raise ValueError("append requires non-empty content")
        _append_md_to_docx(doc, text)
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue(), "appended Markdown content to DOCX"
    if action == "delete":
        removed = 0
        if section and re.fullmatch(r"[\d,\-\s]+", section.strip()):
            non_empty = [p for p in doc.paragraphs if p.text.strip()]
            idxs = parse_range(section, len(non_empty), "paragraph")
            for i in reversed(idxs):
                el = non_empty[i - 1]._element
                el.getparent().remove(el)
                removed += 1
        elif old_text:
            for p in list(doc.paragraphs):
                if old_text in p.text:
                    el = p._element
                    el.getparent().remove(el)
                    removed += 1
                    if not replace_all:
                        break
        else:
            raise ValueError("delete requires old_text or section (paragraph numbers)")
        if not removed:
            raise ValueError("no matching paragraphs found to delete")
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue(), f"deleted {removed} paragraph(s) from DOCX"
    raise ValueError(f"unsupported DOCX edit action {action!r}; use 'replace', 'append', or 'delete'")


# --- Legacy .doc, .rtf, and .rtfd ---

def _rtf_strip_fallback(raw: bytes) -> str:
    """Minimal pure-Python RTF to plain text fallback when macOS textutil isn't available."""
    text = raw.decode("latin1", errors="replace")
    # Remove header groups like fonttbl, colortbl, stylesheet, info
    text = re.sub(r"\{\\\*?[^{}]*(?:fonttbl|colortbl|stylesheet|pict|object)[^{}]*\}", "", text)
    text = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes([int(m.group(1), 16)]).decode("cp1252", errors="replace"), text)
    text = re.sub(r"\\u(-?\d+)\??", lambda m: chr(int(m.group(1)) & 0xFFFF), text)
    text = re.sub(r"\\(?:par|line)\b\s?", "\n", text)
    text = re.sub(r"\\tab\b\s?", "\t", text)
    text = re.sub(r"\\[a-zA-Z]+-?\d*\s?", "", text)
    text = text.replace("{", "").replace("}", "").replace("\\", "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _rtf_encode_fragment(text: str) -> str:
    """Encode plain text as RTF paragraph escapes (without outer {\\rtf1 ...} wrapper)."""
    out = []
    for ch in text:
        code = ord(ch)
        if ch in ("\\", "{", "}"):
            out.append("\\" + ch)
        elif ch == "\n":
            out.append("\\par\n")
        elif code < 128:
            out.append(ch)
        else:
            signed = code if code < 32768 else code - 65536
            out.append(f"\\u{signed}?")
    return "".join(out)


def _rtf_build_fallback(text: str) -> bytes:
    """Minimal pure-Python RTF writer fallback when textutil isn't available."""
    return ("{\\rtf1\\ansi\\deff0\n" + _rtf_encode_fragment(text) + "\n}").encode("ascii")


def textutil_read(source, fmt_label: str) -> tuple[str, str]:
    """Read .doc, .rtf, or .rtfd text via macOS textutil (with fallbacks)."""
    src = check_source(source)
    if shutil.which("textutil"):
        if isinstance(src, Path):
            raw = run_textutil(["-convert", "txt", "-stdout", "--", str(src)])
        else:
            ext = fmt_label.lower()
            raw = run_textutil(["-format", ext, "-convert", "txt", "-stdin", "-stdout"], input_bytes=src)
        text = raw.decode("utf-8", errors="replace").strip()
    elif fmt_label.lower() == "rtf":
        raw_bytes = src if isinstance(src, bytes) else src.read_bytes()
        text = _rtf_strip_fallback(raw_bytes)
    elif fmt_label.lower() == "doc" and shutil.which("soffice"):
        if isinstance(src, bytes):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "in.doc"
                p.write_bytes(src)
                subprocess.run(["soffice", "--headless", "--convert-to", "txt:Text", "--outdir", tmp, str(p)],
                               check=True, capture_output=True, timeout=60)
                text = (Path(tmp) / "in.txt").read_text(errors="replace").strip()
        else:
            with tempfile.TemporaryDirectory() as tmp:
                subprocess.run(["soffice", "--headless", "--convert-to", "txt:Text", "--outdir", tmp, str(src)],
                               check=True, capture_output=True, timeout=60)
                text = (Path(tmp) / (src.stem + ".txt")).read_text(errors="replace").strip()
    else:
        raise ValueError(f"reading .{fmt_label.lower()} needs macOS textutil or LibreOffice")
    lines = text.splitlines()
    return text or f"(empty {fmt_label.upper()} document)", f"{len(lines)} lines, {len(text.split()):,} words"


def textutil_info(source, fmt_label: str) -> str:
    src = check_source(source)
    text, _ = textutil_read(src, fmt_label)
    lines = [
        f"Format: {fmt_label.upper()}",
        f"Lines: {len(text.splitlines()):,}",
        f"Words (approx): {len(text.split()):,}",
    ]
    if isinstance(src, Path):
        if src.is_dir():
            files = [f.name for f in src.iterdir() if not f.name.startswith(".")]
            lines.append(f"Bundle contents: {', '.join(sorted(files)[:20])}")
        else:
            lines.append(f"Size: {src.stat().st_size:,} bytes")
    return "\n".join(lines)


def rtf_build(content: str, title: str = "") -> bytes:
    if shutil.which("textutil"):
        html = md_to_html(content, title=title).encode("utf-8")
        return run_textutil(["-format", "html", "-convert", "rtf", "-stdin", "-stdout"], input_bytes=html)
    prefix = f"{title}\n\n" if title else ""
    return _rtf_build_fallback(prefix + content)


def doc_legacy_build(content: str, title: str = "") -> bytes:
    html = md_to_html(content, title=title).encode("utf-8")
    return run_textutil(["-format", "html", "-convert", "doc", "-stdin", "-stdout"], input_bytes=html)


def _rtf_to_html(src: Path | bytes) -> str:
    if isinstance(src, Path):
        return run_textutil(["-convert", "html", "-stdout", "--", str(src)]).decode("utf-8", errors="replace")
    return run_textutil(["-format", "rtf", "-convert", "html", "-stdin", "-stdout"], input_bytes=src).decode(
        "utf-8", errors="replace"
    )


def rtf_edit(source, action: str, *, old_text: str = "", new_text: str = "", content: str = "",
             replace_all: bool = False, **_extra) -> tuple[bytes, str]:
    action = (action or "").strip().lower()
    src = check_source(source)
    if action == "replace":
        if not old_text:
            raise ValueError("replace requires non-empty old_text")
        if shutil.which("textutil"):
            html_raw = _rtf_to_html(src)
            total_occ = count_html_text(html_raw, old_text)
            if total_occ == 0:
                raise ValueError(f"old_text not found in RTF: {old_text!r}")
            if total_occ > 1 and not replace_all:
                raise ValueError(f"old_text appears {total_occ} times in RTF; pass replace_all=true or more context")
            updated, done = replace_html_text(html_raw, old_text, new_text, replace_all=replace_all)
            out = run_textutil(["-format", "html", "-convert", "rtf", "-stdin", "-stdout"],
                               input_bytes=updated.encode("utf-8"))
            return out, f"replaced {done} occurrence(s) in RTF"
        plain, _ = textutil_read(src, "rtf")
        count = plain.count(old_text)
        if count == 0:
            raise ValueError(f"old_text not found in RTF: {old_text!r}")
        if count > 1 and not replace_all:
            raise ValueError(f"old_text appears {count} times in RTF; pass replace_all=true or more context")
        updated = plain.replace(old_text, new_text, -1 if replace_all else 1)
        return rtf_build(updated), f"replaced {count if replace_all else 1} occurrence(s) in RTF"
    if action == "append":
        text = content or new_text
        if not text.strip():
            raise ValueError("append requires non-empty content")
        if shutil.which("textutil"):
            import markdown

            html_raw = _rtf_to_html(src)
            frag = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
            updated = insert_html_fragment(html_raw, frag)
            out = run_textutil(["-format", "html", "-convert", "rtf", "-stdin", "-stdout"],
                               input_bytes=updated.encode("utf-8"))
            return out, "appended content to RTF"
        # Pure-Python fallback: insert before the final closing '}' so existing RTF formatting stays intact.
        raw_bytes = src if isinstance(src, bytes) else src.read_bytes()
        close_idx = raw_bytes.rfind(b"}")
        if close_idx >= 0:
            frag = ("\n\\par\n{\\pard\\plain " + _rtf_encode_fragment(text) + "}\n").encode("ascii")
            return raw_bytes[:close_idx] + frag + raw_bytes[close_idx:], "appended content to RTF"
        plain, _ = textutil_read(src, "rtf")
        return rtf_build((plain + "\n\n" + text).strip()), "appended content to RTF"
    raise ValueError(f"unsupported RTF edit action {action!r}; use 'replace' or 'append'")
