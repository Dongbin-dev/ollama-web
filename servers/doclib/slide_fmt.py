"""Presentation formats: .pptx (python-pptx) and legacy .ppt (pure-Python OLE2/MS-PPT record parser)."""

import io
import json
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from . import check_source, check_zip_safety, md_table, parse_md_blocks, parse_range


def parse_slides_content(content: str, title: str = "") -> list[dict]:
    """Parse JSON or Markdown into a list of slide dicts: {title, bullets, body, table, notes}."""
    text = (content or "").strip()
    if not text:
        return [{"title": title or "Untitled", "bullets": [], "body": "", "table": [], "notes": ""}]
    if text[0] in ("{", "["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if data is not None:
            raw_slides = data.get("slides") if isinstance(data, dict) else data
            if isinstance(raw_slides, list) and raw_slides and all(isinstance(s, dict) for s in raw_slides):
                slides = []
                for s in raw_slides:
                    bullets = s.get("bullets") or []
                    norm_bullets = [
                        (b[0], str(b[1])) if isinstance(b, (list, tuple)) and len(b) == 2 else (0, str(b))
                        for b in bullets
                    ]
                    slides.append({
                        "title": str(s.get("title") or ""),
                        "bullets": norm_bullets,
                        "body": str(s.get("body") or ""),
                        "table": s.get("table") or [],
                        "notes": str(s.get("notes") or ""),
                    })
                return slides

    # Markdown: split on '---' rules if present, otherwise on top-level/second-level headings.
    blocks = parse_md_blocks(text)
    has_hr = any(b["type"] == "hr" for b in blocks)
    groups: list[list[dict]] = [[]]
    for b in blocks:
        if has_hr and b["type"] == "hr":
            if groups[-1]:
                groups.append([])
            continue
        if not has_hr and b["type"] == "heading" and b["level"] <= 2 and groups[-1]:
            groups.append([b])
            continue
        groups[-1].append(b)

    slides = []
    for grp in groups:
        if not grp:
            continue
        slide = {"title": "", "bullets": [], "body": "", "table": [], "notes": ""}
        body_parts, notes_parts = [], []
        for b in grp:
            bt = b["type"]
            if bt == "heading" and not slide["title"]:
                slide["title"] = b["text"]
            elif bt == "heading":
                body_parts.append(b["text"])
            elif bt in ("ul", "ol"):
                slide["bullets"].extend(b["items"])
            elif bt == "table" and not slide["table"]:
                slide["table"] = b["rows"]
            elif bt == "quote":
                q = b["text"].strip()
                if re.match(r"^notes?\s*:", q, re.IGNORECASE):
                    notes_parts.append(re.sub(r"^notes?\s*:\s*", "", q, flags=re.IGNORECASE))
                else:
                    body_parts.append(q)
            elif bt == "code":
                body_parts.append(b["text"])
            elif bt == "para":
                if re.match(r"^notes?\s*:", b["text"], re.IGNORECASE):
                    notes_parts.append(re.sub(r"^notes?\s*:\s*", "", b["text"], flags=re.IGNORECASE))
                else:
                    body_parts.append(b["text"])
        slide["body"] = "\n\n".join(body_parts)
        slide["notes"] = "\n".join(notes_parts)
        slides.append(slide)
    if title and slides and not slides[0]["title"]:
        slides[0]["title"] = title
    return slides or [{"title": title or "Untitled", "bullets": [], "body": text, "table": [], "notes": ""}]


# --- PPTX ---

def _open_pptx(source):
    from pptx import Presentation

    src = check_source(source)
    check_zip_safety(src)
    fp = io.BytesIO(src) if isinstance(src, bytes) else str(src)
    try:
        return Presentation(fp)
    except Exception as e:
        raise ValueError(f"can't read PPTX: {e}") from e


def _iter_shapes(shapes):
    """Yield leaf shapes, recursing into group shapes."""
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(shape.shapes)
        else:
            yield shape


def _slide_title(slide) -> str:
    if slide.shapes.title and slide.shapes.title.text.strip():
        return " ".join(slide.shapes.title.text.split())
    for shape in _iter_shapes(slide.shapes):
        if shape.has_text_frame and shape.text_frame.text.strip():
            return " ".join(shape.text_frame.text.strip().splitlines()[0].split())[:80]
    return "(untitled)"


def _extract_slide_text(slide, index: int, total: int) -> str:
    parts = [f"--- slide {index} of {total}: {_slide_title(slide)} ---"]
    title_shape = slide.shapes.title
    for shape in _iter_shapes(slide.shapes):
        if shape == title_shape:
            continue
        if shape.has_table:
            rows = [
                [" ".join(cell.text.split()) for cell in row.cells]
                for row in shape.table.rows
            ]
            if any(any(r) for r in rows):
                parts.append(md_table(rows))
        elif shape.has_text_frame:
            lines = []
            for p in shape.text_frame.paragraphs:
                txt = p.text.strip()
                if not txt:
                    continue
                indent = "  " * (p.level or 0)
                lines.append(f"{indent}- {txt}" if (p.level or 0) > 0 else txt)
            if lines:
                parts.append("\n".join(lines))
    if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
        notes = slide.notes_slide.notes_text_frame.text.strip()
        if notes:
            parts.append(f"Notes: {notes}")
    return "\n\n".join(parts)


def pptx_info(source) -> str:
    src = check_source(source)
    prs = _open_pptx(src)
    props = prs.core_properties
    slides = list(prs.slides)
    w_in = prs.slide_width / 914400 if prs.slide_width else 0
    h_in = prs.slide_height / 914400 if prs.slide_height else 0
    lines = [
        "Format: PPTX",
        f"Slides: {len(slides)}",
        f"Slide size: {w_in:.2f} x {h_in:.2f} in",
    ]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    for attr, label in (("title", "Title"), ("author", "Author"), ("subject", "Subject")):
        if val := getattr(props, attr, None):
            lines.append(f"{label}: {val}")
    if slides:
        lines.append("Slide outline:")
        for i, sl in enumerate(slides[:60], 1):
            has_notes = bool(sl.has_notes_slide and sl.notes_slide.notes_text_frame and sl.notes_slide.notes_text_frame.text.strip())
            tables = sum(1 for sh in _iter_shapes(sl.shapes) if sh.has_table)
            extras = []
            if tables:
                extras.append(f"{tables} table{'s' if tables > 1 else ''}")
            if has_notes:
                extras.append("notes")
            tag = f" [{', '.join(extras)}]" if extras else ""
            lines.append(f"  {i}. {_slide_title(sl)}{tag}")
        if len(slides) > 60:
            lines.append(f"  ... ({len(slides) - 60} more slides)")
    return "\n".join(lines)


def pptx_read(source, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    prs = _open_pptx(source)
    slides = list(prs.slides)
    total = len(slides)
    if total == 0:
        return "(empty PPTX presentation)", "0 slides"
    if section:
        if re.fullmatch(r"[\d,\-\s]+", section.strip()):
            picked = parse_range(section, total, "slide")
        else:
            needle = section.strip().lower()
            picked = [i for i, sl in enumerate(slides, 1) if needle in _slide_title(sl).lower()]
            if not picked:
                raise ValueError(f"no slide title matching {section!r} in PPTX")
    else:
        s = max(1, start)
        if s > total:
            return f"[start {s} is past the end; PPTX has {total} slides]", f"{total} slides"
        end = min(total, s + max_items - 1) if max_items > 0 else total
        picked = list(range(s, end + 1))
    out = [_extract_slide_text(slides[i - 1], i, total) for i in picked]
    note = f"{total} slide{'' if total == 1 else 's'}" if len(picked) == total else f"{len(picked)} of {total} slides"
    return "\n\n".join(out), note


def _add_slide_to_prs(prs, slide_data: dict, is_cover: bool = False):
    from pptx.util import Inches, Pt

    layouts = prs.slide_layouts
    layout_idx = 0 if is_cover and len(layouts) > 0 else (1 if len(layouts) > 1 else 0)
    slide = prs.slides.add_slide(layouts[layout_idx])
    if slide.shapes.title:
        slide.shapes.title.text = slide_data.get("title") or ""
    body_ph = slide.placeholders[1] if len(slide.placeholders) > 1 else None
    bullets = slide_data.get("bullets") or []
    body = (slide_data.get("body") or "").strip()
    table = slide_data.get("table") or []

    if is_cover and body_ph and body and not bullets and not table:
        body_ph.text = body
    elif body_ph and (bullets or body) and not table:
        tf = body_ph.text_frame
        tf.clear()
        first = True
        if body:
            for para_text in body.split("\n\n"):
                p = tf.paragraphs[0] if first else tf.add_paragraph()
                first = False
                p.text = para_text
                p.font.size = Pt(18)
        for lvl, item in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.text = item
            p.level = min(lvl, 4)
            p.font.size = Pt(max(14, 18 - 2 * min(lvl, 2)))
    elif table:
        # Remove empty body placeholder so it doesn't overlap the table
        if body_ph is not None and not bullets and not body:
            sp = body_ph._element
            sp.getparent().remove(sp)
        rows_n = len(table)
        cols_n = max(len(r) for r in table)
        top = Inches(1.6 if not (bullets or body) else 3.8)
        height = Inches(min(5.0, 0.45 * rows_n + 0.4))
        tbl_shape = slide.shapes.add_table(rows_n, cols_n, Inches(0.6), top, Inches(12.1), height)
        tbl = tbl_shape.table
        for r_idx, row in enumerate(table):
            for c_idx in range(cols_n):
                cell = tbl.cell(r_idx, c_idx)
                cell.text = str(row[c_idx]) if c_idx < len(row) else ""
                for p in cell.text_frame.paragraphs:
                    p.font.size = Pt(13)
                    if r_idx == 0:
                        p.font.bold = True
        if bullets or body:
            tx = slide.shapes.add_textbox(Inches(0.6), Inches(1.5), Inches(12.1), Inches(2.1))
            tf = tx.text_frame
            tf.word_wrap = True
            first = True
            if body:
                tf.paragraphs[0].text = body
                first = False
            for lvl, item in bullets:
                p = tf.paragraphs[0] if first else tf.add_paragraph()
                first = False
                p.text = f"• {item}"
                p.level = min(lvl, 4)
                p.font.size = Pt(15)
    elif body_ph is None and (bullets or body):
        tx = slide.shapes.add_textbox(Inches(0.6), Inches(1.5), Inches(12.1), Inches(5.3))
        tf = tx.text_frame
        tf.word_wrap = True
        lines = ([body] if body else []) + [f"• {item}" for _, item in bullets]
        tf.text = "\n".join(lines)

    if notes := (slide_data.get("notes") or "").strip():
        slide.notes_slide.notes_text_frame.text = notes


def pptx_build(content: str, title: str = "") -> bytes:
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    if title:
        prs.core_properties.title = title
    slides = parse_slides_content(content, title=title)
    for idx, sl in enumerate(slides):
        is_cover = idx == 0 and not sl["bullets"] and not sl["table"] and len(sl["body"]) < 200
        _add_slide_to_prs(prs, sl, is_cover=is_cover)
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _replace_in_tf_para(para, old_text: str, new_text: str, replace_all: bool) -> int:
    if old_text not in para.text:
        return 0
    replaced = 0
    search_from = 0
    while True:
        full = para.text
        idx = full.find(old_text, search_from)
        if idx < 0:
            break
        # Walk content_children (a:r, a:fld, a:br) in exact _Paragraph.text order so soft breaks/fields don't shift offsets.
        children = list(para._element.content_children)
        if not children:
            break
        end = idx + len(old_text)
        spans, pos = [], 0
        for elm in children:
            txt = elm.text
            spans.append((pos, pos + len(txt), elm, txt))
            pos += len(txt)
        first_written = False
        for r_start, r_end, elm, txt in spans:
            if r_end <= idx or r_start >= end:
                continue
            tag = elm.tag.rsplit("}", 1)[-1]
            if tag == "br":
                # Soft line break; remove if wholly inside replaced span, else keep
                if idx <= r_start and r_end <= end:
                    elm.getparent().remove(elm)
                continue
            prefix = txt[:max(0, idx - r_start)]
            suffix = txt[max(0, end - r_start):] if r_end > end else ""
            new_val = (prefix + new_text + suffix) if not first_written else suffix
            if tag == "r":
                elm.text = new_val
            elif tag == "fld" and elm.t is not None:
                elm.t.text = new_val
            first_written = True
        replaced += 1
        search_from = idx + len(new_text)
        if not replace_all:
            break
    return replaced


def _slide_paragraphs(slide):
    for shape in _iter_shapes(slide.shapes):
        if shape.has_text_frame:
            yield from shape.text_frame.paragraphs
        if shape.has_table:
            for row in shape.table.rows:
                for cell in row.cells:
                    yield from cell.text_frame.paragraphs
    if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
        yield from slide.notes_slide.notes_text_frame.paragraphs


def _delete_pptx_slide(prs, slide_index_0: int):
    sld_id_lst = prs.slides._sldIdLst
    sld_id = list(sld_id_lst)[slide_index_0]
    r_id = sld_id.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
    if r_id:
        prs.part.drop_rel(r_id)
    sld_id_lst.remove(sld_id)


def pptx_edit(source, action: str, *, section: str = "", old_text: str = "", new_text: str = "",
              content: str = "", value: str = "", replace_all: bool = False, **_extra) -> tuple[bytes, str]:
    action = (action or "").strip().lower()
    prs = _open_pptx(source)
    slides = list(prs.slides)
    total = len(slides)
    if action == "replace":
        if not old_text:
            raise ValueError("replace requires non-empty old_text")
        picked = parse_range(section, total, "slide") if section else list(range(1, total + 1))
        paras = [p for i in picked for p in _slide_paragraphs(slides[i - 1])]
        total_occ = sum(p.text.count(old_text) for p in paras)
        if total_occ == 0:
            raise ValueError(f"old_text not found in PPTX: {old_text!r}")
        if total_occ > 1 and not replace_all:
            raise ValueError(f"old_text appears {total_occ} times in PPTX; pass replace_all=true or narrow with section")
        done = 0
        for p in paras:
            done += _replace_in_tf_para(p, old_text, new_text, replace_all)
            if done and not replace_all:
                break
        summary = f"replaced {done} occurrence(s) in PPTX"
    elif action == "append":
        raw = content or new_text
        if not raw.strip():
            raise ValueError("append requires slide content (Markdown or JSON)")
        new_slides = parse_slides_content(raw)
        for sl in new_slides:
            _add_slide_to_prs(prs, sl)
        summary = f"appended {len(new_slides)} slide(s) (now {len(prs.slides)} slides)"
    elif action in ("set", "set_notes"):
        if not section:
            raise ValueError("set requires section with slide number(s), e.g. '2'")
        picked = parse_range(section, total, "slide")
        notes_text = value if value != "" else content
        for i in picked:
            slides[i - 1].notes_slide.notes_text_frame.text = notes_text
        summary = f"updated speaker notes on slide(s) {section}"
    elif action == "delete":
        if not section:
            raise ValueError("delete requires section with slide number(s), e.g. '3' or '2-4'")
        picked = parse_range(section, total, "slide")
        if len(picked) >= total:
            raise ValueError("can't delete every slide of a presentation")
        for i in reversed(picked):
            _delete_pptx_slide(prs, i - 1)
        summary = f"deleted {len(picked)} slide(s) ({section}; now {len(prs.slides)} slides)"
    else:
        raise ValueError(f"unsupported PPTX edit action {action!r}; use 'replace', 'append', 'set', or 'delete'")
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue(), summary


# --- Legacy PPT (pure-Python OLE2 / MS-PPT record parser) ---

_RT_SLIDE = 0x03EE          # 1006 SlideContainer
_RT_NOTES = 0x03F0          # 1008 NotesContainer
_RT_FONT_COLLECTION = 0x07D5  # 2005 FontCollection (skip font names)
_RT_TEXT_CHARS = 0x0FA0     # 4000 TextCharsAtom (UTF-16LE)
_RT_TEXT_BYTES = 0x0FA8     # 4008 TextBytesAtom (Latin-1 / CP1252)


def _walk_ppt_records(data: bytes, start: int, end: int, bucket: list[str], buckets: list[list[str]],
                      in_skip: bool = False, depth: int = 0):
    if depth > 32:
        return
    pos = start
    while pos + 8 <= end:
        ver_inst, rec_type, rec_len = struct.unpack_from("<HHI", data, pos)
        rec_ver = ver_inst & 0x000F
        body_start = pos + 8
        body_end = min(end, body_start + rec_len)
        if rec_len > end - body_start:
            break
        if rec_ver == 0x000F:  # container
            skip = in_skip or rec_type == _RT_FONT_COLLECTION
            if rec_type == _RT_SLIDE:
                sub: list[str] = []
                _walk_ppt_records(data, body_start, body_end, sub, buckets, skip, depth + 1)
                if sub:
                    buckets.append(sub)
            elif rec_type == _RT_NOTES:
                sub = []
                _walk_ppt_records(data, body_start, body_end, sub, buckets, skip, depth + 1)
                if sub and buckets:
                    buckets[-1].append("Notes: " + " ".join(sub))
            else:
                _walk_ppt_records(data, body_start, body_end, bucket, buckets, skip, depth + 1)
        elif not in_skip:
            if rec_type == _RT_TEXT_CHARS:
                txt = data[body_start:body_end].decode("utf-16le", errors="replace")
                txt = txt.replace("\r", "\n").replace("\x0b", "\n").strip()
                if txt:
                    bucket.append(txt)
            elif rec_type == _RT_TEXT_BYTES:
                txt = data[body_start:body_end].decode("cp1252", errors="replace")
                txt = txt.replace("\r", "\n").replace("\x0b", "\n").strip()
                if txt:
                    bucket.append(txt)
        pos = body_end


def _ppt_extract_slides(source) -> list[str]:
    import olefile

    src = check_source(source)
    fp = io.BytesIO(src) if isinstance(src, bytes) else str(src)
    if not olefile.isOleFile(fp):
        raise ValueError("not a valid legacy PowerPoint (.ppt) OLE2 file")
    if isinstance(fp, io.BytesIO):
        fp.seek(0)
    with olefile.OleFileIO(fp) as ole:
        if not ole.exists("PowerPoint Document"):
            raise ValueError("OLE2 file has no 'PowerPoint Document' stream")
        stream = ole.openstream("PowerPoint Document").read()
    loose: list[str] = []
    buckets: list[list[str]] = []
    _walk_ppt_records(stream, 0, len(stream), loose, buckets)
    slides = ["\n".join(b) for b in buckets if b]
    if not slides and loose:
        slides = ["\n\n".join(loose)]
    if not slides and shutil.which("soffice"):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "in.ppt"
            p.write_bytes(src if isinstance(src, bytes) else Path(src).read_bytes())
            subprocess.run(["soffice", "--headless", "--convert-to", "pptx", "--outdir", tmp, str(p)],
                           check=True, capture_output=True, timeout=60)
            converted = Path(tmp) / "in.pptx"
            if converted.exists():
                text, _ = pptx_read(converted)
                return [text]
    return slides


def ppt_info(source) -> str:
    src = check_source(source)
    slides = _ppt_extract_slides(src)
    lines = ["Format: PPT (legacy PowerPoint)", f"Slides (extracted): {len(slides)}"]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    for i, sl in enumerate(slides[:40], 1):
        first = (sl.splitlines() or ["(untitled)"])[0][:80]
        lines.append(f"  {i}. {first}")
    return "\n".join(lines)


def ppt_read(source, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    slides = _ppt_extract_slides(source)
    total = len(slides)
    if total == 0:
        return "(no extractable text found in legacy .ppt)", "0 slides"
    if section:
        picked = parse_range(section, total, "slide")
    else:
        s = max(1, start)
        if s > total:
            return f"[start {s} is past the end; PPT has {total} slides]", f"{total} slides"
        end = min(total, s + max_items - 1) if max_items > 0 else total
        picked = list(range(s, end + 1))
    parts = [f"--- slide {i} of {total} ---\n{slides[i - 1]}" for i in picked]
    note = f"{total} slide{'' if total == 1 else 's'}" if len(picked) == total else f"{len(picked)} of {total} slides"
    return "\n\n".join(parts), note
