"""PDF reading, metadata inspection, vision rendering, creation, editing, merge and split via PyMuPDF."""

import io
from pathlib import Path

from . import (
    MAX_PAGES,
    MAX_RENDER_PAGES,
    MAX_RENDER_SIDE,
    check_source,
    check_zip_safety,
    md_to_html,
    parse_range,
)


def _open_pdf(source, filetype="pdf"):
    import pymupdf

    src = check_source(source)
    if filetype == "epub":
        check_zip_safety(src)
    try:
        doc = pymupdf.open(stream=src, filetype=filetype) if isinstance(src, bytes) else pymupdf.open(str(src))
    except Exception as e:
        raise ValueError(f"can't open {filetype.upper()}: {e}") from e
    if doc.needs_pass and not doc.authenticate(""):
        doc.close()
        raise ValueError(f"the {filetype.upper()} is password-protected")
    return doc


def pdf_info(source) -> str:
    src = check_source(source)
    with _open_pdf(src) as doc:
        total = len(doc)
        meta = doc.metadata or {}
        toc = doc.get_toc(simple=True) or []
        # Check whether the PDF has an extractable text layer by sampling up to 5 pages.
        sample_idxs = sorted({0, total // 2, total - 1} | set(range(min(3, total)))) if total else []
        has_text = any((doc[i].get_text("text") or "").strip() for i in sample_idxs)
        lines = [f"Format: PDF", f"Pages: {total}"]
        if isinstance(src, Path):
            lines.append(f"Size: {src.stat().st_size:,} bytes")
        if total:
            r = doc[0].rect
            lines.append(f"Page 1 size: {r.width:.0f} x {r.height:.0f} pt ({r.width / 72:.1f} x {r.height / 72:.1f} in)")
        lines.append(f"Text layer: {'yes' if has_text else 'none detected (likely scanned; use doc_render)'}")
        for key, label in (("title", "Title"), ("author", "Author"), ("subject", "Subject"),
                           ("creator", "Creator"), ("producer", "Producer"),
                           ("creationDate", "Created"), ("modDate", "Modified")):
            if val := (meta.get(key) or "").strip():
                lines.append(f"{label}: {val}")
        if toc:
            lines.append(f"Outline ({len(toc)} entries):")
            for level, title, page in toc[:40]:
                indent = "  " * max(0, level - 1)
                lines.append(f"  {indent}- {title} (p. {page})")
            if len(toc) > 40:
                lines.append(f"  ... ({len(toc) - 40} more outline entries)")
        return "\n".join(lines)


def pdf_read(source, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    with _open_pdf(source) as doc:
        total = len(doc)
        if total == 0:
            raise ValueError("the PDF has 0 pages")
        if section:
            picked = parse_range(section, total, "page")[:MAX_PAGES]
        else:
            s = max(1, start)
            if s > total:
                return f"[start {s} is past the end; PDF has {total} pages]", f"{total} pages"
            count = min(max_items, MAX_PAGES) if max_items > 0 else MAX_PAGES
            picked = list(range(s, min(total, s + count - 1) + 1))
        pages = []
        for n in picked:
            raw = doc[n - 1].get_text("text") or ""
            text = "\n".join(line.rstrip() for line in raw.strip().splitlines())
            pages.append(f"--- page {n} of {total} ---\n{text}")
    text = "\n\n".join(pages)
    if not any(p.split("\n", 1)[-1].strip() for p in pages):
        raise ValueError(
            f"the PDF's selected page(s) ({total} total) have no text layer (scanned?); "
            f"use doc_render to inspect pages as images"
        )
    if len(picked) == total:
        note = f"{total} page{'' if total == 1 else 's'}"
    else:
        note = f"pages {picked[0]}-{picked[-1]} of {total}" if picked == list(range(picked[0], picked[-1] + 1)) else f"{len(picked)} of {total} pages"
    return text, note


def pdf_text(source) -> tuple[str, str]:
    """Backwards-compatible entry point returning (text, note) for a PDF path or bytes."""
    return pdf_read(source)


def pdf_render(source, pages: str = "1", max_pages: int = MAX_RENDER_PAGES, filetype: str = "pdf") -> list[tuple[int, bytes, str]]:
    """Render selected pages to PNG bytes scaled to <= MAX_RENDER_SIDE px on the longest side."""
    import pymupdf

    with _open_pdf(source, filetype=filetype) as doc:
        total = len(doc)
        if total == 0:
            raise ValueError(f"the {filetype.upper()} has 0 pages")
        picked = parse_range(pages or "1", total, "page")
        if len(picked) > max_pages:
            raise ValueError(
                f"requested {len(picked)} pages ({pages}); render at most {max_pages} pages per call to save tokens"
            )
        rendered = []
        for n in picked:
            page = doc[n - 1]
            # Target 150 DPI, clamped so longest side <= MAX_RENDER_SIDE px.
            rect = page.rect
            longest = max(rect.width, rect.height, 1.0)
            scale = min(150.0 / 72.0, MAX_RENDER_SIDE / longest)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            data = pix.tobytes("png")
            rendered.append((n, data, f"page {n} of {total}, {pix.width}x{pix.height} PNG"))
        return rendered


def pdf_build(content: str, title: str = "") -> bytes:
    """Create a multi-page PDF from Markdown (or raw HTML)."""
    import pymupdf

    stripped = (content or "").lstrip()
    if stripped.lower().startswith(("<!doctype html", "<html")):
        html = content
    else:
        html = md_to_html(content or "&nbsp;", title=title)
    story = pymupdf.Story(html=html)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    mediabox = pymupdf.paper_rect("letter")
    where = mediabox + (54, 54, -54, -54)
    more = 1
    pages_written = 0
    while more and pages_written < 500:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
        pages_written += 1
    writer.close()
    raw = buf.getvalue()
    if title:
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            doc.set_metadata({**(doc.metadata or {}), "title": title})
            out = io.BytesIO()
            doc.save(out, deflate=True)
            return out.getvalue()
    return raw


def pdf_edit(source, action: str, *, section: str = "", content: str = "", value: str = "", **_extra) -> tuple[bytes, str]:
    """Edit an existing PDF: append, delete, extract, or rotate pages."""
    import pymupdf

    action = (action or "").strip().lower()
    with _open_pdf(source) as doc:
        total = len(doc)
        if action == "append":
            if not content.strip():
                raise ValueError("append requires non-empty content (Markdown or HTML)")
            extra_bytes = pdf_build(content)
            with pymupdf.open(stream=extra_bytes, filetype="pdf") as extra:
                added = len(extra)
                doc.insert_pdf(extra)
            out = io.BytesIO()
            doc.save(out, deflate=True)
            return out.getvalue(), f"appended {added} page(s) (now {len(doc)} pages)"
        if action == "delete":
            if not section:
                raise ValueError("delete requires section with page numbers to remove, e.g. '2' or '3-5'")
            remove = set(parse_range(section, total, "page"))
            keep = [i - 1 for i in range(1, total + 1) if i not in remove]
            if not keep:
                raise ValueError("can't delete every page of a PDF")
            doc.select(keep)
            out = io.BytesIO()
            doc.save(out, deflate=True, garbage=3)
            return out.getvalue(), f"deleted {len(remove)} page(s) ({section}; now {len(doc)} pages)"
        if action == "extract":
            if not section:
                raise ValueError("extract requires section with page numbers to keep, e.g. '1-3'")
            keep = [i - 1 for i in parse_range(section, total, "page")]
            doc.select(keep)
            out = io.BytesIO()
            doc.save(out, deflate=True, garbage=3)
            return out.getvalue(), f"kept {len(keep)} page(s) ({section} of {total})"
        if action == "rotate":
            deg_str = (value or content or "90").strip()
            try:
                deg = int(deg_str)
            except ValueError:
                raise ValueError(f"rotate expects degrees (90, 180, 270, or -90), got {deg_str!r}") from None
            if deg % 90 != 0:
                raise ValueError(f"rotate degrees must be a multiple of 90, got {deg}")
            picked = parse_range(section, total, "page") if section else list(range(1, total + 1))
            for n in picked:
                page = doc[n - 1]
                page.set_rotation((page.rotation + deg) % 360)
            out = io.BytesIO()
            doc.save(out, deflate=True)
            return out.getvalue(), f"rotated {len(picked)} page(s) by {deg}°"
        raise ValueError(
            f"unsupported PDF edit action {action!r}; use 'append', 'delete', 'extract', or 'rotate' "
            f"(to edit text in place, convert to .docx or .md first)"
        )


def pdf_merge(sources: list) -> tuple[bytes, str]:
    """Merge multiple PDFs into a single PDF."""
    import pymupdf

    if len(sources) < 2:
        raise ValueError("merging PDFs requires at least 2 source files")
    merged = pymupdf.open()
    counts = []
    try:
        for src in sources:
            with _open_pdf(src) as part:
                counts.append(len(part))
                merged.insert_pdf(part)
        out = io.BytesIO()
        merged.save(out, deflate=True)
        return out.getvalue(), f"merged {len(sources)} PDFs ({' + '.join(map(str, counts))} = {len(merged)} pages)"
    finally:
        merged.close()


def pdf_split(source, pages: str) -> tuple[bytes, str]:
    """Extract specified pages from a PDF into a new PDF."""
    import pymupdf

    with _open_pdf(source) as doc:
        total = len(doc)
        picked = parse_range(pages, total, "page")
        out_doc = pymupdf.open()
        try:
            for n in picked:
                out_doc.insert_pdf(doc, from_page=n - 1, to_page=n - 1)
            out = io.BytesIO()
            out_doc.save(out, deflate=True)
            return out.getvalue(), f"extracted {len(picked)} page(s) ({pages}) from {total}-page PDF"
        finally:
            out_doc.close()
