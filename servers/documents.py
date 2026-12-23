"""Unified multi-format document engine: inspect, read, render, create, edit, and convert common documents.

Supports PDF, Word (.docx, .doc, .rtf, .rtfd), Spreadsheets (.xlsx, .xls, .ods, .csv, .tsv), Presentations
(.pptx, .ppt, .odp), Apple iWork (.pages, .numbers, .key), Ebooks (.epub), Email (.eml, .msg), Safari WebArchive
(.webarchive), and Jupyter Notebooks (.ipynb).
"""

import io
import json
import re
import shutil
from pathlib import Path

if __package__:
    from .doclib import (
        ALL_DOC_EXTENSIONS,
        BINARY_DOC_EXTENSIONS,
        BUNDLE_EXTENSIONS,
        CREATABLE_EXTENSIONS,
        EDITABLE_EXTENSIONS,
        MAX_FILE_BYTES,
        MAX_PAGES,
        MAX_RENDER_PAGES,
        MAX_ZIP_UNCOMPRESSED,
        RENDERABLE_EXTENSIONS,
        check_source,
        check_zip_safety,
        doc_format,
        html_to_text,
        is_binary_document,
        is_bundle,
        is_document,
        is_keynote,
        is_pdf,
        md_to_html,
        parse_a1_range,
        parse_range,
        run_textutil,
    )
    from .doclib.iwork_fmt import _collect_iwork_entries, iwork_export_via_app, iwork_info, iwork_read, iwork_render
    from .doclib.odf_fmt import (
        _ods_sheets,
        _read_odf_xml,
        odp_build,
        odp_edit,
        odp_info,
        odp_read,
        ods_build,
        ods_edit,
        ods_info,
        ods_read,
        odt_build,
        odt_edit,
        odt_info,
        odt_read,
    )
    from .doclib.other_fmt import (
        eml_build,
        eml_edit,
        eml_info,
        eml_read,
        epub_build,
        epub_edit,
        epub_info,
        epub_read,
        epub_render,
        ipynb_build,
        ipynb_edit,
        ipynb_info,
        ipynb_read,
        msg_info,
        msg_read,
        webarchive_build,
        webarchive_info,
        webarchive_read,
    )
    from .doclib.pdf_fmt import pdf_build, pdf_edit, pdf_info, pdf_merge, pdf_read, pdf_render, pdf_split, pdf_text
    from .doclib.sheet_fmt import (
        _dump_csv,
        _open_xls,
        _open_xlsx,
        _read_csv_rows,
        _split_sheet_section,
        _xls_cell_str,
        _xlsx_cell_val,
        csv_build,
        csv_edit,
        csv_info,
        csv_read,
        xls_info,
        xls_read,
        xlsx_build,
        xlsx_edit,
        xlsx_info,
        xlsx_read,
    )
    from .doclib.slide_fmt import ppt_info, ppt_read, pptx_build, pptx_edit, pptx_info, pptx_read
    from .doclib.word_fmt import (
        doc_legacy_build,
        docx_build,
        docx_edit,
        docx_info,
        docx_read,
        rtf_build,
        rtf_edit,
        textutil_info,
        textutil_read,
    )
else:
    from doclib import (
        ALL_DOC_EXTENSIONS,
        BINARY_DOC_EXTENSIONS,
        BUNDLE_EXTENSIONS,
        CREATABLE_EXTENSIONS,
        EDITABLE_EXTENSIONS,
        MAX_FILE_BYTES,
        MAX_PAGES,
        MAX_RENDER_PAGES,
        MAX_ZIP_UNCOMPRESSED,
        RENDERABLE_EXTENSIONS,
        check_source,
        check_zip_safety,
        doc_format,
        html_to_text,
        is_binary_document,
        is_bundle,
        is_document,
        is_keynote,
        is_pdf,
        md_to_html,
        parse_a1_range,
        parse_range,
        run_textutil,
    )
    from doclib.iwork_fmt import _collect_iwork_entries, iwork_export_via_app, iwork_info, iwork_read, iwork_render
    from doclib.odf_fmt import (
        _ods_sheets,
        _read_odf_xml,
        odp_build,
        odp_edit,
        odp_info,
        odp_read,
        ods_build,
        ods_edit,
        ods_info,
        ods_read,
        odt_build,
        odt_edit,
        odt_info,
        odt_read,
    )
    from doclib.other_fmt import (
        eml_build,
        eml_edit,
        eml_info,
        eml_read,
        epub_build,
        epub_edit,
        epub_info,
        epub_read,
        epub_render,
        ipynb_build,
        ipynb_edit,
        ipynb_info,
        ipynb_read,
        msg_info,
        msg_read,
        webarchive_build,
        webarchive_info,
        webarchive_read,
    )
    from doclib.pdf_fmt import pdf_build, pdf_edit, pdf_info, pdf_merge, pdf_read, pdf_render, pdf_split, pdf_text
    from doclib.sheet_fmt import (
        _dump_csv,
        _open_xls,
        _open_xlsx,
        _read_csv_rows,
        _split_sheet_section,
        _xls_cell_str,
        _xlsx_cell_val,
        csv_build,
        csv_edit,
        csv_info,
        csv_read,
        xls_info,
        xls_read,
        xlsx_build,
        xlsx_edit,
        xlsx_info,
        xlsx_read,
    )
    from doclib.slide_fmt import ppt_info, ppt_read, pptx_build, pptx_edit, pptx_info, pptx_read
    from doclib.word_fmt import (
        doc_legacy_build,
        docx_build,
        docx_edit,
        docx_info,
        docx_read,
        rtf_build,
        rtf_edit,
        textutil_info,
        textutil_read,
    )


def _norm_ext(source, ext: str = "") -> str:
    if ext:
        return ext.lower() if ext.startswith(".") else "." + ext.lower()
    if isinstance(source, (str, Path)):
        return Path(source).suffix.lower()
    raise ValueError("document format extension is required when passing raw bytes")


def doc_info(source, ext: str = "") -> str:
    """Return a concise structural & metadata summary of a document."""
    e = _norm_ext(source, ext)
    if e == ".pdf":
        return pdf_info(source)
    if e == ".docx":
        return docx_info(source)
    if e in (".doc", ".rtf", ".rtfd"):
        return textutil_info(source, e.lstrip("."))
    if e == ".xlsx":
        return xlsx_info(source)
    if e == ".xls":
        return xls_info(source)
    if e == ".csv":
        return csv_info(source, delimiter=",")
    if e == ".tsv":
        return csv_info(source, delimiter="\t")
    if e == ".pptx":
        return pptx_info(source)
    if e == ".ppt":
        return ppt_info(source)
    if e == ".odt":
        return odt_info(source)
    if e == ".ods":
        return ods_info(source)
    if e == ".odp":
        return odp_info(source)
    if e in (".pages", ".numbers", ".key"):
        return iwork_info(source, e.lstrip("."))
    if e == ".epub":
        return epub_info(source)
    if e == ".eml":
        return eml_info(source)
    if e == ".msg":
        return msg_info(source)
    if e == ".webarchive":
        return webarchive_info(source)
    if e == ".ipynb":
        return ipynb_info(source)
    raise ValueError(f"unsupported document format: {e or '(none)'}")


def doc_read(source, section: str = "", start: int = 1, max_items: int = 0, ext: str = "") -> tuple[str, str]:
    """Extract readable text/tables/slides/cells from a document; returns (text, note)."""
    e = _norm_ext(source, ext)
    if e == ".pdf":
        return pdf_read(source, section=section, start=start, max_items=max_items)
    if e == ".docx":
        return docx_read(source, section=section, start=start, max_items=max_items)
    if e in (".doc", ".rtf", ".rtfd"):
        text, note = textutil_read(source, e.lstrip("."))
        if start > 1 or max_items > 0:
            lines = text.splitlines()
            s = max(1, start)
            end = min(len(lines), s + max_items - 1) if max_items > 0 else len(lines)
            return "\n".join(lines[s - 1:end]), f"lines {s}-{end} of {len(lines)}"
        return text, note
    if e == ".xlsx":
        return xlsx_read(source, section=section, start=start, max_items=max_items)
    if e == ".xls":
        return xls_read(source, section=section, start=start, max_items=max_items)
    if e == ".csv":
        return csv_read(source, delimiter=",", section=section, start=start, max_items=max_items)
    if e == ".tsv":
        return csv_read(source, delimiter="\t", section=section, start=start, max_items=max_items)
    if e == ".pptx":
        return pptx_read(source, section=section, start=start, max_items=max_items)
    if e == ".ppt":
        return ppt_read(source, section=section, start=start, max_items=max_items)
    if e == ".odt":
        return odt_read(source, section=section, start=start, max_items=max_items)
    if e == ".ods":
        return ods_read(source, section=section, start=start, max_items=max_items)
    if e == ".odp":
        return odp_read(source, section=section, start=start, max_items=max_items)
    if e in (".pages", ".numbers", ".key"):
        return iwork_read(source, e.lstrip("."), section=section, start=start, max_items=max_items)
    if e == ".epub":
        return epub_read(source, section=section, start=start, max_items=max_items)
    if e == ".eml":
        return eml_read(source)
    if e == ".msg":
        return msg_read(source)
    if e == ".webarchive":
        return webarchive_read(source)
    if e == ".ipynb":
        return ipynb_read(source, section=section, start=start, max_items=max_items)
    raise ValueError(f"unsupported document format: {e or '(none)'}")


def doc_text(source, ext: str = "") -> tuple[str, str]:
    """Extract readable text from any supported document; returns (text, note)."""
    return doc_read(source, ext=ext)


def render_pages(source, pages: str = "1", max_pages: int = MAX_RENDER_PAGES, ext: str = "") -> list[tuple[int, bytes, str]]:
    """Render pages/slides to PNG images for vision inspection (PDF, EPUB, iWork QuickLook)."""
    e = _norm_ext(source, ext)
    if e == ".pdf":
        return pdf_render(source, pages=pages, max_pages=max_pages)
    if e == ".epub":
        return epub_render(source, pages=pages, max_pages=max_pages)
    if e in (".pages", ".numbers", ".key"):
        return iwork_render(source, pages=pages, max_pages=max_pages)
    raise ValueError(
        f"page rendering isn't directly supported for {e}; supported formats: "
        f"{', '.join(sorted(RENDERABLE_EXTENSIONS))} (or convert to .pdf first with doc_convert)"
    )


def build_document(target_ext: str, content: str, title: str = "") -> bytes:
    """Create a document of target_ext from Markdown or structured JSON content."""
    e = target_ext.lower() if target_ext.startswith(".") else "." + target_ext.lower()
    if e == ".pdf":
        return pdf_build(content, title=title)
    if e == ".docx":
        return docx_build(content, title=title)
    if e == ".doc":
        return doc_legacy_build(content, title=title)
    if e == ".rtf":
        return rtf_build(content, title=title)
    if e == ".odt":
        return odt_build(content, title=title)
    if e == ".xlsx":
        return xlsx_build(content, title=title)
    if e == ".ods":
        return ods_build(content, title=title)
    if e == ".csv":
        return csv_build(content, delimiter=",")
    if e == ".tsv":
        return csv_build(content, delimiter="\t")
    if e == ".pptx":
        return pptx_build(content, title=title)
    if e == ".odp":
        return odp_build(content, title=title)
    if e == ".epub":
        return epub_build(content, title=title)
    if e == ".eml":
        return eml_build(content, title=title)
    if e == ".webarchive":
        return webarchive_build(content, title=title)
    if e == ".ipynb":
        return ipynb_build(content, title=title)
    if e in (".md", ".txt"):
        prefix = f"# {title}\n\n" if title and e == ".md" and not content.lstrip().startswith("# ") else ""
        return (prefix + content).encode("utf-8")
    if e in (".html", ".htm"):
        if content.lstrip().lower().startswith(("<!doctype html", "<html")):
            return content.encode("utf-8")
        return md_to_html(content, title=title).encode("utf-8")
    raise ValueError(
        f"creating {e} isn't supported; supported formats: {', '.join(sorted(CREATABLE_EXTENSIONS | {'.md', '.txt', '.html'}))}"
    )


def edit_document(
    source,
    action: str,
    *,
    section: str = "",
    old_text: str = "",
    new_text: str = "",
    content: str = "",
    value: str = "",
    replace_all: bool = False,
    ext: str = "",
) -> tuple[bytes, str]:
    """Edit an existing document and return (new_bytes, summary)."""
    e = _norm_ext(source, ext)
    kw = dict(section=section, old_text=old_text, new_text=new_text, content=content,
              value=value, replace_all=replace_all)
    if e == ".pdf":
        return pdf_edit(source, action, **kw)
    if e == ".docx":
        return docx_edit(source, action, **kw)
    if e == ".rtf":
        return rtf_edit(source, action, **kw)
    if e == ".odt":
        return odt_edit(source, action, **kw)
    if e == ".xlsx":
        return xlsx_edit(source, action, **kw)
    if e == ".ods":
        return ods_edit(source, action, **kw)
    if e == ".csv":
        return csv_edit(source, action, delimiter=",", **kw)
    if e == ".tsv":
        return csv_edit(source, action, delimiter="\t", **kw)
    if e == ".pptx":
        return pptx_edit(source, action, **kw)
    if e == ".odp":
        return odp_edit(source, action, **kw)
    if e == ".epub":
        return epub_edit(source, action, **kw)
    if e == ".eml":
        return eml_edit(source, action, **kw)
    if e == ".ipynb":
        return ipynb_edit(source, action, **kw)
    raise ValueError(
        f"editing {e} in place isn't supported; supported formats: {', '.join(sorted(EDITABLE_EXTENSIONS))} "
        f"(convert to a modern format like .docx, .xlsx, or .pptx first)"
    )


def _extract_spreadsheet_dict(source, src_ext: str) -> dict[str, list[list]]:
    """Extract {sheet_name: rows} cleanly for lossless spreadsheet-to-spreadsheet conversion."""
    if src_ext == ".xlsx":
        wb_v = _open_xlsx(source, data_only=True)
        wb_f = _open_xlsx(source, data_only=False)
        try:
            out = {}
            for name in wb_v.sheetnames:
                ws_v, ws_f = wb_v[name], wb_f[name]
                rows = [
                    [_xlsx_cell_val(ws_v, ws_f, r, c) for c in range(1, (ws_v.max_column or 0) + 1)]
                    for r in range(1, (ws_v.max_row or 0) + 1)
                ]
                out[name] = rows
            return out
        finally:
            wb_v.close()
            wb_f.close()
    if src_ext == ".xls":
        wb = _open_xls(source)
        return {
            sh.name: [[_xls_cell_str(wb, sh.cell(r, c)) for c in range(sh.ncols)] for r in range(sh.nrows)]
            for sh in wb.sheets()
        }
    if src_ext == ".ods":
        root, _ = _read_odf_xml(source)
        return dict(_ods_sheets(root))
    if src_ext in (".csv", ".tsv"):
        delim = "\t" if src_ext == ".tsv" else ","
        name = Path(source).stem[:31] if isinstance(source, (str, Path)) else "Sheet1"
        return {name or "Sheet1": _read_csv_rows(source, delim)}
    raise ValueError(f"not a spreadsheet: {src_ext}")


def _slice_spreadsheet_dict(sheets: dict[str, list[list]], section: str) -> dict[str, list[list]]:
    """Filter {sheet_name: rows} by sheet name, cell/range ('Summary!A1:D10', 'Summary!A1'), or row range ('1-10')."""
    if not (section or "").strip():
        return sheets
    if not sheets:
        raise ValueError("spreadsheet has no sheets")
    picked_names, sub = _split_sheet_section(section, list(sheets.keys()))
    out: dict[str, list[list]] = {}
    for name in picked_names:
        rows = sheets[name]
        if not sub:
            out[name] = rows
        elif re.search(r"[A-Za-z]", sub):
            r1, c1, r2, c2 = parse_a1_range(sub)
            if not rows or r1 > len(rows):
                raise ValueError(f"row {r1} is past end of sheet {name!r} ({len(rows)} rows)")
            r2_eff = min(r2, len(rows))
            out[name] = [
                [row[c - 1] if c - 1 < len(row) else "" for c in range(c1, c2 + 1)]
                for row in rows[r1 - 1:r2_eff]
            ]
        else:
            r_idxs = parse_range(sub, len(rows), "row")
            out[name] = [rows[r - 1] for r in r_idxs]
    return out


_TEXTUTIL_MAP = {
    ".doc": "doc", ".docx": "docx", ".rtf": "rtf", ".rtfd": "rtfd",
    ".odt": "odt", ".html": "html", ".htm": "html", ".txt": "txt", ".webarchive": "webarchive",
}
_SHEET_EXTS = {".xlsx", ".xls", ".ods", ".csv", ".tsv"}


def convert_document(sources: list[Path], target_ext: str, pages: str = "") -> tuple[bytes, str]:
    """Convert one document to target_ext, split PDF pages, or merge multiple documents into a PDF."""
    if not sources:
        raise ValueError("at least one source file is required")
    tgt = target_ext.lower() if target_ext.startswith(".") else "." + target_ext.lower()

    # Multi-source merge -> PDF
    if len(sources) > 1:
        if tgt != ".pdf":
            raise ValueError("merging multiple sources is only supported when target is .pdf")
        pdf_parts = []
        for s in sources:
            if s.suffix.lower() == ".pdf":
                pdf_parts.append(s)
            else:
                part_bytes, _ = convert_document([s], ".pdf")
                pdf_parts.append(part_bytes)
        return pdf_merge(pdf_parts)

    src = sources[0]
    src_ext = src.suffix.lower()
    check_source(src)

    # PDF split / extract pages
    if src_ext == ".pdf" and tgt == ".pdf":
        if not pages:
            raise ValueError("PDF-to-PDF conversion requires pages (e.g. '1-3,5') or multiple sources to merge")
        return pdf_split(src, pages)

    # Apple iWork fast paths: native app export, or embedded QuickLook Preview.pdf -> PDF
    if src_ext in (".pages", ".numbers", ".key"):
        if (not pages or tgt == ".pdf") and (exported := iwork_export_via_app(src, tgt)):
            if tgt == ".pdf" and pages:
                return pdf_split(exported, pages)
            return exported, f"exported {src.name} to {tgt} via Apple app"
        if tgt == ".pdf":
            preview_pdf, _, _ = _collect_iwork_entries(src)
            if preview_pdf:
                if pages:
                    return pdf_split(preview_pdf, pages)
                return preview_pdf, f"extracted QuickLook Preview PDF from {src.name}"

    # Spreadsheet -> Spreadsheet / JSON (preserves structured cells, sheet names, and requested sheet/cell range)
    if src_ext in _SHEET_EXTS and tgt in (_SHEET_EXTS - {".xls"} | {".json"}):
        sheets = _extract_spreadsheet_dict(src, src_ext)
        if pages:
            sheets = _slice_spreadsheet_dict(sheets, pages)
        if tgt == ".json":
            return (json.dumps(sheets, indent=2, default=str, ensure_ascii=False) + "\n").encode("utf-8"), (
                f"converted {src.name} ({len(sheets)} sheet(s)) to JSON"
            )
        if tgt in (".csv", ".tsv"):
            first_name, rows = next(iter(sheets.items()), ("Sheet1", []))
            data = _dump_csv(rows, "\t" if tgt == ".tsv" else ",")
            note = f" ({pages})" if pages else (f" (sheet {first_name!r})" if len(sheets) > 1 else "")
            return data, f"converted {src.name}{note} to {tgt.lstrip('.').upper()}"
        payload = json.dumps(sheets, default=str)
        return build_document(tgt, payload, title=src.stem), f"converted {src.name} ({len(sheets)} sheet(s)) to {tgt.lstrip('.').upper()}"

    # Native macOS textutil rich conversion between supported text/word formats (e.g. .doc -> .docx/.rtf/.odt/.html)
    if (
        not pages
        and src_ext in _TEXTUTIL_MAP
        and tgt in _TEXTUTIL_MAP
        and tgt != ".rtfd"
        and src_ext != tgt
        and shutil.which("textutil")
    ):
        # For .txt/.md source -> .docx/.odt, prefer our Markdown-aware builder; for rich sources (.doc/.rtf/.rtfd/.webarchive/.odt), textutil preserves formatting!
        if src_ext in (".doc", ".rtf", ".rtfd", ".webarchive", ".html", ".htm") or tgt in (".doc", ".rtf", ".webarchive"):
            data = run_textutil(["-convert", _TEXTUTIL_MAP[tgt], "-stdout", "--", str(src)])
            return data, f"converted {src.name} to {tgt.lstrip('.').upper()} via textutil"

    # General conversion: read source (as Markdown/text) -> build target
    if src_ext in (".md", ".txt", ".html", ".htm"):
        raw = src.read_text(encoding="utf-8", errors="replace")
        if src_ext in (".html", ".htm") and tgt not in (".pdf", ".html", ".htm", ".webarchive"):
            text = html_to_text(raw)
        else:
            text = raw
    else:
        text, _ = doc_read(src, section=pages)

    data = build_document(tgt, text, title=src.stem)
    return data, f"converted {src.name} to {tgt.lstrip('.').upper()}"
