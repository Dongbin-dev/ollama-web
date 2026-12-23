"""OpenDocument formats (.odt, .ods, .odp) in pure Python via zipfile + ElementTree."""

import copy
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from . import (
    MAX_ROWS,
    check_source,
    coerce_cell,
    col_letter,
    md_table,
    parse_a1_range,
    parse_md_blocks,
    parse_range,
    safe_xml_fromstring,
    safe_zip_open,
    safe_zip_read,
)
from .sheet_fmt import _split_sheet_section, parse_tabular_content
from .slide_fmt import parse_slides_content

NS = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
    "presentation": "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0",
    "style": "urn:oasis:names:tc:opendocument:xmlns:style:1.0",
    "fo": "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0",
    "svg": "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0",
    "xlink": "http://www.w3.org/1999/xlink",
    "dc": "http://purl.org/dc/elements/1.1/",
    "meta": "urn:oasis:names:tc:opendocument:xmlns:meta:1.0",
    "number": "urn:oasis:names:tc:opendocument:xmlns:datastyle:1.0",
    "of": "urn:oasis:names:tc:opendocument:xmlns:of:1.2",
    "calcext": "urn:org:documentfoundation:names:experimental:calc:xmlns:calcext:1.0",
    "loext": "urn:org:documentfoundation:names:experimental:office:xmlns:loext:1.0",
}

for _prefix, _uri in NS.items():
    ET.register_namespace(_prefix, _uri)


def _q(prefix: str, tag: str) -> str:
    return f"{{{NS[prefix]}}}{tag}"


def _read_odf_xml_with_ns(source) -> tuple[ET.Element, ET.Element | None, dict[str, str]]:
    """Read ODF content.xml, optional meta.xml, and original xmlns prefix declarations."""
    src = check_source(source)
    with safe_zip_open(src) as zf:
        if "content.xml" not in zf.namelist():
            raise ValueError("not a valid OpenDocument archive (missing content.xml)")
        raw_content = safe_zip_read(zf, "content.xml")
        content = safe_xml_fromstring(raw_content)
        ns_map: dict[str, str] = {}
        try:
            for _, (prefix, uri) in ET.iterparse(io.BytesIO(raw_content), events=("start-ns",)):
                if prefix and prefix not in ns_map:
                    ns_map[prefix] = uri
        except ET.ParseError:
            pass
        meta = safe_xml_fromstring(safe_zip_read(zf, "meta.xml")) if "meta.xml" in zf.namelist() else None
        return content, meta, ns_map


def _read_odf_xml(source) -> tuple[ET.Element, ET.Element | None]:
    content, meta, _ = _read_odf_xml_with_ns(source)
    return content, meta


def _serialize_odf_xml(root: ET.Element, ns_map: dict[str, str]) -> bytes:
    """Serialize an ODF XML tree while preserving original xmlns prefix declarations (incl. formula prefixes like of:)."""
    for prefix, uri in ns_map.items():
        if prefix:
            ET.register_namespace(prefix, uri)
    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    # ElementTree omits xmlns:prefix declarations that appear only in attribute values (e.g. table:formula="of:=...").
    # Re-attach any missing declarations onto the root opening tag.
    if ns_map:
        text = data.decode("utf-8")
        m = re.search(r"<[A-Za-z_][\w:.-]*\b[^>]*>", text)
        if m:
            open_tag = m.group(0)
            missing = []
            for prefix, uri in ns_map.items():
                if prefix and f"xmlns:{prefix}=" not in open_tag:
                    missing.append(f' xmlns:{prefix}="{xml_escape(uri)}"')
            if missing:
                insert_at = m.end() - (2 if open_tag.endswith("/>") else 1)
                text = text[:insert_at] + "".join(missing) + text[insert_at:]
                data = text.encode("utf-8")
    return data


def _odf_meta_lines(meta: ET.Element | None) -> list[str]:
    if meta is None:
        return []
    out = []
    for tag, label in (
        (_q("dc", "title"), "Title"),
        (_q("dc", "creator"), "Author"),
        (_q("dc", "subject"), "Subject"),
        (_q("meta", "creation-date"), "Created"),
        (_q("dc", "date"), "Modified"),
    ):
        el = meta.find(f".//{tag}")
        if el is not None and (el.text or "").strip():
            out.append(f"{label}: {el.text.strip()}")
    return out


def _elem_text(el: ET.Element) -> str:
    """Extract text from an ODF paragraph/heading, expanding text:s, text:tab, text:line-break."""
    parts = []
    if el.text:
        parts.append(el.text)
    for child in el:
        if child.tag == _q("text", "s"):
            count = int(child.attrib.get(_q("text", "c"), "1") or "1")
            parts.append(" " * min(count, 64))
        elif child.tag == _q("text", "tab"):
            parts.append("\t")
        elif child.tag == _q("text", "line-break"):
            parts.append("\n")
        else:
            parts.append(_elem_text(child))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


_ODS_CELL_VALUE_ATTRS = (
    _q("office", "value-type"),
    _q("office", "value"),
    _q("office", "date-value"),
    _q("office", "time-value"),
    _q("office", "boolean-value"),
    _q("office", "string-value"),
    _q("office", "currency"),
    _q("table", "formula"),
)


def _odf_cell_display(cell_el: ET.Element) -> str:
    ps = [_elem_text(p).strip() for p in cell_el.findall(f".//{_q('text', 'p')}")]
    val = " ".join(p for p in ps if p)
    if val:
        return val
    for attr in (_q("office", "value"), _q("office", "date-value"), _q("office", "boolean-value"),
                 _q("office", "string-value")):
        v = cell_el.attrib.get(attr)
        if v:
            return v
    fml = cell_el.attrib.get(_q("table", "formula"), "")
    if fml:
        return re.sub(r"^[a-zA-Z]+:", "", fml)
    return ""


def _odf_table_rows(tbl: ET.Element, max_rows: int = 0, max_cols: int = 200) -> list[list[str]]:
    rows: list[list[str]] = []
    pending_empty = 0
    row_limit = max_rows if max_rows > 0 else 200_000
    for _, row_el, _, r_rep in _ods_iter_rows(tbl):
        cells: list[str] = []
        for cell_el in row_el:
            if cell_el.tag not in (_q("table", "table-cell"), _q("table", "covered-table-cell")):
                continue
            c_rep = int(cell_el.attrib.get(_q("table", "number-columns-repeated"), "1") or "1")
            val = _odf_cell_display(cell_el)
            # Empty trailing repeated columns (e.g. 1024 in LibreOffice Calc) shouldn't inflate width.
            if not val and c_rep > 16:
                c_rep = min(c_rep, max(0, max_cols - len(cells)))
                if len(cells) >= max_cols:
                    break
                cells.extend([""] * c_rep)
            else:
                for _ in range(min(c_rep, max_cols - len(cells))):
                    cells.append(val)
            if len(cells) >= max_cols:
                break
        while cells and not cells[-1]:
            cells.pop()
        if not cells:
            # Buffer empty rows; trailing huge empty blocks (LibreOffice's 1,048,576 rows) are dropped at the end.
            pending_empty += r_rep
            continue
        if pending_empty:
            add_empty = min(pending_empty, max(0, row_limit - len(rows)))
            if add_empty:
                rows.extend([[] for _ in range(add_empty)])
            pending_empty = 0
            if len(rows) >= row_limit:
                break
        repeat = min(r_rep, max(0, row_limit - len(rows)))
        rows.extend([list(cells) for _ in range(repeat)])
        if len(rows) >= row_limit:
            break
    while rows and not rows[-1]:
        rows.pop()
    return rows


def _ods_iter_rows(tbl: ET.Element):
    """Yield (parent_el, row_el, start_row_1, repeat) across table rows, header rows, and row groups."""
    cur_r = 1
    row_tag = _q("table", "table-row")
    group_tags = (_q("table", "table-header-rows"), _q("table", "table-row-group"))

    def walk(container):
        nonlocal cur_r
        for child in list(container):
            if child.tag == row_tag:
                rep = int(child.attrib.get(_q("table", "number-rows-repeated"), "1") or "1")
                yield container, child, cur_r, rep
                cur_r += rep
            elif child.tag in group_tags:
                yield from walk(child)

    yield from walk(tbl)


def _pack_odf(mimetype: str, content_xml: str, title: str = "") -> bytes:
    manifest_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.2">\n'
        f'  <manifest:file-entry manifest:full-path="/" manifest:media-type="{mimetype}"/>\n'
        '  <manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>\n'
        '  <manifest:file-entry manifest:full-path="meta.xml" manifest:media-type="text/xml"/>\n'
        '</manifest:manifest>\n'
    )
    meta_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<office:document-meta xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" office:version="1.2">\n'
        f'  <office:meta><dc:title>{xml_escape(title or "")}</dc:title></office:meta>\n'
        '</office:document-meta>\n'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        # ODF requires mimetype as the very first entry, stored uncompressed.
        zf.writestr("mimetype", mimetype.encode("ascii"), compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/manifest.xml", manifest_xml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("meta.xml", meta_xml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("content.xml", content_xml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def _rewrite_odf_content(source, new_content_bytes: bytes) -> bytes:
    """Repack an existing ODF archive replacing only content.xml (preserving styles/images/manifest)."""
    src = check_source(source)
    out = io.BytesIO()
    with safe_zip_open(src) as zin, zipfile.ZipFile(out, "w") as zout:
        infos = zin.infolist()
        # Keep mimetype first and stored if present
        ordered = [i for i in infos if i.filename == "mimetype"] + [i for i in infos if i.filename != "mimetype"]
        for info in ordered:
            if info.filename == "content.xml":
                zout.writestr("content.xml", new_content_bytes, compress_type=zipfile.ZIP_DEFLATED)
            elif info.filename == "mimetype":
                zout.writestr("mimetype", safe_zip_read(zin, info.filename), compress_type=zipfile.ZIP_STORED)
            else:
                zout.writestr(info, safe_zip_read(zin, info.filename), compress_type=info.compress_type)
    return out.getvalue()


def _replace_in_xml_text(root: ET.Element, old_text: str, new_text: str, replace_all: bool) -> int:
    """Replace old_text across element .text and .tail nodes in an XML tree."""
    hits = []
    for el in root.iter():
        if el.text and old_text in el.text:
            hits.append((el, "text", el.text.count(old_text)))
        if el.tail and old_text in el.tail:
            hits.append((el, "tail", el.tail.count(old_text)))
    total_occ = sum(c for _, _, c in hits)
    if total_occ == 0:
        raise ValueError(f"old_text not found: {old_text!r}")
    if total_occ > 1 and not replace_all:
        raise ValueError(f"old_text appears {total_occ} times; pass replace_all=true or include more context")
    done = 0
    for el, attr, count in hits:
        val = getattr(el, attr)
        setattr(el, attr, val.replace(old_text, new_text, -1 if replace_all else 1))
        done += count if replace_all else 1
        if not replace_all:
            break
    return done


# --- ODT ---

def _odt_blocks(content: ET.Element) -> list[str]:
    body = content.find(f".//{_q('office', 'text')}")
    if body is None:
        return []
    blocks = []
    for child in body:
        if child.tag == _q("text", "h"):
            lvl = min(6, max(1, int(child.attrib.get(_q("text", "outline-level"), "1") or "1")))
            txt = _elem_text(child).strip()
            if txt:
                blocks.append(f"{'#' * lvl} {txt}")
        elif child.tag == _q("text", "p"):
            txt = _elem_text(child).strip()
            if txt:
                blocks.append(txt)
        elif child.tag == _q("text", "list"):
            items = []
            for li in child.findall(f".//{_q('text', 'list-item')}"):
                txt = " ".join(_elem_text(p).strip() for p in li.findall(_q("text", "p")) if _elem_text(p).strip())
                if txt:
                    items.append(f"- {txt}")
            if items:
                blocks.append("\n".join(items))
        elif child.tag == _q("table", "table"):
            rows = _odf_table_rows(child)
            if rows:
                blocks.append(md_table(rows))
    return blocks


def odt_info(source) -> str:
    src = check_source(source)
    content, meta = _read_odf_xml(src)
    blocks = _odt_blocks(content)
    words = sum(len(b.split()) for b in blocks)
    headings = [b for b in blocks if b.startswith("#")]
    lines = ["Format: ODT (OpenDocument Text)", f"Blocks: {len(blocks)}", f"Words (approx): {words:,}"]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    lines.extend(_odf_meta_lines(meta))
    if headings:
        lines.append(f"Headings ({len(headings)}):")
        for h in headings[:40]:
            lines.append(f"  {h}")
    return "\n".join(lines)


def odt_read(source, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    content, _ = _read_odf_xml(source)
    blocks = _odt_blocks(content)
    total = len(blocks)
    if total == 0:
        return "(empty ODT document)", "0 blocks"
    if section:
        if re.fullmatch(r"[\d,\-\s]+", section.strip()):
            idxs = parse_range(section, total, "block")
            selected = [blocks[i - 1] for i in idxs]
            note = f"{len(selected)} of {total} blocks"
        else:
            needle = section.strip().lower()
            selected = [b for b in blocks if needle in b.lower()]
            if not selected:
                raise ValueError(f"no text matching {section!r} in ODT")
            note = f"{len(selected)} matching blocks of {total}"
    else:
        s = max(1, start)
        if s > total:
            return f"[start {s} is past the end; ODT has {total} blocks]", f"{total} blocks"
        end = min(total, s + max_items - 1) if max_items > 0 else total
        selected = blocks[s - 1:end]
        note = f"{total} blocks" if s == 1 and end == total else f"blocks {s}-{end} of {total}"
    return "\n\n".join(selected), note


def _md_to_odt_body_xml(md_text: str) -> str:
    parts = []
    for b in parse_md_blocks(md_text):
        bt = b["type"]
        if bt == "heading":
            parts.append(f'<text:h text:outline-level="{b["level"]}">{xml_escape(b["text"])}</text:h>')
        elif bt in ("para", "quote", "code"):
            parts.append(f'<text:p>{xml_escape(b["text"])}</text:p>')
        elif bt in ("ul", "ol"):
            items = "".join(f"<text:list-item><text:p>{xml_escape(t)}</text:p></text:list-item>" for _, t in b["items"])
            parts.append(f"<text:list>{items}</text:list>")
        elif bt == "table":
            rows_xml = []
            for row in b["rows"]:
                cells_xml = "".join(
                    f"<table:table-cell><text:p>{xml_escape(str(c))}</text:p></table:table-cell>" for c in row
                )
                rows_xml.append(f"<table:table-row>{cells_xml}</table:table-row>")
            parts.append(f'<table:table>{"".join(rows_xml)}</table:table>')
        elif bt == "hr":
            parts.append("<text:p>────────────────────────────────</text:p>")
    return "\n    ".join(parts)


def odt_build(content: str, title: str = "") -> bytes:
    prefix = f"# {title}\n\n" if title and not re.match(r"^\s*#\s+", content) else ""
    body = _md_to_odt_body_xml(prefix + content)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" office:version="1.2">\n'
        f'  <office:body><office:text>\n    {body}\n  </office:text></office:body>\n'
        '</office:document-content>\n'
    )
    return _pack_odf("application/vnd.oasis.opendocument.text", xml, title=title)


def odt_edit(source, action: str, *, old_text: str = "", new_text: str = "", content: str = "",
             replace_all: bool = False, **_extra) -> tuple[bytes, str]:
    action = (action or "").strip().lower()
    root, _, ns_map = _read_odf_xml_with_ns(source)
    if action == "replace":
        if not old_text:
            raise ValueError("replace requires non-empty old_text")
        done = _replace_in_xml_text(root, old_text, new_text, replace_all)
        return _rewrite_odf_content(source, _serialize_odf_xml(root, ns_map)), f"replaced {done} occurrence(s) in ODT"
    if action == "append":
        text = content or new_text
        if not text.strip():
            raise ValueError("append requires non-empty content")
        body = root.find(f".//{_q('office', 'text')}")
        if body is None:
            raise ValueError("malformed ODT (missing office:text)")
        frag = safe_xml_fromstring(
            '<w xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
            'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">'
            + _md_to_odt_body_xml(text) + "</w>"
        )
        for child in list(frag):
            body.append(child)
        return _rewrite_odf_content(source, _serialize_odf_xml(root, ns_map)), "appended content to ODT"
    raise ValueError(f"unsupported ODT edit action {action!r}; use 'replace' or 'append'")


# --- ODS ---

def _ods_sheets(content: ET.Element) -> list[tuple[str, list[list[str]]]]:
    body = content.find(f".//{_q('office', 'spreadsheet')}")
    if body is None:
        return []
    sheets = []
    for idx, tbl in enumerate(body.findall(_q("table", "table")), 1):
        name = tbl.attrib.get(_q("table", "name")) or f"Sheet{idx}"
        sheets.append((name, _odf_table_rows(tbl)))
    return sheets


def ods_info(source) -> str:
    src = check_source(source)
    content, meta = _read_odf_xml(src)
    sheets = _ods_sheets(content)
    lines = ["Format: ODS (OpenDocument Spreadsheet)"]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    lines.extend(_odf_meta_lines(meta))
    lines.append(f"Sheets ({len(sheets)}):")
    for name, rows in sheets:
        cols = max((len(r) for r in rows), default=0)
        hdr = f" | row 1: {', '.join(c[:30] for c in rows[0][:12] if c)}" if rows else ""
        lines.append(f"  - {name}: {len(rows)} rows x {cols} cols{hdr}")
    return "\n".join(lines)


def ods_read(source, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    content, _ = _read_odf_xml(source)
    all_sheets = _ods_sheets(content)
    if not all_sheets:
        return "(empty ODS spreadsheet)", "0 sheets"
    by_name = dict(all_sheets)
    names = [n for n, _ in all_sheets]
    picked_names, sub = _split_sheet_section(section, names)
    row_cap = min(max_items, MAX_ROWS) if max_items > 0 else (MAX_ROWS if len(picked_names) == 1 else 200)
    parts = []
    for name in picked_names:
        rows = by_name[name]
        if not rows:
            parts.append(f"## Sheet: {name}\n(empty)")
            continue
        if sub and re.search(r"[A-Za-z]", sub):
            r1, c1, r2, c2 = parse_a1_range(sub)
            r2 = min(r2, len(rows), r1 + MAX_ROWS - 1)
            sliced = [[row[c - 1] if c - 1 < len(row) else "" for c in range(c1, c2 + 1)] for row in rows[r1 - 1:r2]]
            parts.append(f"## Sheet: {name} ({col_letter(c1)}{r1}:{col_letter(c2)}{r2})\n{md_table(sliced)}")
        else:
            if sub:
                r_idxs = parse_range(sub, len(rows), "row")[:row_cap]
            else:
                s = max(1, start)
                if s > len(rows):
                    parts.append(f"## Sheet: {name}\n[start row {s} is past end ({len(rows)} rows)]")
                    continue
                r_idxs = list(range(s, min(len(rows), s + row_cap - 1) + 1))
            sliced = [rows[r - 1] for r in r_idxs]
            parts.append(f"## Sheet: {name} ({len(rows)} rows)\n{md_table(sliced)}")
    return "\n\n".join(parts), f"{len(picked_names)} sheet(s)"


def _sheets_to_ods_xml(sheets: list[tuple[str, list[list]]]) -> str:
    tbls = []
    for name, rows in sheets:
        rows_xml = []
        for row in rows:
            cells_xml = []
            for val in row:
                coerced = coerce_cell(val)
                if isinstance(coerced, str) and coerced.startswith("="):
                    cells_xml.append(f'<table:table-cell table:formula="{xml_escape("of:" + coerced)}"/>')
                elif isinstance(coerced, bool):
                    b = "true" if coerced else "false"
                    cells_xml.append(
                        f'<table:table-cell office:value-type="boolean" office:boolean-value="{b}">'
                        f'<text:p>{b.upper()}</text:p></table:table-cell>'
                    )
                elif isinstance(coerced, (int, float)):
                    cells_xml.append(
                        f'<table:table-cell office:value-type="float" office:value="{coerced}">'
                        f'<text:p>{coerced}</text:p></table:table-cell>'
                    )
                else:
                    s = "" if coerced is None else str(coerced)
                    cells_xml.append(
                        f'<table:table-cell office:value-type="string"><text:p>{xml_escape(s)}</text:p></table:table-cell>'
                    )
            rows_xml.append(f'<table:table-row>{"".join(cells_xml)}</table:table-row>')
        tbls.append(f'<table:table table:name="{xml_escape(name)}">{"".join(rows_xml)}</table:table>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
        'xmlns:of="urn:oasis:names:tc:opendocument:xmlns:of:1.2" office:version="1.2">\n'
        f'  <office:body><office:spreadsheet>{"".join(tbls)}</office:spreadsheet></office:body>\n'
        '</office:document-content>\n'
    )


def ods_build(content: str, title: str = "") -> bytes:
    sheets = parse_tabular_content(content, default_sheet=(title[:31] if title else "Sheet1"))
    return _pack_odf("application/vnd.oasis.opendocument.spreadsheet", _sheets_to_ods_xml(sheets), title=title)


def _ods_row_is_nonempty(row_el: ET.Element) -> bool:
    for cell_el in row_el:
        if cell_el.tag not in (_q("table", "table-cell"), _q("table", "covered-table-cell")):
            continue
        if _odf_cell_display(cell_el):
            return True
    return False


def _ods_last_nonempty_row(tbl: ET.Element) -> int:
    """Return 1-based index of the last non-empty row in an ODS table (0 if empty), without truncation."""
    last = 0
    for _, row_el, start_r, rep in _ods_iter_rows(tbl):
        if _ods_row_is_nonempty(row_el):
            last = start_r + rep - 1
    return last


def _ods_split_row_at(parent: ET.Element, row_el: ET.Element, offset_0: int, rep: int) -> ET.Element:
    """If row_el has number-rows-repeated > 1, split it in place around offset_0 and return the single row."""
    if rep <= 1:
        return row_el
    rep_attr = _q("table", "number-rows-repeated")
    children = list(parent)
    idx = children.index(row_el)
    parent.remove(row_el)
    insert_pos = idx
    if offset_0 > 0:
        before = copy.deepcopy(row_el)
        if offset_0 > 1:
            before.attrib[rep_attr] = str(offset_0)
        else:
            before.attrib.pop(rep_attr, None)
        parent.insert(insert_pos, before)
        insert_pos += 1
    mid = copy.deepcopy(row_el)
    mid.attrib.pop(rep_attr, None)
    parent.insert(insert_pos, mid)
    insert_pos += 1
    rem = rep - offset_0 - 1
    if rem > 0:
        after = copy.deepcopy(row_el)
        if rem > 1:
            after.attrib[rep_attr] = str(rem)
        else:
            after.attrib.pop(rep_attr, None)
        parent.insert(insert_pos, after)
    return mid


def _ods_ensure_row(tbl: ET.Element, target_r_1: int) -> tuple[ET.Element, ET.Element]:
    """Return (parent, row_el) for 1-based logical row target_r_1, splitting repeated rows or appending gaps in place."""
    last_end = 0
    for parent, row_el, start_r, rep in _ods_iter_rows(tbl):
        end_r = start_r + rep - 1
        if start_r <= target_r_1 <= end_r:
            return parent, _ods_split_row_at(parent, row_el, target_r_1 - start_r, rep)
        last_end = end_r
    # Insert after the last row/row-group element in tbl (before trailing table:named-expressions etc.).
    row_tags = (_q("table", "table-row"), _q("table", "table-header-rows"), _q("table", "table-row-group"),
                _q("table", "table-column"), _q("table", "table-columns"), _q("table", "table-header-columns"),
                _q("table", "table-column-group"))
    insert_pos = 0
    for i, child in enumerate(list(tbl)):
        if child.tag in row_tags:
            insert_pos = i + 1
    gap = target_r_1 - last_end - 1
    if gap > 0:
        gap_row = ET.Element(_q("table", "table-row"))
        if gap > 1:
            gap_row.attrib[_q("table", "number-rows-repeated")] = str(gap)
        ET.SubElement(gap_row, _q("table", "table-cell"))
        tbl.insert(insert_pos, gap_row)
        insert_pos += 1
    new_row = ET.Element(_q("table", "table-row"))
    tbl.insert(insert_pos, new_row)
    return tbl, new_row


def _ods_ensure_cell(row_el: ET.Element, target_c_1: int) -> ET.Element:
    """Return the <table:table-cell> at 1-based column target_c_1, splitting repeated cells or appending spacers."""
    rep_attr = _q("table", "number-columns-repeated")
    cell_tags = (_q("table", "table-cell"), _q("table", "covered-table-cell"))
    cur_c = 1
    for idx, child in enumerate(list(row_el)):
        if child.tag not in cell_tags:
            continue
        rep = int(child.attrib.get(rep_attr, "1") or "1")
        if cur_c <= target_c_1 < cur_c + rep:
            if rep == 1:
                return child
            offset_0 = target_c_1 - cur_c
            row_el.remove(child)
            insert_pos = idx
            if offset_0 > 0:
                before = copy.deepcopy(child)
                if offset_0 > 1:
                    before.attrib[rep_attr] = str(offset_0)
                else:
                    before.attrib.pop(rep_attr, None)
                row_el.insert(insert_pos, before)
                insert_pos += 1
            mid = copy.deepcopy(child)
            mid.attrib.pop(rep_attr, None)
            row_el.insert(insert_pos, mid)
            insert_pos += 1
            rem = rep - offset_0 - 1
            if rem > 0:
                after = copy.deepcopy(child)
                if rem > 1:
                    after.attrib[rep_attr] = str(rem)
                else:
                    after.attrib.pop(rep_attr, None)
                row_el.insert(insert_pos, after)
            return mid
        cur_c += rep
    gap = target_c_1 - cur_c
    if gap > 0:
        spacer = ET.Element(_q("table", "table-cell"))
        if gap > 1:
            spacer.attrib[rep_attr] = str(gap)
        row_el.append(spacer)
    cell = ET.Element(_q("table", "table-cell"))
    row_el.append(cell)
    return cell


def _ods_set_cell(cell_el: ET.Element, raw_val, ns_map: dict[str, str]) -> None:
    """Update a single ODS cell's value/formula in place while preserving its style & unrelated attributes."""
    cell_el.tag = _q("table", "table-cell")
    for attr in _ODS_CELL_VALUE_ATTRS:
        cell_el.attrib.pop(attr, None)
    for k in list(cell_el.attrib):
        if k.endswith("}value-type"):
            cell_el.attrib.pop(k, None)
    p_tag = _q("text", "p")
    for child in list(cell_el):
        if child.tag == p_tag:
            cell_el.remove(child)

    coerced = coerce_cell(raw_val)
    if coerced is None or coerced == "":
        return
    if isinstance(coerced, str) and coerced.startswith("="):
        cell_el.attrib[_q("table", "formula")] = f"of:{coerced}"
        ns_map.setdefault("of", NS["of"])
    elif isinstance(coerced, bool):
        cell_el.attrib[_q("office", "value-type")] = "boolean"
        cell_el.attrib[_q("office", "boolean-value")] = "true" if coerced else "false"
        p = ET.SubElement(cell_el, p_tag)
        p.text = "TRUE" if coerced else "FALSE"
    elif isinstance(coerced, (int, float)):
        cell_el.attrib[_q("office", "value-type")] = "float"
        cell_el.attrib[_q("office", "value")] = str(coerced)
        p = ET.SubElement(cell_el, p_tag)
        p.text = str(coerced)
    else:
        s = str(coerced)
        cell_el.attrib[_q("office", "value-type")] = "string"
        for line in s.split("\n"):
            p = ET.SubElement(cell_el, p_tag)
            p.text = line


def _ods_sheet_elements(root: ET.Element) -> tuple[ET.Element, list[tuple[str, ET.Element]]]:
    body = root.find(f".//{_q('office', 'spreadsheet')}")
    if body is None:
        raise ValueError("malformed ODS (missing office:spreadsheet)")
    out = []
    for idx, tbl in enumerate(body.findall(_q("table", "table")), 1):
        name = tbl.attrib.get(_q("table", "name")) or f"Sheet{idx}"
        out.append((name, tbl))
    return body, out


def _ods_replace_text(tables: list[ET.Element], old_text: str, new_text: str, replace_all: bool) -> int:
    """Replace text inside <text:p> elements of selected ODS tables, keeping styles, formulas, and rows intact."""
    p_tag = _q("text", "p")
    str_attr = _q("office", "string-value")
    r_rep_attr = _q("table", "number-rows-repeated")
    c_rep_attr = _q("table", "number-columns-repeated")
    hits = []
    for tbl in tables:
        for _, row_el, _, r_rep in _ods_iter_rows(tbl):
            for cell_el in row_el:
                if cell_el.tag not in (_q("table", "table-cell"), _q("table", "covered-table-cell")):
                    continue
                c_rep = int(cell_el.attrib.get(c_rep_attr, "1") or "1")
                mult = r_rep * c_rep
                for p in cell_el.findall(f".//{p_tag}"):
                    for el in p.iter():
                        if el.text and old_text in el.text:
                            hits.append((cell_el, el, "text", el.text.count(old_text), mult))
                        if el.tail and old_text in el.tail:
                            hits.append((cell_el, el, "tail", el.tail.count(old_text), mult))
    total_occ = sum(cnt * mult for _, _, _, cnt, mult in hits)
    if total_occ == 0:
        raise ValueError(f"old_text not found in ODS: {old_text!r}")
    if total_occ > 1 and not replace_all:
        raise ValueError(f"old_text appears {total_occ} times in ODS; pass replace_all=true or include more context")
    done = 0
    for cell_el, el, attr, cnt, mult in hits:
        val = getattr(el, attr)
        setattr(el, attr, val.replace(old_text, new_text, -1 if replace_all else 1))
        if str_attr in cell_el.attrib and old_text in cell_el.attrib[str_attr]:
            cell_el.attrib[str_attr] = cell_el.attrib[str_attr].replace(old_text, new_text, -1 if replace_all else 1)
        done += (cnt * mult) if replace_all else 1
        if not replace_all:
            break
    return done


def ods_edit(source, action: str, *, section: str = "", old_text: str = "", new_text: str = "",
             content: str = "", value: str = "", replace_all: bool = False, **_extra) -> tuple[bytes, str]:
    action = (action or "").strip().lower()
    root, _, ns_map = _read_odf_xml_with_ns(source)
    body, sheet_els = _ods_sheet_elements(root)
    if not sheet_els:
        tbl = ET.SubElement(body, _q("table", "table"))
        tbl.attrib[_q("table", "name")] = "Sheet1"
        sheet_els = [("Sheet1", tbl)]
    names = [n for n, _ in sheet_els]
    by_name = dict(sheet_els)

    if action == "replace":
        if not old_text:
            raise ValueError("replace requires non-empty old_text")
        picked = _split_sheet_section(section, names)[0] if section else names
        done = _ods_replace_text([by_name[n] for n in picked], old_text, new_text, replace_all)
        return _rewrite_odf_content(source, _serialize_odf_xml(root, ns_map)), f"replaced {done} occurrence(s) in ODS"

    if action in ("set", "set_cell", "set_range"):
        if not section:
            raise ValueError("set requires section like 'B3' or 'Sheet1!A1:B2'")
        picked, sub = _split_sheet_section(section, names)
        if not sub:
            raise ValueError("section must include cell or range")
        tbl = by_name[picked[0]]
        r1, c1, r2, c2 = parse_a1_range(sub)
        raw = value if value != "" else content
        if r1 == r2 and c1 == c2:
            _, row_el = _ods_ensure_row(tbl, r1)
            cell_el = _ods_ensure_cell(row_el, c1)
            _ods_set_cell(cell_el, raw, ns_map)
            summary = f"set {picked[0]}!{col_letter(c1)}{r1} = {raw!r}"
        else:
            parsed = parse_tabular_content(raw)[0][1]
            written = 0
            for dr, prow in enumerate(parsed):
                if r1 + dr > r2:
                    break
                _, row_el = _ods_ensure_row(tbl, r1 + dr)
                for dc, cell_val in enumerate(prow):
                    if c1 + dc > c2:
                        break
                    cell_el = _ods_ensure_cell(row_el, c1 + dc)
                    _ods_set_cell(cell_el, cell_val, ns_map)
                    written += 1
            summary = f"updated {written} cell(s) in {picked[0]}!{sub}"
    elif action == "append":
        target = _split_sheet_section(section, names)[0][0] if section else names[0]
        tbl = by_name[target]
        raw = content or value or new_text
        if not raw.strip():
            raise ValueError("append requires rows in content")
        new_rows = None
        if raw.strip().startswith("["):
            try:
                parsed = json.loads(raw.strip())
                if isinstance(parsed, list) and parsed and not isinstance(parsed[0], (list, dict)):
                    new_rows = [parsed]
            except json.JSONDecodeError:
                pass
        if new_rows is None:
            new_rows = parse_tabular_content(raw)[0][1]
        next_r = _ods_last_nonempty_row(tbl) + 1
        for offset, prow in enumerate(new_rows):
            _, row_el = _ods_ensure_row(tbl, next_r + offset)
            for c_idx, val in enumerate(prow, 1):
                cell_el = _ods_ensure_cell(row_el, c_idx)
                _ods_set_cell(cell_el, val, ns_map)
        summary = f"appended {len(new_rows)} row(s) to {target!r}"
    elif action == "add_sheet":
        name = (section or "").strip()
        if not name:
            raise ValueError("add_sheet requires section with the new sheet name")
        if name in by_name:
            raise ValueError(f"sheet {name!r} already exists")
        tbl = ET.SubElement(body, _q("table", "table"))
        tbl.attrib[_q("table", "name")] = name
        if (content or "").strip():
            init_rows = parse_tabular_content(content)[0][1]
            for r_idx, prow in enumerate(init_rows, 1):
                _, row_el = _ods_ensure_row(tbl, r_idx)
                for c_idx, val in enumerate(prow, 1):
                    _ods_set_cell(_ods_ensure_cell(row_el, c_idx), val, ns_map)
        summary = f"added sheet {name!r}"
    elif action == "delete":
        if not section:
            raise ValueError("delete requires section (sheet name or row range)")
        picked, sub = _split_sheet_section(section, names)
        tbl = by_name[picked[0]]
        if not sub:
            if len(names) <= 1:
                raise ValueError("can't delete the only sheet")
            body.remove(tbl)
            summary = f"deleted sheet {picked[0]!r}"
        else:
            last_r = _ods_last_nonempty_row(tbl)
            idxs = parse_range(sub, last_r, "row")
            for r in reversed(idxs):
                parent, row_el = _ods_ensure_row(tbl, r)
                parent.remove(row_el)
            summary = f"deleted {len(idxs)} row(s) from {picked[0]!r}"
    else:
        raise ValueError(f"unsupported ODS edit action {action!r}; use 'set', 'append', 'replace', 'delete', or 'add_sheet'")
    return _rewrite_odf_content(source, _serialize_odf_xml(root, ns_map)), summary


# --- ODP ---

def _odp_slides(content: ET.Element) -> list[tuple[str, str]]:
    body = content.find(f".//{_q('office', 'presentation')}")
    if body is None:
        return []
    slides = []
    for idx, page in enumerate(body.findall(_q("draw", "page")), 1):
        name = page.attrib.get(_q("draw", "name")) or f"Slide {idx}"
        parts = []
        notes_el = page.find(_q("presentation", "notes"))
        for frame in page.findall(_q("draw", "frame")):
            tbl = frame.find(_q("table", "table"))
            if tbl is not None:
                rows = _odf_table_rows(tbl)
                if rows:
                    parts.append(md_table(rows))
                continue
            tb = frame.find(_q("draw", "text-box"))
            if tb is not None:
                ps = [_elem_text(p).strip() for p in tb.findall(f".//{_q('text', 'p')}")]
                txt = "\n".join(p for p in ps if p)
                if txt:
                    parts.append(txt)
        if notes_el is not None:
            notes_ps = [_elem_text(p).strip() for p in notes_el.findall(f".//{_q('text', 'p')}")]
            notes = " ".join(p for p in notes_ps if p)
            if notes:
                parts.append(f"Notes: {notes}")
        title = (parts[0].splitlines()[0][:80] if parts else name)
        slides.append((title, "\n\n".join(parts)))
    return slides


def odp_info(source) -> str:
    src = check_source(source)
    content, meta = _read_odf_xml(src)
    slides = _odp_slides(content)
    lines = ["Format: ODP (OpenDocument Presentation)", f"Slides: {len(slides)}"]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    lines.extend(_odf_meta_lines(meta))
    for i, (title, _) in enumerate(slides[:60], 1):
        lines.append(f"  {i}. {title}")
    return "\n".join(lines)


def odp_read(source, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    content, _ = _read_odf_xml(source)
    slides = _odp_slides(content)
    total = len(slides)
    if total == 0:
        return "(empty ODP presentation)", "0 slides"
    if section:
        picked = parse_range(section, total, "slide")
    else:
        s = max(1, start)
        if s > total:
            return f"[start {s} is past the end; ODP has {total} slides]", f"{total} slides"
        end = min(total, s + max_items - 1) if max_items > 0 else total
        picked = list(range(s, end + 1))
    parts = [f"--- slide {i} of {total}: {slides[i - 1][0]} ---\n{slides[i - 1][1]}" for i in picked]
    note = f"{total} slide{'' if total == 1 else 's'}" if len(picked) == total else f"{len(picked)} of {total} slides"
    return "\n\n".join(parts), note


def _slide_to_odp_page_xml(sl: dict, idx: int) -> str:
    frames = []
    if sl.get("title"):
        frames.append(
            f'<draw:frame presentation:class="title"><draw:text-box>'
            f'<text:p>{xml_escape(sl["title"])}</text:p></draw:text-box></draw:frame>'
        )
    body_lines = []
    if sl.get("body"):
        body_lines.extend(sl["body"].splitlines())
    for lvl, item in sl.get("bullets") or []:
        body_lines.append(("  " * lvl) + f"• {item}")
    if body_lines:
        ps = "".join(f"<text:p>{xml_escape(line)}</text:p>" for line in body_lines)
        frames.append(f'<draw:frame presentation:class="outline"><draw:text-box>{ps}</draw:text-box></draw:frame>')
    if sl.get("table"):
        rows_xml = "".join(
            "<table:table-row>" + "".join(
                f"<table:table-cell><text:p>{xml_escape(str(c))}</text:p></table:table-cell>" for c in r
            ) + "</table:table-row>"
            for r in sl["table"]
        )
        frames.append(f"<draw:frame><table:table>{rows_xml}</table:table></draw:frame>")
    notes_xml = ""
    if sl.get("notes"):
        notes_xml = (
            f'<presentation:notes><draw:frame presentation:class="notes"><draw:text-box>'
            f'<text:p>{xml_escape(sl["notes"])}</text:p></draw:text-box></draw:frame></presentation:notes>'
        )
    return f'<draw:page draw:name="Slide {idx}">{"".join(frames)}{notes_xml}</draw:page>'


def odp_build(content: str, title: str = "") -> bytes:
    slides = parse_slides_content(content, title=title)
    pages_xml = "\n    ".join(_slide_to_odp_page_xml(sl, i) for i, sl in enumerate(slides, 1))
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
        'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" '
        'xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0" office:version="1.2">\n'
        f'  <office:body><office:presentation>\n    {pages_xml}\n  </office:presentation></office:body>\n'
        '</office:document-content>\n'
    )
    return _pack_odf("application/vnd.oasis.opendocument.presentation", xml, title=title)


def odp_edit(source, action: str, *, section: str = "", old_text: str = "", new_text: str = "",
             content: str = "", replace_all: bool = False, **_extra) -> tuple[bytes, str]:
    action = (action or "").strip().lower()
    root, _, ns_map = _read_odf_xml_with_ns(source)
    if action == "replace":
        if not old_text:
            raise ValueError("replace requires non-empty old_text")
        done = _replace_in_xml_text(root, old_text, new_text, replace_all)
        return _rewrite_odf_content(source, _serialize_odf_xml(root, ns_map)), f"replaced {done} occurrence(s) in ODP"
    body = root.find(f".//{_q('office', 'presentation')}")
    if body is None:
        raise ValueError("malformed ODP (missing office:presentation)")
    if action == "append":
        raw = content or new_text
        if not raw.strip():
            raise ValueError("append requires slide content")
        new_slides = parse_slides_content(raw)
        existing = len(body.findall(_q("draw", "page")))
        for offset, sl in enumerate(new_slides, 1):
            page_xml = (
                '<w xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" '
                'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
                'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
                'xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0">'
                + _slide_to_odp_page_xml(sl, existing + offset) + "</w>"
            )
            body.append(safe_xml_fromstring(page_xml)[0])
        return _rewrite_odf_content(source, _serialize_odf_xml(root, ns_map)), f"appended {len(new_slides)} slide(s) to ODP"
    if action == "delete":
        if not section:
            raise ValueError("delete requires section with slide numbers, e.g. '2'")
        pages = body.findall(_q("draw", "page"))
        picked = parse_range(section, len(pages), "slide")
        if len(picked) >= len(pages):
            raise ValueError("can't delete every slide of a presentation")
        for i in reversed(picked):
            body.remove(pages[i - 1])
        return _rewrite_odf_content(source, _serialize_odf_xml(root, ns_map)), f"deleted {len(picked)} slide(s) from ODP"
    raise ValueError(f"unsupported ODP edit action {action!r}; use 'replace', 'append', or 'delete'")
