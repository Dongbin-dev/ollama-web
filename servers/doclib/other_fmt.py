"""Ebooks (.epub), email (.eml, .msg), Safari web archives (.webarchive), and Jupyter notebooks (.ipynb)."""

import email
import email.message
import email.policy
import html as _html
import io
import json
import plistlib
import posixpath
import re
import urllib.parse
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from . import (
    MAX_RENDER_PAGES,
    check_source,
    count_html_text,
    html_to_text,
    insert_html_fragment,
    md_to_html,
    parse_md_blocks,
    parse_range,
    replace_html_text,
    safe_xml_fromstring,
    safe_zip_open,
    safe_zip_read,
)
from .pdf_fmt import pdf_render


# --- EPUB ---

def _epub_parse(source) -> tuple[dict, list[tuple[str, str, str]]]:
    """Return (metadata_dict, [(zip_path, chapter_title, text), ...]) from an EPUB."""
    src = check_source(source)
    with safe_zip_open(src) as zf:
        names = set(zf.namelist())
        opf_path = ""
        if "META-INF/container.xml" in names:
            cont = safe_xml_fromstring(safe_zip_read(zf, "META-INF/container.xml"))
            for el in cont.iter():
                if el.tag.endswith("rootfile") and el.attrib.get("full-path"):
                    opf_path = el.attrib["full-path"]
                    break
        if not opf_path:
            opf_path = next((n for n in sorted(names) if n.endswith(".opf")), "")
        if not opf_path or opf_path not in names:
            raise ValueError("not a valid EPUB (missing OPF package file)")
        opf = safe_xml_fromstring(safe_zip_read(zf, opf_path))
        opf_dir = posixpath.dirname(opf_path)

        meta = {}
        manifest: dict[str, tuple[str, str]] = {}
        spine_ids: list[str] = []
        for el in opf.iter():
            local = el.tag.rsplit("}", 1)[-1]
            if local in ("title", "creator", "language", "publisher", "date") and (el.text or "").strip():
                meta.setdefault(local, el.text.strip())
            elif local == "item" and el.attrib.get("id") and el.attrib.get("href"):
                manifest[el.attrib["id"]] = (el.attrib["href"], el.attrib.get("media-type", ""))
            elif local == "itemref" and el.attrib.get("idref"):
                spine_ids.append(el.attrib["idref"])

        chapters = []
        for idref in spine_ids:
            href, mtype = manifest.get(idref, ("", ""))
            if not href or (mtype and "html" not in mtype and "xml" not in mtype):
                continue
            href = urllib.parse.unquote(href.split("#", 1)[0])
            full = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else posixpath.normpath(href)
            if full not in names:
                continue
            raw_html = safe_zip_read(zf, full).decode("utf-8", errors="replace")
            title_m = re.search(r"<(?:title|h1|h2)[^>]*>(.*?)</(?:title|h1|h2)>", raw_html, re.IGNORECASE | re.DOTALL)
            ch_title = _html.unescape(re.sub(r"<[^>]+>", "", title_m.group(1))).strip() if title_m else Path(full).stem
            text = html_to_text(raw_html)
            if text:
                chapters.append((full, ch_title or Path(full).stem, text))
        return meta, chapters


def epub_info(source) -> str:
    src = check_source(source)
    meta, chapters = _epub_parse(src)
    words = sum(len(t.split()) for _, _, t in chapters)
    lines = ["Format: EPUB", f"Chapters: {len(chapters)}", f"Words (approx): {words:,}"]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    for k, label in (("title", "Title"), ("creator", "Author"), ("language", "Language"), ("publisher", "Publisher")):
        if val := meta.get(k):
            lines.append(f"{label}: {val}")
    if chapters:
        lines.append("Chapters:")
        for i, (_, title, text) in enumerate(chapters[:50], 1):
            lines.append(f"  {i}. {title[:80]} ({len(text.split()):,} words)")
        if len(chapters) > 50:
            lines.append(f"  ... ({len(chapters) - 50} more chapters)")
    return "\n".join(lines)


def epub_read(source, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    _, chapters = _epub_parse(source)
    total = len(chapters)
    if total == 0:
        return "(empty EPUB)", "0 chapters"
    if section:
        if re.fullmatch(r"[\d,\-\s]+", section.strip()):
            picked = parse_range(section, total, "chapter")
        else:
            needle = section.strip().lower()
            picked = [i for i, (_, t, _) in enumerate(chapters, 1) if needle in t.lower()]
            if not picked:
                raise ValueError(f"no chapter matching {section!r} in EPUB")
    else:
        s = max(1, start)
        if s > total:
            return f"[start {s} is past the end; EPUB has {total} chapters]", f"{total} chapters"
        end = min(total, s + max_items - 1) if max_items > 0 else total
        picked = list(range(s, end + 1))
    parts = [f"--- chapter {i} of {total}: {chapters[i - 1][1]} ---\n{chapters[i - 1][2]}" for i in picked]
    note = f"{total} chapter{'' if total == 1 else 's'}" if len(picked) == total else f"{len(picked)} of {total} chapters"
    return "\n\n".join(parts), note


def epub_render(source, pages: str = "1", max_pages: int = MAX_RENDER_PAGES) -> list[tuple[int, bytes, str]]:
    return pdf_render(source, pages=pages, max_pages=max_pages, filetype="epub")


def _build_epub_from_chapters(chapters: list[tuple[str, str]], title: str = "Untitled") -> bytes:
    """Create a valid EPUB 3 archive from [(chapter_title, html_body), ...]."""
    book_id = f"urn:uuid:{uuid.uuid4()}"
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        '  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>\n'
        '</container>\n'
    )
    manifest_items = ['    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>']
    spine_items = []
    nav_links = []
    chapter_files: list[tuple[str, bytes]] = []

    for idx, (ch_title, body_html) in enumerate(chapters, 1):
        fname = f"ch{idx:03d}.xhtml"
        manifest_items.append(f'    <item id="ch{idx}" href="{fname}" media-type="application/xhtml+xml"/>')
        spine_items.append(f'    <itemref idref="ch{idx}"/>')
        nav_links.append(f'      <li><a href="{fname}">{xml_escape(ch_title)}</a></li>')
        xhtml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE html>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml">\n'
            f'<head><meta charset="utf-8"/><title>{xml_escape(ch_title)}</title></head>\n'
            f'<body>\n{body_html}\n</body>\n</html>\n'
        )
        chapter_files.append((f"OEBPS/{fname}", xhtml.encode("utf-8")))

    nav_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">\n'
        f'<head><meta charset="utf-8"/><title>{xml_escape(title)}</title></head>\n'
        f'<body><nav epub:type="toc"><h1>{xml_escape(title)}</h1><ol>\n'
        + "\n".join(nav_links) + "\n</ol></nav></body>\n</html>\n"
    )
    opf_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        f'    <dc:identifier id="uid">{book_id}</dc:identifier>\n'
        f'    <dc:title>{xml_escape(title)}</dc:title>\n'
        '    <dc:language>en</dc:language>\n'
        '  </metadata>\n'
        '  <manifest>\n' + "\n".join(manifest_items) + '\n  </manifest>\n'
        '  <spine>\n' + "\n".join(spine_items) + '\n  </spine>\n'
        '</package>\n'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", opf_xml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        for path_in_zip, data in chapter_files:
            zf.writestr(path_in_zip, data, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def epub_build(content: str, title: str = "") -> bytes:
    import markdown

    md_text = content or ""
    # Split into chapters at top-level '# Heading' if there are multiple H1 sections.
    parts = re.split(r"(?m)^(?=#\s+)", md_text)
    chapters = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        m = re.match(r"^#\s+(.+)", p)
        ch_title = m.group(1).strip() if m else (title or f"Chapter {len(chapters) + 1}")
        body_html = markdown.markdown(p, extensions=["tables", "fenced_code", "sane_lists"], output_format="xhtml")
        chapters.append((ch_title, body_html))
    if not chapters:
        chapters = [(title or "Chapter 1", "<p></p>")]
    book_title = title or chapters[0][0]
    return _build_epub_from_chapters(chapters, title=book_title)


def _find_opf_path(files: dict[str, tuple[zipfile.ZipInfo, bytes]]) -> str:
    if "META-INF/container.xml" in files:
        cont = safe_xml_fromstring(files["META-INF/container.xml"][1])
        for el in cont.iter():
            if el.tag.endswith("rootfile") and el.attrib.get("full-path"):
                return el.attrib["full-path"]
    return next((n for n in sorted(files) if n.endswith(".opf")), "")


def _repack_epub(files: dict[str, tuple[zipfile.ZipInfo, bytes]], extra: list[tuple[str, bytes]] = ()) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zout:
        ordered = [k for k in files if k == "mimetype"] + [k for k in files if k != "mimetype"]
        for name in ordered:
            info, data = files[name]
            ctype = zipfile.ZIP_STORED if name == "mimetype" else info.compress_type
            zout.writestr(name, data, compress_type=ctype)
        for name, data in extra:
            zout.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)
    return out.getvalue()


def _append_epub_chapter_in_place(src: Path | bytes, text: str, existing_count: int) -> tuple[bytes, str]:
    import markdown

    with safe_zip_open(src) as zin:
        files = {info.filename: (info, safe_zip_read(zin, info.filename)) for info in zin.infolist()}
    opf_path = _find_opf_path(files)
    if not opf_path or opf_path not in files:
        raise ValueError("not a valid EPUB (missing OPF package file)")

    opf_raw = files[opf_path][1]
    opf_root = safe_xml_fromstring(opf_raw)
    opf_dir = posixpath.dirname(opf_path)

    # Preserve original XML namespaces on OPF
    ns_map: dict[str, str] = {}
    try:
        for _, (prefix, uri) in ET.iterparse(io.BytesIO(opf_raw), events=("start-ns",)):
            if prefix not in ns_map:
                ns_map[prefix] = uri
    except ET.ParseError:
        pass
    for prefix, uri in ns_map.items():
        ET.register_namespace(prefix, uri)

    m = re.match(r"^\s*#\s+(.+)", text)
    new_title = m.group(1).strip() if m else f"Chapter {existing_count + 1}"

    manifest_el = next((el for el in opf_root.iter() if el.tag.rsplit("}", 1)[-1] == "manifest"), None)
    spine_el = next((el for el in opf_root.iter() if el.tag.rsplit("}", 1)[-1] == "spine"), None)
    if manifest_el is None or spine_el is None:
        raise ValueError("malformed EPUB OPF (missing manifest or spine)")

    opf_ns = opf_root.tag[1:].split("}", 1)[0] if opf_root.tag.startswith("{") else ""
    tag = lambda local: f"{{{opf_ns}}}{local}" if opf_ns else local

    used_ids = {el.attrib.get("id", "") for el in manifest_el}
    idx = existing_count + 1
    while f"ch_app_{idx}" in used_ids:
        idx += 1
    ch_id = f"ch_app_{idx}"

    fnum = existing_count + 1
    while True:
        ch_fname = f"ch_app_{fnum:03d}.xhtml"
        full_ch_path = posixpath.normpath(posixpath.join(opf_dir, ch_fname)) if opf_dir else ch_fname
        if full_ch_path not in files:
            break
        fnum += 1

    body_html = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"], output_format="xhtml")
    xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        f'<head><meta charset="utf-8"/><title>{xml_escape(new_title)}</title></head>\n'
        f'<body>\n{body_html}\n</body>\n</html>\n'
    ).encode("utf-8")

    # Add new chapter to OPF manifest and spine without altering existing chapters or metadata.
    item_el = ET.SubElement(manifest_el, tag("item"))
    item_el.attrib["id"] = ch_id
    item_el.attrib["href"] = ch_fname
    item_el.attrib["media-type"] = "application/xhtml+xml"
    itemref_el = ET.SubElement(spine_el, tag("itemref"))
    itemref_el.attrib["idref"] = ch_id

    opf_info = files[opf_path][0]
    files[opf_path] = (opf_info, ET.tostring(opf_root, encoding="utf-8", xml_declaration=True))

    # Best-effort non-destructive update of EPUB 3 nav document (if present)
    for item in manifest_el:
        props = (item.attrib.get("properties") or "").split()
        href = item.attrib.get("href") or ""
        if "nav" in props and href:
            nav_path = posixpath.normpath(posixpath.join(opf_dir, urllib.parse.unquote(href))) if opf_dir else posixpath.normpath(urllib.parse.unquote(href))
            if nav_path in files:
                nav_info, nav_bytes = files[nav_path]
                nav_str = nav_bytes.decode("utf-8", errors="replace")
                nav_dir = posixpath.dirname(nav_path)
                rel_href = posixpath.relpath(full_ch_path, nav_dir) if nav_dir else full_ch_path
                li = f'      <li><a href="{xml_escape(rel_href)}">{xml_escape(new_title)}</a></li>\n'
                # Insert before closing </ol> of the TOC <nav>
                m_ol = re.search(r"(<nav\b[^>]*>.*?<ol\b[^>]*>.*?)(</ol>)", nav_str, re.IGNORECASE | re.DOTALL)
                if m_ol:
                    nav_str = nav_str[:m_ol.start(2)] + li + nav_str[m_ol.start(2):]
                    files[nav_path] = (nav_info, nav_str.encode("utf-8"))
            break

    return _repack_epub(files, extra=[(full_ch_path, xhtml)]), f"appended chapter {new_title!r} to EPUB"


def epub_edit(source, action: str, *, old_text: str = "", new_text: str = "", content: str = "",
              replace_all: bool = False, **_extra) -> tuple[bytes, str]:
    action = (action or "").strip().lower()
    src = check_source(source)
    _, chapters = _epub_parse(src)
    if action == "replace":
        if not old_text:
            raise ValueError("replace requires non-empty old_text")
        ch_paths = [p for p, _, _ in chapters]
        with safe_zip_open(src) as zin:
            files = {info.filename: (info, safe_zip_read(zin, info.filename)) for info in zin.infolist()}
        total_occ = sum(
            count_html_text(files[name][1].decode("utf-8", errors="replace"), old_text)
            for name in ch_paths if name in files
        )
        if total_occ == 0:
            raise ValueError(f"old_text not found in EPUB chapters: {old_text!r}")
        if total_occ > 1 and not replace_all:
            raise ValueError(f"old_text appears {total_occ} times in EPUB; pass replace_all=true")
        done = 0
        for name in ch_paths:
            if name not in files:
                continue
            if not replace_all and done:
                break
            info, data = files[name]
            txt = data.decode("utf-8", errors="replace")
            updated, cnt = replace_html_text(txt, old_text, new_text, replace_all=replace_all)
            if cnt:
                files[name] = (info, updated.encode("utf-8"))
                done += cnt
        return _repack_epub(files), f"replaced {done} occurrence(s) in EPUB"
    if action == "append":
        text = content or new_text
        if not text.strip():
            raise ValueError("append requires non-empty content")
        return _append_epub_chapter_in_place(src, text, len(chapters))
    raise ValueError(f"unsupported EPUB edit action {action!r}; use 'replace' or 'append'")


# --- EML ---

def _parse_eml(source):
    src = check_source(source)
    raw = src if isinstance(src, bytes) else src.read_bytes()
    return email.message_from_bytes(raw, policy=email.policy.default)


def _eml_parts(msg) -> tuple[str, list[str]]:
    plain_parts, html_parts, attachments = [], [], []
    if msg.is_multipart():
        for part in msg.walk():
            if part.is_multipart():
                continue
            disp = part.get_content_disposition()
            fname = part.get_filename()
            ctype = part.get_content_type()
            if disp == "attachment" or fname:
                payload = part.get_payload(decode=True) or b""
                attachments.append(f"{fname or 'attachment'} ({ctype}, {len(payload):,} B)")
                continue
            try:
                content = part.get_content()
            except Exception:
                payload = part.get_payload(decode=True) or b""
                content = payload.decode("utf-8", errors="replace")
            if not isinstance(content, str):
                continue
            if ctype == "text/plain":
                plain_parts.append(content.strip())
            elif ctype == "text/html":
                html_parts.append(html_to_text(content))
    else:
        try:
            content = msg.get_content()
        except Exception:
            content = (msg.get_payload(decode=True) or b"").decode("utf-8", errors="replace")
        if isinstance(content, str):
            if msg.get_content_type() == "text/html":
                html_parts.append(html_to_text(content))
            else:
                plain_parts.append(content.strip())
    body = "\n\n".join(p for p in plain_parts if p) or "\n\n".join(p for p in html_parts if p)
    return body, attachments


def eml_info(source) -> str:
    src = check_source(source)
    msg = _parse_eml(src)
    body, attachments = _eml_parts(msg)
    lines = ["Format: EML (RFC 822 email)"]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    for hdr in ("Subject", "From", "To", "Cc", "Date"):
        if val := msg.get(hdr):
            lines.append(f"{hdr}: {val}")
    lines.append(f"Body words (approx): {len(body.split()):,}")
    if attachments:
        lines.append(f"Attachments ({len(attachments)}): {', '.join(attachments)}")
    return "\n".join(lines)


def eml_read(source, **_extra) -> tuple[str, str]:
    msg = _parse_eml(source)
    body, attachments = _eml_parts(msg)
    hdrs = [f"{h}: {msg[h]}" for h in ("From", "To", "Cc", "Date", "Subject") if msg.get(h)]
    parts = ["\n".join(hdrs), body or "(empty body)"]
    if attachments:
        parts.append("Attachments:\n" + "\n".join(f"- {a}" for a in attachments))
    return "\n\n".join(p for p in parts if p), f"email, {len(attachments)} attachment(s)"


def eml_build(content: str, title: str = "") -> bytes:
    text = (content or "").strip()
    msg = email.message.EmailMessage()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            for k, hdr in (("from", "From"), ("to", "To"), ("cc", "Cc"), ("subject", "Subject"), ("date", "Date")):
                if val := data.get(k) or data.get(hdr):
                    msg[hdr] = str(val)
            if title and not msg.get("Subject"):
                msg["Subject"] = title
            msg.set_content(str(data.get("body") or data.get("content") or ""))
            return msg.as_bytes()
    # Check if already looks like RFC 822 headers + blank line + body
    if re.match(r"^(?:From|To|Subject|Date):", text, re.IGNORECASE):
        parsed = email.message_from_string(text, policy=email.policy.default)
        if title and not parsed.get("Subject"):
            parsed["Subject"] = title
        return parsed.as_bytes()
    if title:
        msg["Subject"] = title
    msg.set_content(text)
    return msg.as_bytes()


def _eml_body_parts(msg) -> tuple[list, list]:
    """Return (plain_parts, html_parts) representing editable body parts, skipping attachments and nested RFC822 messages."""
    plain_parts, html_parts = [], []

    def walk(part):
        disp = part.get_content_disposition()
        fname = part.get_filename()
        if disp == "attachment" or fname:
            return
        if part.is_multipart():
            if part.get_content_maintype() == "message":
                return  # don't mutate forwarded attached emails
            for sub in part.get_payload() or []:
                walk(sub)
            return
        ctype = part.get_content_type()
        if ctype == "text/plain":
            plain_parts.append(part)
        elif ctype == "text/html":
            html_parts.append(part)

    walk(msg)
    return plain_parts, html_parts


def _eml_part_str(part) -> str:
    try:
        content = part.get_content()
        if isinstance(content, str):
            return content
    except Exception:
        pass
    payload = part.get_payload(decode=True) or b""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def _set_eml_part_text(part, new_text: str, subtype: str, *, is_root: bool) -> None:
    disp = part.get("Content-Disposition")
    cid = part.get("Content-ID")
    part.set_content(new_text, subtype=subtype, charset="utf-8")
    if not is_root and "MIME-Version" in part:
        del part["MIME-Version"]
    if disp and "Content-Disposition" not in part:
        part["Content-Disposition"] = disp
    if cid and "Content-ID" not in part:
        part["Content-ID"] = cid


def eml_edit(source, action: str, *, old_text: str = "", new_text: str = "", content: str = "",
             replace_all: bool = False, **_extra) -> tuple[bytes, str]:
    action = (action or "").strip().lower()
    msg = _parse_eml(source)
    plain_parts, html_parts = _eml_body_parts(msg)

    if action == "replace":
        if not old_text:
            raise ValueError("replace requires non-empty old_text")
        plain_occ = sum(_eml_part_str(p).count(old_text) for p in plain_parts)
        html_occ = sum(count_html_text(_eml_part_str(p), old_text) for p in html_parts)
        if plain_occ == 0 and html_occ == 0:
            # Fall back to Subject header if present
            subj = msg.get("Subject")
            if subj and old_text in subj:
                cnt = subj.count(old_text)
                if cnt > 1 and not replace_all:
                    raise ValueError(f"old_text appears {cnt} times in Subject; pass replace_all=true")
                msg.replace_header("Subject", subj.replace(old_text, new_text, -1 if replace_all else 1))
                return msg.as_bytes(policy=email.policy.default), f"replaced {cnt if replace_all else 1} occurrence(s) in EML Subject"
            raise ValueError(f"old_text not found in EML: {old_text!r}")
        if not replace_all and (plain_occ > 1 or html_occ > 1):
            raise ValueError(f"old_text appears {max(plain_occ, html_occ)} times in EML; pass replace_all=true")
        done_plain = 0
        for p in plain_parts:
            cur = _eml_part_str(p)
            if old_text in cur:
                cnt = cur.count(old_text) if replace_all else 1
                updated = cur.replace(old_text, new_text, -1 if replace_all else 1)
                _set_eml_part_text(p, updated, "plain", is_root=(p is msg))
                done_plain += cnt
                if not replace_all:
                    break
        done_html = 0
        for p in html_parts:
            cur = _eml_part_str(p)
            updated, cnt = replace_html_text(cur, old_text, new_text, replace_all=replace_all)
            if cnt:
                _set_eml_part_text(p, updated, "html", is_root=(p is msg))
                done_html += cnt
                if not replace_all:
                    break
        done = max(done_plain, done_html)
        return msg.as_bytes(policy=email.policy.default), f"replaced {done} occurrence(s) in EML"

    if action == "append":
        import markdown

        text = content or new_text
        if not text.strip():
            raise ValueError("append requires non-empty content")
        if plain_parts or html_parts:
            for p in plain_parts:
                cur = _eml_part_str(p)
                updated = (cur.rstrip() + "\n\n" + text + "\n") if cur.strip() else (text + "\n")
                _set_eml_part_text(p, updated, "plain", is_root=(p is msg))
            if html_parts:
                frag = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
                for p in html_parts:
                    cur = _eml_part_str(p)
                    updated = insert_html_fragment(cur, frag)
                    _set_eml_part_text(p, updated, "html", is_root=(p is msg))
        elif msg.is_multipart():
            new_part = email.message.EmailMessage()
            new_part.set_content(text + "\n", subtype="plain", charset="utf-8")
            if "MIME-Version" in new_part:
                del new_part["MIME-Version"]
            msg.attach(new_part)
        else:
            raise ValueError("email has no text body part to append to")
        return msg.as_bytes(policy=email.policy.default), "appended text to EML"

    raise ValueError(f"unsupported EML edit action {action!r}; use 'replace' or 'append'")


# --- MSG (Outlook) ---

def _read_msg_fields(source) -> dict:
    import extract_msg

    src = check_source(source)
    try:
        with extract_msg.openMsg(src if isinstance(src, bytes) else str(src)) as msg:
            body = (msg.body or "").strip()
            if not body and getattr(msg, "htmlBody", None):
                hb = msg.htmlBody
                body = html_to_text(hb.decode("utf-8", errors="replace") if isinstance(hb, bytes) else str(hb))
            atts = []
            for a in getattr(msg, "attachments", None) or []:
                name = getattr(a, "longFilename", None) or getattr(a, "shortFilename", None) or "attachment"
                data = getattr(a, "data", None)
                size = len(data) if isinstance(data, (bytes, bytearray)) else 0
                atts.append(f"{name} ({size:,} B)" if size else str(name))
            return {
                "subject": msg.subject or "",
                "sender": msg.sender or "",
                "to": msg.to or "",
                "cc": msg.cc or "",
                "date": str(msg.date or ""),
                "body": body,
                "attachments": atts,
            }
    except Exception as e:
        raise ValueError(f"can't read Outlook .msg: {e}") from e


def msg_info(source) -> str:
    src = check_source(source)
    d = _read_msg_fields(src)
    lines = ["Format: MSG (Outlook email)"]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    for k, label in (("subject", "Subject"), ("sender", "From"), ("to", "To"), ("cc", "Cc"), ("date", "Date")):
        if d[k]:
            lines.append(f"{label}: {d[k]}")
    lines.append(f"Body words (approx): {len(d['body'].split()):,}")
    if d["attachments"]:
        lines.append(f"Attachments ({len(d['attachments'])}): {', '.join(d['attachments'])}")
    return "\n".join(lines)


def msg_read(source, **_extra) -> tuple[str, str]:
    d = _read_msg_fields(source)
    hdrs = [f"{label}: {d[k]}" for k, label in (("sender", "From"), ("to", "To"), ("cc", "Cc"), ("date", "Date"), ("subject", "Subject")) if d[k]]
    parts = ["\n".join(hdrs), d["body"] or "(empty body)"]
    if d["attachments"]:
        parts.append("Attachments:\n" + "\n".join(f"- {a}" for a in d["attachments"]))
    return "\n\n".join(p for p in parts if p), f"Outlook email, {len(d['attachments'])} attachment(s)"


# --- Safari WebArchive ---

def _parse_webarchive(source) -> dict:
    src = check_source(source)
    raw = src if isinstance(src, bytes) else src.read_bytes()
    try:
        plist = plistlib.loads(raw)
    except Exception as e:
        raise ValueError(f"can't read .webarchive plist: {e}") from e
    main = plist.get("WebMainResource") or {}
    data = main.get("WebResourceData") or b""
    enc = main.get("WebResourceTextEncodingName") or "utf-8"
    mime = main.get("WebResourceMIMEType") or "text/html"
    url = main.get("WebResourceURL") or ""
    try:
        decoded = data.decode(enc, errors="replace")
    except LookupError:
        decoded = data.decode("utf-8", errors="replace")
    text = html_to_text(decoded) if "html" in mime.lower() else decoded.strip()
    subs = len(plist.get("WebSubresources") or [])
    return {"url": url, "mime": mime, "subresources": subs, "text": text}


def webarchive_info(source) -> str:
    src = check_source(source)
    d = _parse_webarchive(src)
    lines = ["Format: Safari WebArchive (.webarchive)"]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    if d["url"]:
        lines.append(f"URL: {d['url']}")
    lines.append(f"MIME type: {d['mime']}")
    lines.append(f"Subresources: {d['subresources']}")
    lines.append(f"Words (approx): {len(d['text'].split()):,}")
    return "\n".join(lines)


def webarchive_read(source, **_extra) -> tuple[str, str]:
    d = _parse_webarchive(source)
    header = f"URL: {d['url']}\n\n" if d["url"] else ""
    return header + (d["text"] or "(empty webarchive)"), f"{len(d['text'].split()):,} words"


def webarchive_build(content: str, title: str = "") -> bytes:
    html = content if content.lstrip().lower().startswith(("<!doctype html", "<html")) else md_to_html(content, title=title)
    plist = {
        "WebMainResource": {
            "WebResourceData": html.encode("utf-8"),
            "WebResourceFrameName": "",
            "WebResourceMIMEType": "text/html",
            "WebResourceTextEncodingName": "UTF-8",
            "WebResourceURL": "about:blank",
        }
    }
    return plistlib.dumps(plist, fmt=plistlib.FMT_BINARY)


# --- Jupyter Notebook (.ipynb) ---

def _load_ipynb(source) -> dict:
    src = check_source(source)
    raw = src if isinstance(src, bytes) else src.read_bytes()
    try:
        nb = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"can't read Jupyter notebook: {e}") from e
    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        raise ValueError("not a valid Jupyter notebook (missing 'cells' list)")
    return nb


def _cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def _format_nb_outputs(outputs: list) -> str:
    lines = []
    for out in outputs or []:
        otype = out.get("output_type", "")
        if otype == "stream":
            txt = "".join(out.get("text") or [])
            if txt.strip():
                lines.append(txt.rstrip())
        elif otype in ("execute_result", "display_data"):
            data = out.get("data") or {}
            if "text/plain" in data:
                txt = "".join(data["text/plain"]) if isinstance(data["text/plain"], list) else str(data["text/plain"])
                lines.append(txt.rstrip())
            elif any(k.startswith("image/") for k in data):
                kinds = [k for k in data if k.startswith("image/")]
                lines.append(f"[embedded {', '.join(kinds)}]")
        elif otype == "error":
            ename = out.get("ename", "Error")
            evalue = out.get("evalue", "")
            lines.append(f"{ename}: {evalue}")
    joined = "\n".join(lines).strip()
    return joined[:2000] + ("\n...[output truncated]" if len(joined) > 2000 else "") if joined else ""


def ipynb_info(source) -> str:
    src = check_source(source)
    nb = _load_ipynb(src)
    cells = nb["cells"]
    md_n = sum(1 for c in cells if c.get("cell_type") == "markdown")
    code_n = sum(1 for c in cells if c.get("cell_type") == "code")
    raw_n = len(cells) - md_n - code_n
    meta = nb.get("metadata") or {}
    kspec = meta.get("kernelspec") or {}
    lang = (meta.get("language_info") or {}).get("name") or kspec.get("language") or ""
    lines = [
        "Format: Jupyter Notebook (.ipynb)",
        f"Cells: {len(cells)} ({code_n} code, {md_n} markdown" + (f", {raw_n} raw)" if raw_n else ")"),
    ]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    if kspec.get("display_name") or lang:
        lines.append(f"Kernel / language: {kspec.get('display_name') or lang}")
    # Outline of headings and first line of code cells
    if cells:
        lines.append("Cell outline:")
        for i, c in enumerate(cells[:50], 1):
            ctype = c.get("cell_type", "?")
            first = (_cell_source(c).strip().splitlines() or ["(empty)"])[0][:70]
            lines.append(f"  {i}. [{ctype}] {first}")
        if len(cells) > 50:
            lines.append(f"  ... ({len(cells) - 50} more cells)")
    return "\n".join(lines)


def ipynb_read(source, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    nb = _load_ipynb(source)
    cells = nb["cells"]
    total = len(cells)
    if total == 0:
        return "(empty notebook)", "0 cells"
    lang = ((nb.get("metadata") or {}).get("language_info") or {}).get("name") or "python"
    if section:
        if section.strip().lower() in ("code", "markdown", "raw"):
            want = section.strip().lower()
            picked = [i for i, c in enumerate(cells, 1) if c.get("cell_type") == want]
        else:
            picked = parse_range(section, total, "cell")
    else:
        s = max(1, start)
        if s > total:
            return f"[start {s} is past the end; notebook has {total} cells]", f"{total} cells"
        end = min(total, s + max_items - 1) if max_items > 0 else total
        picked = list(range(s, end + 1))

    parts = []
    for i in picked:
        c = cells[i - 1]
        ctype = c.get("cell_type", "code")
        src = _cell_source(c).rstrip()
        if ctype == "code":
            ec = c.get("execution_count")
            tag = f"In [{ec}]" if ec is not None else "code"
            block = f"--- cell {i} of {total} ({tag}) ---\n```{lang}\n{src}\n```"
            out = _format_nb_outputs(c.get("outputs") or [])
            if out:
                block += f"\nOutput:\n```\n{out}\n```"
            parts.append(block)
        else:
            parts.append(f"--- cell {i} of {total} ({ctype}) ---\n{src}")
    note = f"{total} cell{'' if total == 1 else 's'}" if len(picked) == total else f"{len(picked)} of {total} cells"
    return "\n\n".join(parts), note


def _make_nb_cell(cell_type: str, source: str) -> dict:
    lines = source.splitlines(keepends=True) if source else []
    cell = {"cell_type": cell_type, "metadata": {}, "source": lines}
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def ipynb_build(content: str, title: str = "") -> bytes:
    text = (content or "").strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
            if isinstance(data, dict) and isinstance(data.get("cells"), list):
                data.setdefault("nbformat", 4)
                data.setdefault("nbformat_minor", 5)
                data.setdefault("metadata", {})
                return (json.dumps(data, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
        except json.JSONDecodeError:
            pass
    if text.startswith("["):
        try:
            items = json.loads(text)
            if isinstance(items, list) and all(isinstance(x, dict) for x in items):
                cells = [_make_nb_cell(x.get("cell_type") or x.get("type") or "code", str(x.get("source") or "")) for x in items]
                nb = {"cells": cells, "metadata": {"language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
                return (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
        except json.JSONDecodeError:
            pass

    # Parse Markdown into alternating markdown and fenced code cells.
    cells = []
    if title and not re.match(r"^\s*#\s+", text):
        cells.append(_make_nb_cell("markdown", f"# {title}"))
    md_buf: list[str] = []

    def flush_md():
        joined = "\n".join(md_buf).strip()
        if joined:
            cells.append(_make_nb_cell("markdown", joined))
        md_buf.clear()

    for b in parse_md_blocks(text):
        if b["type"] == "code":
            flush_md()
            cells.append(_make_nb_cell("code", b["text"]))
        elif b["type"] == "heading":
            md_buf.append(f"{'#' * b['level']} {b['text']}")
        elif b["type"] == "para":
            md_buf.append(b["text"])
        elif b["type"] == "ul":
            md_buf.extend(f"{'  ' * lvl}- {item}" for lvl, item in b["items"])
        elif b["type"] == "ol":
            md_buf.extend(f"{'  ' * lvl}1. {item}" for lvl, item in b["items"])
        elif b["type"] == "quote":
            md_buf.append("\n".join(f"> {l}" for l in b["text"].splitlines()))
        elif b["type"] == "table":
            from . import md_table
            md_buf.append(md_table(b["rows"]))
        elif b["type"] == "hr":
            md_buf.append("---")
    flush_md()
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def ipynb_edit(source, action: str, *, section: str = "", old_text: str = "", new_text: str = "",
               content: str = "", value: str = "", replace_all: bool = False, **_extra) -> tuple[bytes, str]:
    action = (action or "").strip().lower()
    nb = _load_ipynb(source)
    cells = nb["cells"]
    if action == "replace":
        if not old_text:
            raise ValueError("replace requires non-empty old_text")
        picked = parse_range(section, len(cells), "cell") if section else list(range(1, len(cells) + 1))
        total_occ = sum(_cell_source(cells[i - 1]).count(old_text) for i in picked)
        if total_occ == 0:
            raise ValueError(f"old_text not found in notebook: {old_text!r}")
        if total_occ > 1 and not replace_all:
            raise ValueError(f"old_text appears {total_occ} times; pass replace_all=true or narrow with section")
        done = 0
        for i in picked:
            src = _cell_source(cells[i - 1])
            if old_text in src:
                cnt = src.count(old_text) if replace_all else 1
                updated = src.replace(old_text, new_text, -1 if replace_all else 1)
                cells[i - 1]["source"] = updated.splitlines(keepends=True)
                done += cnt
                if not replace_all:
                    break
        summary = f"replaced {done} occurrence(s) in notebook"
    elif action == "append":
        raw = content or value or new_text
        if not raw.strip():
            raise ValueError("append requires cell content")
        ctype = section.strip().lower() if section.strip().lower() in ("code", "markdown", "raw") else "code"
        cells.append(_make_nb_cell(ctype, raw))
        summary = f"appended {ctype} cell #{len(cells)}"
    elif action == "set":
        if not section:
            raise ValueError("set requires section with cell number, e.g. '3'")
        picked = parse_range(section, len(cells), "cell")
        if len(picked) != 1:
            raise ValueError("set takes a single cell number")
        raw = value if value != "" else content
        cells[picked[0] - 1]["source"] = raw.splitlines(keepends=True)
        summary = f"updated cell #{picked[0]}"
    elif action == "delete":
        if not section:
            raise ValueError("delete requires section with cell number(s), e.g. '2' or '3-5'")
        picked = parse_range(section, len(cells), "cell")
        for i in reversed(picked):
            cells.pop(i - 1)
        summary = f"deleted {len(picked)} cell(s) ({section}; now {len(cells)} cells)"
    else:
        raise ValueError(f"unsupported notebook edit action {action!r}; use 'replace', 'append', 'set', or 'delete'")
    return (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8"), summary
