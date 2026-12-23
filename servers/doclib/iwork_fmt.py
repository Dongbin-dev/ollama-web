"""Apple iWork formats (.pages, .numbers, .key): bundles & ZIP archives via Preview.pdf, pure-Python IWA
(Snappy + Protobuf), legacy iWork '09 XML, and optional AppleScript export when the Apple apps are installed."""

import io
import os
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path

from . import (
    MAX_FILE_BYTES,
    MAX_RENDER_PAGES,
    check_bundle_safe,
    check_source,
    is_bundle,
    is_keynote,
    parse_range,
    safe_bundle_entry,
    safe_xml_fromstring,
    safe_zip_open,
    safe_zip_read,
)
from .pdf_fmt import pdf_read, pdf_render

_MAX_SNAPPY_OUT = 50_000_000


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val, shift = 0, 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("corrupt varint in IWA stream")
    raise ValueError("truncated varint in IWA stream")


def snappy_decompress_block(src: bytes) -> bytes:
    """Pure-Python raw Snappy block decompressor (used inside iWork .iwa chunks)."""
    if not src:
        return b""
    uncomp_len, pos = _read_varint(src, 0)
    if uncomp_len > _MAX_SNAPPY_OUT:
        raise ValueError(f"IWA block expands to {uncomp_len / 1e6:.0f} MB (limit {_MAX_SNAPPY_OUT // 1_000_000} MB)")
    out = bytearray()
    n = len(src)
    while pos < n:
        b = src[pos]
        pos += 1
        tag = b & 0x03
        if tag == 0:  # Literal
            len_code = b >> 2
            if len_code < 60:
                lit_len = len_code + 1
            else:
                extra = len_code - 59
                if pos + extra > n:
                    raise ValueError("truncated Snappy literal length")
                lit_len = int.from_bytes(src[pos:pos + extra], "little") + 1
                pos += extra
            if pos + lit_len > n:
                raise ValueError("truncated Snappy literal payload")
            out.extend(src[pos:pos + lit_len])
            pos += lit_len
        else:
            if tag == 1:  # Copy 1-byte offset
                if pos >= n:
                    raise ValueError("truncated Snappy copy-1")
                copy_len = ((b >> 2) & 0x07) + 4
                offset = ((b & 0xE0) << 3) | src[pos]
                pos += 1
            elif tag == 2:  # Copy 2-byte offset
                if pos + 2 > n:
                    raise ValueError("truncated Snappy copy-2")
                copy_len = (b >> 2) + 1
                offset = struct.unpack_from("<H", src, pos)[0]
                pos += 2
            else:  # Copy 4-byte offset
                if pos + 4 > n:
                    raise ValueError("truncated Snappy copy-4")
                copy_len = (b >> 2) + 1
                offset = struct.unpack_from("<I", src, pos)[0]
                pos += 4
            if offset == 0 or offset > len(out):
                raise ValueError("invalid Snappy copy offset")
            start = len(out) - offset
            if offset >= copy_len:
                out.extend(out[start:start + copy_len])
            else:
                # Overlapping copy (run-length expansion)
                for i in range(copy_len):
                    out.append(out[start + i])
        if len(out) > _MAX_SNAPPY_OUT:
            raise ValueError("Snappy output exceeded safety limit")
    return bytes(out)


def decompress_iwa(raw: bytes) -> bytes:
    """Decompress an iWork .iwa file (sequence of 0x00 + 3-byte LE length + raw Snappy block)."""
    out = bytearray()
    pos, n = 0, len(raw)
    while pos + 4 <= n:
        if raw[pos] != 0:
            break
        chunk_len = raw[pos + 1] | (raw[pos + 2] << 8) | (raw[pos + 3] << 16)
        pos += 4
        if pos + chunk_len > n:
            break
        out.extend(snappy_decompress_block(raw[pos:pos + chunk_len]))
        pos += chunk_len
        if len(out) > _MAX_SNAPPY_OUT:
            break
    return bytes(out)


def _iter_pb_fields(buf: bytes):
    """Yield (field_number, wire_type, value) from a raw Protobuf message."""
    pos, n = 0, len(buf)
    while pos < n:
        try:
            key, pos = _read_varint(buf, pos)
        except ValueError:
            return
        field_num = key >> 3
        wire_type = key & 0x07
        if field_num == 0:
            return
        if wire_type == 0:
            try:
                val, pos = _read_varint(buf, pos)
            except ValueError:
                return
            yield field_num, 0, val
        elif wire_type == 1:
            if pos + 8 > n:
                return
            yield field_num, 1, buf[pos:pos + 8]
            pos += 8
        elif wire_type == 2:
            try:
                length, pos = _read_varint(buf, pos)
            except ValueError:
                return
            if pos + length > n:
                return
            yield field_num, 2, buf[pos:pos + length]
            pos += length
        elif wire_type == 5:
            if pos + 4 > n:
                return
            yield field_num, 5, buf[pos:pos + 4]
            pos += 4
        else:
            return


def _clean_iwork_str(s: str) -> str:
    s = s.replace("\r", "\n").replace("\x0b", "\n").replace("\x0c", "\n").replace("\ufffc", "")
    lines = [line.rstrip() for line in s.splitlines()]
    return "\n".join(line for line in lines if line.strip()).strip()


def _parse_iwa_messages(data: bytes) -> list[str]:
    """Extract readable text from uncompressed IWA ArchiveInfo + Protobuf message payloads."""
    texts: list[str] = []
    pos, n = 0, len(data)
    while pos < n:
        try:
            info_len, pos = _read_varint(data, pos)
        except ValueError:
            break
        if info_len <= 0 or pos + info_len > n:
            break
        info_bytes = data[pos:pos + info_len]
        pos += info_len
        msg_infos: list[tuple[int, int]] = []
        for fnum, wtype, val in _iter_pb_fields(info_bytes):
            if fnum == 2 and wtype == 2:  # MessageInfo
                mtype, mlen = 0, 0
                for mf, mw, mv in _iter_pb_fields(val):
                    if mf == 1 and mw == 0:
                        mtype = mv
                    elif mf == 3 and mw == 0:
                        mlen = mv
                msg_infos.append((mtype, mlen))
        for mtype, mlen in msg_infos:
            if pos + mlen > n:
                return texts
            payload = data[pos:pos + mlen]
            pos += mlen
            if mtype == 2001:  # TSWP.StorageArchive (Pages/Keynote/Numbers text boxes & body)
                for fnum, wtype, val in _iter_pb_fields(payload):
                    if fnum == 3 and wtype == 2:
                        try:
                            cleaned = _clean_iwork_str(val.decode("utf-8"))
                        except UnicodeDecodeError:
                            cleaned = ""
                        if cleaned:
                            texts.append(cleaned)
            elif mtype == 6005:  # TST.TableDataList (Numbers/Pages/Keynote table strings)
                row_vals = []
                for fnum, wtype, val in _iter_pb_fields(payload):
                    if fnum == 3 and wtype == 2:  # ListEntry
                        for ef, ew, ev in _iter_pb_fields(val):
                            if ef == 3 and ew == 2:  # string value
                                try:
                                    s = _clean_iwork_str(ev.decode("utf-8"))
                                except UnicodeDecodeError:
                                    s = ""
                                if s:
                                    row_vals.append(s)
                if row_vals:
                    texts.append(" | ".join(row_vals))
            elif mtype in (1, 2, 6001):  # Sheet / Slide / Table name in field 1 or 4
                for fnum, wtype, val in _iter_pb_fields(payload):
                    if fnum in (1, 4) and wtype == 2 and 1 <= len(val) <= 200:
                        try:
                            s = val.decode("utf-8").strip()
                        except UnicodeDecodeError:
                            continue
                        if s and s.isprintable() and not s.startswith(("http://", "https://", "TS")):
                            texts.append(f"## {s}")
    return texts


def _collect_iwork_entries(source) -> tuple[bytes | None, list[tuple[str, bytes]], bytes | None]:
    """Return (preview_pdf_bytes, [(iwa_name, iwa_bytes), ...], legacy_xml_bytes) from bundle or ZIP."""
    src = check_source(source)
    if isinstance(src, Path) and src.suffix.lower() == ".key" and not is_keynote(src):
        raise ValueError(f"{src.name}: not an Apple Keynote presentation (looks like a private key file)")

    preview_pdf: bytes | None = None
    iwas: list[tuple[str, bytes]] = []
    legacy_xml: bytes | None = None

    if isinstance(src, Path) and is_bundle(src):
        check_bundle_safe(src)
        bundle_root = src.resolve()
        p_pdf = safe_bundle_entry(src, "QuickLook/Preview.pdf", strict=True)
        if p_pdf is not None and p_pdf.is_file():
            if p_pdf.stat().st_size > MAX_FILE_BYTES:
                raise ValueError(f"{src.name}: Preview.pdf exceeds {MAX_FILE_BYTES // 1_000_000} MB limit")
            preview_pdf = p_pdf.read_bytes()
        idx_zip = safe_bundle_entry(src, "Index.zip", strict=True)
        if idx_zip is not None and idx_zip.is_file():
            with safe_zip_open(idx_zip) as izf:
                for name in sorted(izf.namelist()):
                    if name.endswith(".iwa"):
                        iwas.append((name, safe_zip_read(izf, name)))
        idx_dir = safe_bundle_entry(src, "Index", strict=True)
        if idx_dir is not None and idx_dir.is_dir():
            iwa_paths: list[Path] = []
            for dirpath, dirnames, filenames in os.walk(idx_dir, followlinks=False):
                base = Path(dirpath)
                # Never descend into symlinked subdirectories
                safe_dirs = []
                for dname in sorted(dirnames):
                    dp = base / dname
                    if dp.is_symlink():
                        raise ValueError(f"{src.name}: refuses symlink inside bundle ({dp.relative_to(bundle_root)})")
                    safe_dirs.append(dname)
                dirnames[:] = safe_dirs
                for fname in sorted(filenames):
                    if not fname.endswith(".iwa"):
                        continue
                    fp = base / fname
                    checked = safe_bundle_entry(bundle_root, fp.relative_to(bundle_root), strict=True)
                    if checked is not None and checked.is_file():
                        iwa_paths.append(checked)
            total_iwa = 0
            for p in sorted(iwa_paths):
                data = p.read_bytes()
                total_iwa += len(data)
                if total_iwa > MAX_FILE_BYTES:
                    raise ValueError(f"{src.name}: IWA archives exceed {MAX_FILE_BYTES // 1_000_000} MB limit")
                iwas.append((str(p.relative_to(bundle_root)), data))
        for xml_name in ("index.xml", "index.apxl"):
            xp = safe_bundle_entry(src, xml_name, strict=True)
            if xp is not None and xp.is_file():
                if xp.stat().st_size > MAX_FILE_BYTES:
                    raise ValueError(f"{src.name}: {xml_name} exceeds {MAX_FILE_BYTES // 1_000_000} MB limit")
                legacy_xml = xp.read_bytes()
                break
        return preview_pdf, iwas, legacy_xml

    # Single-file ZIP archive (modern iWork default)
    with safe_zip_open(src) as zf:
        names = zf.namelist()
        for candidate in ("QuickLook/Preview.pdf", "preview.pdf"):
            if candidate in names:
                preview_pdf = safe_zip_read(zf, candidate)
                break
        if "Index.zip" in names:
            with safe_zip_open(safe_zip_read(zf, "Index.zip")) as izf:
                for name in sorted(izf.namelist()):
                    if name.endswith(".iwa"):
                        iwas.append((name, safe_zip_read(izf, name)))
        for name in sorted(names):
            if name.endswith(".iwa"):
                iwas.append((name, safe_zip_read(zf, name)))
        for xml_name in ("index.xml", "index.apxl"):
            if xml_name in names:
                legacy_xml = safe_zip_read(zf, xml_name)
                break
    return preview_pdf, iwas, legacy_xml


def _extract_legacy_iwork_xml(xml_bytes: bytes) -> str:
    root = safe_xml_fromstring(xml_bytes)
    chunks = []
    for el in root.iter():
        if el.text and el.text.strip():
            chunks.append(el.text.strip())
    return "\n".join(chunks)


def _extract_iwa_text(iwas: list[tuple[str, bytes]]) -> list[str]:
    sections: list[str] = []
    seen = set()
    for name, raw in iwas:
        # Skip metadata/style-only archives that don't hold user content
        base = Path(name).name.lower()
        if base in ("metadata.iwa", "documentstylesheet.iwa", "viewstate.iwa"):
            continue
        try:
            uncomp = decompress_iwa(raw)
        except ValueError:
            continue
        extracted = _parse_iwa_messages(uncomp)
        deduped = []
        for t in extracted:
            if t not in seen:
                seen.add(t)
                deduped.append(t)
        if deduped:
            sections.append(f"--- {Path(name).stem} ---\n" + "\n\n".join(deduped))
    return sections


def iwork_info(source, fmt_label: str) -> str:
    src = check_source(source)
    preview_pdf, iwas, legacy_xml = _collect_iwork_entries(src)
    lines = [f"Format: Apple {fmt_label.capitalize()} (.{fmt_label.lower()})"]
    if isinstance(src, Path):
        lines.append(f"Container: {'macOS package bundle' if src.is_dir() else 'ZIP archive'}")
        if src.is_file():
            lines.append(f"Size: {src.stat().st_size:,} bytes")
    lines.append(f"QuickLook Preview PDF: {'yes (doc_render supported)' if preview_pdf else 'no'}")
    lines.append(f"IWA archives: {len(iwas)}")
    if legacy_xml:
        lines.append("Legacy XML (iWork '09): yes")
    if preview_pdf:
        try:
            import pymupdf

            with pymupdf.open(stream=preview_pdf, filetype="pdf") as doc:
                lines.append(f"Preview pages: {len(doc)}")
        except Exception:
            pass
    return "\n".join(lines)


def iwork_read(source, fmt_label: str, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    preview_pdf, iwas, legacy_xml = _collect_iwork_entries(source)
    # Prefer QuickLook/Preview.pdf for clean page layout on Pages/Keynote when it has a text layer,
    # or IWA for Numbers (where structured cell strings are cleaner) and whenever Preview.pdf is absent.
    prefer_iwa = fmt_label.lower() == "numbers" or not preview_pdf
    if not prefer_iwa and preview_pdf:
        try:
            text, note = pdf_read(preview_pdf, section=section, start=start, max_items=max_items)
            return text, f"{note} (from QuickLook Preview)"
        except ValueError:
            pass  # Preview PDF had no text layer; fall back to IWA

    if iwas:
        sections = _extract_iwa_text(iwas)
        if sections:
            total = len(sections)
            if section and re.fullmatch(r"[\d,\-\s]+", section.strip()):
                picked = parse_range(section, total, "section")
                out = [sections[i - 1] for i in picked]
            else:
                s = max(1, start)
                end = min(total, s + max_items - 1) if max_items > 0 else total
                out = sections[s - 1:end]
            return "\n\n".join(out), f"{len(out)} IWA section(s)"

    if preview_pdf:
        try:
            text, note = pdf_read(preview_pdf, section=section, start=start, max_items=max_items)
            return text, f"{note} (from QuickLook Preview)"
        except ValueError:
            raise ValueError(
                f"no extractable text in {fmt_label}; QuickLook Preview has images only (use doc_render)"
            ) from None

    if legacy_xml:
        text = _extract_legacy_iwork_xml(legacy_xml)
        if text:
            return text, "legacy iWork '09 XML"

    raise ValueError(f"couldn't extract text from .{fmt_label.lower()} (no Preview.pdf or readable IWA/XML content)")


def iwork_render(source, pages: str = "1", max_pages: int = MAX_RENDER_PAGES) -> list[tuple[int, bytes, str]]:
    preview_pdf, _, _ = _collect_iwork_entries(source)
    if not preview_pdf:
        raise ValueError("this iWork document does not contain a QuickLook/Preview.pdf to render")
    return pdf_render(preview_pdf, pages=pages, max_pages=max_pages)


_IWORK_APP = {"pages": "Pages", "numbers": "Numbers", "key": "Keynote"}
_IWORK_EXPORT_FMT = {
    ("pages", ".pdf"): "PDF", ("pages", ".docx"): "Microsoft Word", ("pages", ".rtf"): "RTF", ("pages", ".epub"): "EPUB",
    ("numbers", ".pdf"): "PDF", ("numbers", ".xlsx"): "Microsoft Excel", ("numbers", ".csv"): "CSV",
    ("key", ".pdf"): "PDF", ("key", ".pptx"): "Microsoft PowerPoint",
}


def iwork_export_via_app(src_path: Path, target_ext: str) -> bytes | None:
    """Export an iWork file via macOS AppleScript if the corresponding Apple app is installed; else None."""
    if src_path.is_dir():
        check_bundle_safe(src_path)
    fmt = src_path.suffix.lower().lstrip(".")
    app = _IWORK_APP.get(fmt)
    export_as = _IWORK_EXPORT_FMT.get((fmt, target_ext.lower()))
    if not app or not export_as or not Path(f"/Applications/{app}.app").exists() or not shutil.which("osascript"):
        return None
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / f"export{target_ext.lower()}"
        script = (
            f'on run argv\n'
            f'  set srcFile to POSIX file (item 1 of argv)\n'
            f'  set dstFile to POSIX file (item 2 of argv)\n'
            f'  tell application "{app}"\n'
            f'    set doc to open srcFile\n'
            f'    export doc to dstFile as {export_as}\n'
            f'    close doc saving no\n'
            f'  end tell\n'
            f'end run\n'
        )
        res = subprocess.run(
            ["osascript", "-e", script, str(src_path), str(out_path)],
            capture_output=True, text=True, timeout=60,
        )
        if res.returncode == 0 and out_path.is_file():
            return out_path.read_bytes()
    return None
