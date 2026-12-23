"""Spreadsheet formats: .xlsx (openpyxl), .xls (xlrd), and .csv/.tsv (stdlib csv)."""

import csv
import datetime
import io
import json
import re
from pathlib import Path

from . import (
    MAX_ROWS,
    check_source,
    check_zip_safety,
    coerce_cell,
    col_letter,
    md_table,
    parse_a1_range,
    parse_md_blocks,
    parse_range,
)


def parse_tabular_content(content: str, default_sheet: str = "Sheet1") -> list[tuple[str, list[list]]]:
    """Parse JSON, Markdown tables, or CSV text into [(sheet_name, rows), ...]."""
    text = (content or "").strip()
    if not text:
        return [(default_sheet, [])]
    # 1. JSON
    if text[0] in ("{", "["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if data is not None:
            if isinstance(data, dict):
                if "sheets" in data and isinstance(data["sheets"], list):
                    sheets = []
                    for i, s in enumerate(data["sheets"], 1):
                        name = str(s.get("name") or f"Sheet{i}")
                        rows = _normalize_rows(s.get("rows") or [])
                        sheets.append((name, rows))
                    if sheets:
                        return sheets
                sheets = []
                for name, val in data.items():
                    if isinstance(val, list):
                        sheets.append((str(name), _normalize_rows(val)))
                if sheets:
                    return sheets
            elif isinstance(data, list):
                return [(default_sheet, _normalize_rows(data))]
    # 2. Markdown tables (preceding heading names the sheet)
    blocks = parse_md_blocks(text)
    sheets = []
    heading = default_sheet
    for block in blocks:
        if block["type"] == "heading":
            heading = block["text"].strip()[:31] or default_sheet
        elif block["type"] == "table" and block["rows"]:
            name = heading
            if any(s[0] == name for s in sheets):
                name = f"{name[:27]}_{len(sheets) + 1}"
            sheets.append((name, [[coerce_cell(c) for c in row] for row in block["rows"]]))
    if sheets:
        return sheets
    # 3. Delimited text fallback (CSV or TSV)
    delim = "\t" if "\t" in text.splitlines()[0] else ","
    rows = [[coerce_cell(c) for c in row] for row in csv.reader(io.StringIO(text), delimiter=delim)]
    return [(default_sheet, rows)]


def _normalize_rows(items: list) -> list[list]:
    if not items:
        return []
    if all(isinstance(x, dict) for x in items):
        cols = list(dict.fromkeys(k for row in items for k in row.keys()))
        return [cols] + [[row.get(c, "") for c in cols] for row in items]
    if all(isinstance(x, (list, tuple)) for x in items):
        return [list(r) for r in items]
    return [[x] for x in items]


def _fmt_cell(val) -> str:
    if val is None:
        return ""
    if isinstance(val, datetime.datetime):
        return val.strftime("%Y-%m-%d %H:%M") if (val.hour or val.minute) else val.strftime("%Y-%m-%d")
    if isinstance(val, datetime.date):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def _match_sheet_name(names: list[str], want: str) -> str:
    if want in names:
        return want
    low = want.strip().lower()
    for n in names:
        if n.lower() == low:
            return n
    raise ValueError(f"no sheet named {want!r}; available sheets: {', '.join(names)}")


def _split_sheet_section(section: str, sheet_names: list[str]) -> tuple[list[str], str]:
    """Split 'Sheet1!A1:D10', 'Sheet1', 'A1:D10', or '1-50' into ([sheet_names], sub_spec)."""
    sec = (section or "").strip()
    if not sec:
        return list(sheet_names), ""
    if "!" in sec:
        sh, _, sub = sec.partition("!")
        sh = sh.strip().strip("'\"")
        return [_match_sheet_name(sheet_names, sh)], sub.strip()
    # Exact or case-insensitive sheet name match takes priority
    for n in sheet_names:
        if n.lower() == sec.lower():
            return [n], ""
    # A1 cell/range or numeric row range applies to first sheet
    if re.fullmatch(r"\$?[A-Za-z]{1,3}\$?\d+(?::\$?[A-Za-z]{1,3}\$?\d+)?", sec) or re.fullmatch(r"[\d,\-\s]+", sec):
        return [sheet_names[0]], sec
    raise ValueError(f"no sheet named {sec!r}; available sheets: {', '.join(sheet_names)}")


# --- XLSX ---

def _open_xlsx(source, data_only: bool = False):
    import openpyxl

    src = check_source(source)
    check_zip_safety(src)
    fp = io.BytesIO(src) if isinstance(src, bytes) else str(src)
    try:
        return openpyxl.load_workbook(fp, data_only=data_only)
    except Exception as e:
        raise ValueError(f"can't read XLSX: {e}") from e


def xlsx_info(source) -> str:
    src = check_source(source)
    wb_val = _open_xlsx(src, data_only=True)
    wb_fml = _open_xlsx(src, data_only=False)
    try:
        lines = ["Format: XLSX", f"Sheets ({len(wb_val.sheetnames)}):"]
        if isinstance(src, Path):
            lines.insert(1, f"Size: {src.stat().st_size:,} bytes")
        props = wb_val.properties
        for attr, label in (("title", "Title"), ("creator", "Author"), ("subject", "Subject")):
            if val := getattr(props, attr, None):
                lines.insert(1, f"{label}: {val}")
        for name in wb_val.sheetnames:
            ws_v, ws_f = wb_val[name], wb_fml[name]
            rows, cols = ws_v.max_row or 0, ws_v.max_column or 0
            headers = []
            if rows >= 1 and cols >= 1:
                for c in range(1, min(cols, 12) + 1):
                    v = ws_v.cell(1, c).value
                    if v is None:
                        v = ws_f.cell(1, c).value
                    if v is not None:
                        headers.append(_fmt_cell(v)[:30])
            hdr_note = f" | row 1: {', '.join(headers)}" if headers else ""
            lines.append(f"  - {name}: {rows} rows x {cols} cols{hdr_note}")
        return "\n".join(lines)
    finally:
        wb_val.close()
        wb_fml.close()


def _xlsx_cell_val(ws_val, ws_fml, r: int, c: int):
    val = ws_val.cell(r, c).value
    if val is None:
        raw = ws_fml.cell(r, c).value
        if raw is not None:
            return raw
    return val


def xlsx_read(source, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    src = check_source(source)
    wb_val = _open_xlsx(src, data_only=True)
    wb_fml = _open_xlsx(src, data_only=False)
    try:
        if not wb_val.sheetnames:
            return "(empty XLSX workbook)", "0 sheets"
        sheets, sub = _split_sheet_section(section, wb_val.sheetnames)
        parts = []
        row_cap = min(max_items, MAX_ROWS) if max_items > 0 else (MAX_ROWS if len(sheets) == 1 else 200)
        for name in sheets:
            ws_v, ws_f = wb_val[name], wb_fml[name]
            max_r, max_c = ws_v.max_row or 0, ws_v.max_column or 0
            if max_r == 0 or max_c == 0:
                parts.append(f"## Sheet: {name}\n(empty)")
                continue
            if sub and re.search(r"[A-Za-z]", sub):
                r1, c1, r2, c2 = parse_a1_range(sub)
                r2 = min(r2, max_r, r1 + MAX_ROWS - 1)
                c2 = min(c2, max_c)
                rows = [[_fmt_cell(_xlsx_cell_val(ws_v, ws_f, r, c)) for c in range(c1, c2 + 1)]
                        for r in range(r1, r2 + 1)]
                hdr = f"## Sheet: {name} ({col_letter(c1)}{r1}:{col_letter(c2)}{r2})"
                parts.append(f"{hdr}\n{md_table(rows)}")
            else:
                if sub:
                    r_idxs = parse_range(sub, max_r, "row")[:row_cap]
                else:
                    s = max(1, start)
                    if s > max_r:
                        parts.append(f"## Sheet: {name}\n[start row {s} is past end ({max_r} rows)]")
                        continue
                    r_idxs = list(range(s, min(max_r, s + row_cap - 1) + 1))
                rows = [[_fmt_cell(_xlsx_cell_val(ws_v, ws_f, r, c)) for c in range(1, max_c + 1)] for r in r_idxs]
                # Trim trailing completely empty rows
                while rows and not any(rows[-1]):
                    rows.pop()
                shown_note = f"rows {r_idxs[0]}-{r_idxs[-1]} of {max_r}" if len(r_idxs) < max_r else f"{max_r} rows x {max_c} cols"
                more = f"\n[call again with start={r_idxs[-1] + 1} for more rows]" if r_idxs[-1] < max_r and not sub else ""
                parts.append(f"## Sheet: {name} ({shown_note})\n{md_table(rows)}{more}")
        note = f"{len(sheets)} of {len(wb_val.sheetnames)} sheet(s)" if len(sheets) != len(wb_val.sheetnames) else f"{len(sheets)} sheet(s)"
        return "\n\n".join(parts), note
    finally:
        wb_val.close()
        wb_fml.close()


def _populate_xlsx_sheet(ws, rows: list[list]):
    from openpyxl.styles import Font

    bold = Font(bold=True)
    col_widths: dict[int, int] = {}
    for r_idx, row in enumerate(rows, 1):
        for c_idx, val in enumerate(row, 1):
            coerced = coerce_cell(val)
            cell = ws.cell(r_idx, c_idx, coerced)
            if r_idx == 1:
                cell.font = bold
            w = min(50, max(8, len(str(coerced or "")) + 2))
            if w > col_widths.get(c_idx, 0):
                col_widths[c_idx] = w
    for c_idx, width in col_widths.items():
        ws.column_dimensions[col_letter(c_idx)].width = width


def xlsx_build(content: str, title: str = "") -> bytes:
    import openpyxl

    sheets = parse_tabular_content(content, default_sheet=(title[:31] if title else "Sheet1"))
    wb = openpyxl.Workbook()
    if title:
        wb.properties.title = title
    for idx, (name, rows) in enumerate(sheets):
        clean_name = re.sub(r"[\[\]:*?/\\]", "_", name)[:31] or f"Sheet{idx + 1}"
        ws = wb.active if idx == 0 else wb.create_sheet(clean_name)
        ws.title = clean_name
        _populate_xlsx_sheet(ws, rows)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def xlsx_edit(source, action: str, *, section: str = "", old_text: str = "", new_text: str = "",
              content: str = "", value: str = "", replace_all: bool = False, **_extra) -> tuple[bytes, str]:
    action = (action or "").strip().lower()
    wb = _open_xlsx(source, data_only=False)
    try:
        if action in ("set", "set_cell", "set_range"):
            if not section:
                raise ValueError("set requires section with cell or range, e.g. 'B3' or 'Sales!A1:C2'")
            sheets, sub = _split_sheet_section(section, wb.sheetnames)
            if not sub:
                raise ValueError(f"section {section!r} must include a cell or range like 'Sheet!B3' or 'A1:C2'")
            ws = wb[sheets[0]]
            r1, c1, r2, c2 = parse_a1_range(sub)
            raw = value if value != "" else content
            if r1 == r2 and c1 == c2:
                ws.cell(r1, c1, coerce_cell(raw))
                summary = f"set {ws.title}!{col_letter(c1)}{r1} = {raw!r}"
            else:
                parsed = parse_tabular_content(raw)[0][1]
                written = 0
                for dr, row in enumerate(parsed):
                    if r1 + dr > r2:
                        break
                    for dc, cell_val in enumerate(row):
                        if c1 + dc > c2:
                            break
                        ws.cell(r1 + dr, c1 + dc, coerce_cell(cell_val))
                        written += 1
                summary = f"updated {written} cell(s) in {ws.title}!{sub}"
        elif action == "append":
            ws_name = _match_sheet_name(wb.sheetnames, section) if section else wb.active.title
            ws = wb[ws_name]
            raw = content or value or new_text
            if not raw.strip():
                raise ValueError("append requires rows in content (JSON list, Markdown table, or CSV)")
            # Support single JSON row like ["a", 1] as 1 row rather than N 1-cell rows
            rows = None
            stripped = raw.strip()
            if stripped.startswith("["):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, list) and parsed and not isinstance(parsed[0], (list, dict)):
                        rows = [parsed]
                except json.JSONDecodeError:
                    pass
            if rows is None:
                rows = parse_tabular_content(raw)[0][1]
            for row in rows:
                ws.append([coerce_cell(v) for v in row])
            summary = f"appended {len(rows)} row(s) to sheet {ws.title!r}"
        elif action == "add_sheet":
            name = re.sub(r"[\[\]:*?/\\]", "_", (section or "").strip())[:31]
            if not name:
                raise ValueError("add_sheet requires section with the new sheet name")
            if name in wb.sheetnames:
                raise ValueError(f"sheet {name!r} already exists")
            ws = wb.create_sheet(name)
            if (content or "").strip():
                _populate_xlsx_sheet(ws, parse_tabular_content(content)[0][1])
            summary = f"added sheet {name!r}"
        elif action == "replace":
            if not old_text:
                raise ValueError("replace requires non-empty old_text")
            target_sheets = [_match_sheet_name(wb.sheetnames, section)] if section else list(wb.sheetnames)
            matches = []
            for sname in target_sheets:
                ws = wb[sname]
                for row in ws.iter_rows():
                    for cell in row:
                        if isinstance(cell.value, str) and old_text in cell.value:
                            matches.append(cell)
            if not matches:
                raise ValueError(f"old_text not found in XLSX: {old_text!r}")
            total_occ = sum(c.value.count(old_text) for c in matches)
            if total_occ > 1 and not replace_all:
                raise ValueError(f"old_text appears {total_occ} times; pass replace_all=true or narrow with section")
            done = 0
            for cell in matches:
                count = cell.value.count(old_text) if replace_all else 1
                cell.value = cell.value.replace(old_text, new_text, -1 if replace_all else 1)
                done += count
                if not replace_all:
                    break
            summary = f"replaced {done} occurrence(s) in XLSX"
        elif action == "delete":
            if not section:
                raise ValueError("delete requires section: sheet name ('OldSheet') or rows ('Sheet1!3-5' or '3-5')")
            sheets, sub = _split_sheet_section(section, wb.sheetnames)
            ws = wb[sheets[0]]
            if not sub:
                if len(wb.sheetnames) <= 1:
                    raise ValueError("can't delete the only sheet in a workbook")
                del wb[ws.title]
                summary = f"deleted sheet {ws.title!r}"
            else:
                idxs = parse_range(sub, ws.max_row or 0, "row")
                for r in reversed(idxs):
                    ws.delete_rows(r, 1)
                summary = f"deleted {len(idxs)} row(s) ({sub}) from sheet {ws.title!r}"
        else:
            raise ValueError(
                f"unsupported XLSX edit action {action!r}; use 'set', 'append', 'replace', 'delete', or 'add_sheet'"
            )
        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue(), summary
    finally:
        wb.close()


# --- Legacy XLS (xlrd) ---

def _open_xls(source):
    import xlrd

    src = check_source(source)
    try:
        if isinstance(src, bytes):
            return xlrd.open_workbook(file_contents=src)
        return xlrd.open_workbook(str(src))
    except Exception as e:
        raise ValueError(f"can't read XLS: {e}") from e


def _xls_cell_str(wb, cell) -> str:
    import xlrd

    if cell.ctype == xlrd.XL_CELL_EMPTY:
        return ""
    if cell.ctype == xlrd.XL_CELL_DATE:
        try:
            y, m, d, h, mi, _ = xlrd.xldate_as_tuple(cell.value, wb.datemode)
            return f"{y:04d}-{m:02d}-{d:02d} {h:02d}:{mi:02d}" if (h or mi) else f"{y:04d}-{m:02d}-{d:02d}"
        except Exception:
            return str(cell.value)
    if cell.ctype == xlrd.XL_CELL_BOOLEAN:
        return "TRUE" if cell.value else "FALSE"
    return _fmt_cell(cell.value)


def xls_info(source) -> str:
    src = check_source(source)
    wb = _open_xls(src)
    lines = ["Format: XLS (legacy Excel)"]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    lines.append(f"Sheets ({wb.nsheets}):")
    for sh in wb.sheets():
        hdr = [_xls_cell_str(wb, sh.cell(0, c))[:30] for c in range(min(sh.ncols, 12))] if sh.nrows else []
        hdr_note = f" | row 1: {', '.join(h for h in hdr if h)}" if any(hdr) else ""
        lines.append(f"  - {sh.name}: {sh.nrows} rows x {sh.ncols} cols{hdr_note}")
    return "\n".join(lines)


def xls_read(source, section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    wb = _open_xls(source)
    names = wb.sheet_names()
    if not names:
        return "(empty XLS workbook)", "0 sheets"
    sheets, sub = _split_sheet_section(section, names)
    row_cap = min(max_items, MAX_ROWS) if max_items > 0 else (MAX_ROWS if len(sheets) == 1 else 200)
    parts = []
    for name in sheets:
        sh = wb.sheet_by_name(name)
        if sh.nrows == 0 or sh.ncols == 0:
            parts.append(f"## Sheet: {name}\n(empty)")
            continue
        if sub and re.search(r"[A-Za-z]", sub):
            r1, c1, r2, c2 = parse_a1_range(sub)
            r2, c2 = min(r2, sh.nrows, r1 + MAX_ROWS - 1), min(c2, sh.ncols)
            rows = [[_xls_cell_str(wb, sh.cell(r - 1, c - 1)) for c in range(c1, c2 + 1)] for r in range(r1, r2 + 1)]
            parts.append(f"## Sheet: {name} ({col_letter(c1)}{r1}:{col_letter(c2)}{r2})\n{md_table(rows)}")
        else:
            if sub:
                r_idxs = parse_range(sub, sh.nrows, "row")[:row_cap]
            else:
                s = max(1, start)
                if s > sh.nrows:
                    parts.append(f"## Sheet: {name}\n[start row {s} is past end ({sh.nrows} rows)]")
                    continue
                r_idxs = list(range(s, min(sh.nrows, s + row_cap - 1) + 1))
            rows = [[_xls_cell_str(wb, sh.cell(r - 1, c)) for c in range(sh.ncols)] for r in r_idxs]
            shown_note = f"rows {r_idxs[0]}-{r_idxs[-1]} of {sh.nrows}" if len(r_idxs) < sh.nrows else f"{sh.nrows} rows x {sh.ncols} cols"
            parts.append(f"## Sheet: {name} ({shown_note})\n{md_table(rows)}")
    return "\n\n".join(parts), f"{len(sheets)} sheet(s)"


# --- CSV / TSV ---

def _read_csv_rows(source, delimiter: str) -> list[list[str]]:
    src = check_source(source)
    raw = src if isinstance(src, bytes) else src.read_bytes()
    text = raw.decode("utf-8-sig", errors="replace")
    return list(csv.reader(io.StringIO(text), delimiter=delimiter))


def csv_info(source, delimiter: str = ",") -> str:
    src = check_source(source)
    rows = _read_csv_rows(src, delimiter)
    cols = max((len(r) for r in rows), default=0)
    fmt = "TSV" if delimiter == "\t" else "CSV"
    lines = [f"Format: {fmt}", f"Rows: {len(rows):,}", f"Columns: {cols}"]
    if isinstance(src, Path):
        lines.append(f"Size: {src.stat().st_size:,} bytes")
    if rows:
        lines.append(f"Header (row 1): {', '.join(c[:30] for c in rows[0][:20])}")
    return "\n".join(lines)


def csv_read(source, delimiter: str = ",", section: str = "", start: int = 1, max_items: int = 0) -> tuple[str, str]:
    rows = _read_csv_rows(source, delimiter)
    total = len(rows)
    if total == 0:
        return "(empty table)", "0 rows"
    row_cap = min(max_items, MAX_ROWS) if max_items > 0 else MAX_ROWS
    if section and re.search(r"[A-Za-z]", section):
        r1, c1, r2, c2 = parse_a1_range(section)
        r2 = min(r2, total, r1 + MAX_ROWS - 1)
        picked = [[row[c - 1] if c - 1 < len(row) else "" for c in range(c1, c2 + 1)] for row in rows[r1 - 1:r2]]
        return md_table(picked), f"{section} of {total} rows"
    if section:
        r_idxs = parse_range(section, total, "row")[:row_cap]
    else:
        s = max(1, start)
        if s > total:
            return f"[start row {s} is past end ({total} rows)]", f"{total} rows"
        r_idxs = list(range(s, min(total, s + row_cap - 1) + 1))
    picked = [rows[r - 1] for r in r_idxs]
    more = f"\n[call again with start={r_idxs[-1] + 1} for more rows]" if r_idxs[-1] < total and not section else ""
    note = f"{total} rows" if len(r_idxs) == total else f"rows {r_idxs[0]}-{r_idxs[-1]} of {total}"
    return md_table(picked) + more, note


def _dump_csv(rows: list[list], delimiter: str) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
    for r in rows:
        writer.writerow(["" if v is None else v for v in r])
    return buf.getvalue().encode("utf-8")


def csv_build(content: str, delimiter: str = ",") -> bytes:
    rows = parse_tabular_content(content)[0][1]
    return _dump_csv(rows, delimiter)


def csv_edit(source, action: str, *, delimiter: str = ",", section: str = "", old_text: str = "",
             new_text: str = "", content: str = "", value: str = "", replace_all: bool = False, **_extra) -> tuple[bytes, str]:
    action = (action or "").strip().lower()
    rows = _read_csv_rows(source, delimiter)
    if action in ("set", "set_cell", "set_range"):
        if not section:
            raise ValueError("set requires section with cell or range, e.g. 'B3' or 'A1:C2'")
        r1, c1, r2, c2 = parse_a1_range(section)
        while len(rows) < r2:
            rows.append([])
        for r in range(r1 - 1, r2):
            while len(rows[r]) < c2:
                rows[r].append("")
        raw = value if value != "" else content
        if r1 == r2 and c1 == c2:
            rows[r1 - 1][c1 - 1] = str(raw)
            summary = f"set {col_letter(c1)}{r1} = {raw!r}"
        else:
            parsed = parse_tabular_content(raw)[0][1]
            written = 0
            for dr, prow in enumerate(parsed):
                if r1 + dr > r2:
                    break
                for dc, val in enumerate(prow):
                    if c1 + dc > c2:
                        break
                    rows[r1 - 1 + dr][c1 - 1 + dc] = str(val)
                    written += 1
            summary = f"updated {written} cell(s) in {section}"
        return _dump_csv(rows, delimiter), summary
    if action == "append":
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
        rows.extend([[str(v) for v in r] for r in new_rows])
        return _dump_csv(rows, delimiter), f"appended {len(new_rows)} row(s)"
    if action == "replace":
        if not old_text:
            raise ValueError("replace requires non-empty old_text")
        total_occ = sum(cell.count(old_text) for row in rows for cell in row)
        if total_occ == 0:
            raise ValueError(f"old_text not found: {old_text!r}")
        if total_occ > 1 and not replace_all:
            raise ValueError(f"old_text appears {total_occ} times; pass replace_all=true")
        done = 0
        for row in rows:
            for c_idx, cell in enumerate(row):
                if old_text in cell:
                    count = cell.count(old_text) if replace_all else 1
                    row[c_idx] = cell.replace(old_text, new_text, -1 if replace_all else 1)
                    done += count
                    if not replace_all:
                        break
            if done and not replace_all:
                break
        return _dump_csv(rows, delimiter), f"replaced {done} occurrence(s)"
    if action == "delete":
        if not section:
            raise ValueError("delete requires section with row numbers, e.g. '2' or '3-5'")
        idxs = parse_range(section, len(rows), "row")
        for r in reversed(idxs):
            rows.pop(r - 1)
        return _dump_csv(rows, delimiter), f"deleted {len(idxs)} row(s) ({section})"
    raise ValueError(f"unsupported CSV/TSV edit action {action!r}; use 'set', 'append', 'replace', or 'delete'")
