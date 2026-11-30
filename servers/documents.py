"""Text from PDF files, for the model to read: page by page, with page markers."""

import io
import logging
from pathlib import Path

MAX_PAGES = 300  # longer PDFs are cut here; ~1-2 s of extraction per 100 text pages
MAX_FILE_BYTES = 100_000_000

logging.getLogger("pypdf").setLevel(logging.ERROR)  # malformed-but-readable PDFs warn on stderr


def is_pdf(path):
    return Path(path).suffix.lower() == ".pdf"


def pdf_text(source):
    """Return (text, note) from a PDF path or bytes; raises ValueError if it can't be read."""
    from pypdf import PdfReader  # imported here so servers that never see a PDF start faster

    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"{path.name}: {path.stat().st_size / 1e6:.0f} MB is too large")
        source = path.read_bytes()
    try:
        reader = PdfReader(io.BytesIO(source))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("the PDF is password-protected")
        total = len(reader.pages)
        pages = []
        for n, page in enumerate(reader.pages[:MAX_PAGES], 1):
            text = "\n".join(line.rstrip() for line in (page.extract_text() or "").strip().splitlines())
            pages.append(f"--- page {n} of {total} ---\n{text}")
    except ValueError:
        raise
    except Exception as e:  # pypdf raises many exception types on malformed files
        raise ValueError(f"can't read the PDF: {e}") from e
    text = "\n\n".join(pages)
    if not any(p.split("\n", 1)[-1].strip() for p in pages):
        raise ValueError(f"the PDF's {total} page(s) have no text layer (scanned?); open it as an image instead")
    note = f"{total} page{'' if total == 1 else 's'}" + (f", first {MAX_PAGES} extracted" if total > MAX_PAGES else "")
    return text, note
