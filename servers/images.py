"""Load an image file for a vision model: scaled down and converted to PNG/JPEG with macOS `sips`, which also
draws SVG. Also finds files named loosely, e.g. a macOS screenshot typed without its special space."""

import shutil
import struct
import subprocess
import tempfile
import unicodedata
import zlib
from pathlib import Path

# .ppm/.pgm/.pbm: e.g. QEMU's screendump, which macOS sips reads too.
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".heic", ".heif", ".tif", ".tiff", ".bmp", ".ppm", ".pgm",
                    ".pbm"}
# Longest side sent to the model. Each ~28px square is one token for Qwen-style vision models, so a
# full Retina screenshot (3000+ px) would cost several thousand tokens; 1568 px keeps text legible.
MAX_SIDE = 1568
SVG_SIDE = 1024  # an SVG is drawn this long on its longest side: ~1,000 image tokens at 4:3, sharp text
MAX_FILE_BYTES = 50_000_000
ZOOM_SIDE = 800  # a region is enlarged to about this long a side (at most MAX_ZOOM times), so 1px details show
MAX_ZOOM = 8


def is_image(path):
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def is_picture(path):
    """An image, or an SVG drawing: load_image draws one, and as text a program reads it too (read_file)."""
    return is_image(path) or Path(path).suffix.lower() == ".svg"


def _loose(name):
    # macOS screenshot names have a narrow no-break space (U+202F) before AM/PM, which nobody types, so any run
    # of spaces matches any other; case doesn't matter, as on macOS disks.
    return " ".join(unicodedata.normalize("NFC", name).split()).casefold()


# Document extensions matched loosely when a bare filename omits its extension (.key is omitted so private keys never match).
DOC_NAMED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".rtf", ".rtfd", ".odt", ".xlsx", ".xls", ".ods", ".csv", ".tsv",
    ".pptx", ".ppt", ".odp", ".pages", ".numbers", ".epub", ".eml", ".msg", ".webarchive", ".ipynb",
}


def find_file(path):
    """path if it exists; else the one entry in its folder named the same apart from spacing and case, or (for
    a name without an extension) the one image or document with that name; else None."""
    path = Path(path)
    try:
        if path.exists():
            return path
        entries = list(path.parent.iterdir())
    except (OSError, ValueError):  # no such folder, a name too long, ...
        return None
    want = _loose(path.name)
    matches = [p for p in entries if _loose(p.name) == want]
    named = IMAGE_EXTENSIONS | {".svg"} | DOC_NAMED_EXTENSIONS
    if not matches and path.suffix.lower() not in named:  # "...3.58.37 PM" has suffix ".37 PM"
        matches = [p for p in entries if _loose(p.stem) == want and p.suffix.lower() in named]
    return matches[0] if len(matches) == 1 else None


def _size(sips, path):
    out = subprocess.run([sips, "-g", "pixelWidth", "-g", "pixelHeight", str(path)],
                         capture_output=True, text=True, timeout=30).stdout
    dims = []
    for line in out.splitlines():
        if line.strip().startswith("pixel"):
            try:
                dims.append(int(line.split(":", 1)[1]))
            except ValueError:
                pass
    if len(dims) != 2 or min(dims) <= 0:
        raise ValueError(f"{path.name}: not a readable image")
    return dims


def image_problem(data):
    """Why Ollama couldn't decode these PNG or JPEG bytes, or None. macOS viewers still show damaged files, with
    the missing part blank, but Ollama refuses them ("png: invalid format: not enough pixel data")."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return _png_problem(data)
    if data.startswith(b"\xff\xd8"):
        # A cut-off JPEG has no end marker. (Some cameras append data after it, so look near the end only.)
        return None if b"\xff\xd9" in data[-65536:] else "it is cut off"
    return "it isn't a PNG or JPEG"


def _png_problem(data):
    pos, header, idat = 8, None, []
    while pos + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        if pos + 12 + size > len(data):
            return "it is cut off"
        if kind == b"IHDR" and size >= 13:
            header = struct.unpack(">IIBBBBB", data[pos + 8:pos + 21])
        elif kind == b"IDAT":
            idat.append(data[pos + 8:pos + 8 + size])
        elif kind == b"IEND":
            break
        pos += 12 + size
    if not header or not idat:
        return "it has no image data"
    width, height, depth, color, _, _, interlaced = header
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color)
    if not channels:
        return "its header is invalid"
    if interlaced:
        return None  # rare; its size is harder to work out
    need = height * (1 + (width * channels * depth + 7) // 8)  # each row: a filter byte, then the pixels
    got, inflate = 0, zlib.decompressobj()
    try:
        for chunk in idat:
            while chunk and got < need:
                got += len(inflate.decompress(chunk, 1 << 20))  # in steps, so memory stays bounded
                chunk = inflate.unconsumed_tail
    except zlib.error:
        return "its pixel data is corrupt"
    return None if got >= need else f"it has only {got * 100 // need}% of its pixel data"


def parse_region(text):
    """(left, top, right, bottom) from 'left,top,right,bottom'; ValueError if it isn't that."""
    try:
        left, top, right, bottom = (int(n) for n in text.replace(" ", "").split(","))
    except ValueError:
        raise ValueError(f"region {text!r} isn't 'left,top,right,bottom' in pixels, e.g. '40,640,240,690'") from None
    if left < 0 or top < 0 or right <= left or bottom <= top:
        raise ValueError(f"region {text!r}: left and top must be at least 0, and right and bottom larger than them")
    return left, top, right, bottom


def load_image(path, region=None):
    """Return (bytes, format, note) ready to send; raises ValueError if it can't be used.

    region (left, top, right, bottom, in the image's pixels, right and bottom excluded) sends only that part,
    enlarged so that small details such as a 1px text cursor show. An SVG is drawn first (SVG_SIDE on its
    longest side), and a region is in the drawing's pixels."""
    path = Path(path)
    if not is_picture(path):
        raise ValueError(f"{path.name}: not an image file ({', '.join(sorted(IMAGE_EXTENSIONS | {'.svg'}))})")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path.name}: {path.stat().st_size / 1e6:.0f} MB is too large")
    if path.suffix.lower() == ".svg":
        return _svg(path, region)
    kind = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg"}.get(path.suffix.lower())
    original = path.read_bytes() if kind else b""
    problem = kind and image_problem(original)
    if problem and (kind == "png" or original.startswith(b"\xff\xd8")):  # converting would hide it: the model would see the blank part as real
        raise ValueError(f"{path.name} is damaged: {problem}. Image viewers may still show part of it, "
                         f"but the model can't read it")
    sips = shutil.which("sips")
    if region and not sips:
        raise ValueError("showing part of an image needs macOS sips")
    if region:
        return _region(sips, path, region)
    if not sips:  # not macOS: send PNG/JPEG unchanged, can't convert anything else
        if not kind or problem:
            raise ValueError(f"{path.name}: {problem or 'only PNG and JPEG are supported without macOS sips'}")
        return original, kind, "original size"
    width, height = _size(sips, path)
    if kind and not problem and max(width, height) <= MAX_SIDE:
        return original, kind, f"{width}x{height}"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "image.jpg"
        cmd = [sips, "-s", "format", "jpeg", "-s", "formatOptions", "85"]
        if max(width, height) > MAX_SIDE:
            cmd += ["-Z", str(MAX_SIDE)]
        subprocess.run([*cmd, str(path), "--out", str(out)], capture_output=True, timeout=60, check=True)
        new_w, new_h = _size(sips, out)
        return out.read_bytes(), "jpeg", f"{width}x{height} -> {new_w}x{new_h} JPEG"


def _svg(path, region):
    """An SVG drawn as PNG, whole or a region of it. macOS's sips draws it (with CoreSVG), but not <marker>s,
    e.g. arrowheads; the note says so when the file has some."""
    sips = shutil.which("sips")
    if not sips:
        raise ValueError(f"{path.name}: drawing an SVG needs macOS sips")
    unshown = "; its <marker>s (e.g. arrowheads) aren't drawn here" if b"<marker" in path.read_bytes() else ""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "drawn.png"
        res = subprocess.run([sips, "-s", "format", "png", "-Z", str(SVG_SIDE), str(path), "--out", str(out)],
                             capture_output=True, text=True, timeout=60)
        if res.returncode or not out.exists():
            first = next((l for l in (res.stderr + res.stdout).splitlines() if "rror" in l), "no picture came out")
            raise ValueError(f"{path.name}: macOS couldn't draw the SVG ({first.strip()})")
        if region:
            data, kind, note = _region(sips, out, region)
            return data, kind, f"drawn at {note}{unshown}"
        width, height = _size(sips, out)
        return out.read_bytes(), "png", f"drawn at {width}x{height}{unshown}"


def _region(sips, path, region):
    width, height = _size(sips, path)
    left, top, right, bottom = region
    right, bottom = min(right, width), min(bottom, height)
    if left >= right or top >= bottom:
        raise ValueError(f"{path.name}: the region is outside the {width}x{height} image")
    w, h = right - left, bottom - top
    zoom = max(1, min(MAX_ZOOM, ZOOM_SIDE // max(w, h)))
    with tempfile.TemporaryDirectory() as tmp:
        part = Path(tmp) / "part.png"  # PNG: no JPEG smudges around thin lines
        run = lambda *args: subprocess.run([sips, *args], capture_output=True, timeout=60, check=True)
        run("-s", "format", "png", "-c", str(h), str(w), "--cropOffset", str(top), str(left), str(path), "--out", str(part))
        if zoom > 1:
            run("-z", str(h * zoom), str(w * zoom), str(part))
        return part.read_bytes(), "png", (f"{width}x{height}; showing {left},{top} to {right},{bottom}"
                                          + (f", enlarged {zoom}x" if zoom > 1 else ""))
