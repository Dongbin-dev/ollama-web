"""Pictures the model shows the user: diagrams it draws (SVG, or Graphviz DOT when `dot` is installed) and
pictures from the web.

Each one is saved in a folder (ollama-web's ~/.ollama_web/pictures), opened in Emacs beside the chat when the
chat runs in vterm (emacs/ollama-web.el), and given back to the model as an image (servers/images.py draws an
SVG), so it sees what the user sees.
"""

import datetime
import http.client
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
from html.parser import HTMLParser
from pathlib import Path

from servers.net import UA, ascii_url

MAX_SVG_CHARS = 200_000
MAX_DOWNLOAD_BYTES = 20_000_000
MAX_PAGE_PICTURES = 15  # a web page's pictures listed for the model to pick from
MIN_PAGE_PICTURE = 48  # pictures a page says are narrower or lower than this (px) are icons, left out
# Kinds both the model (through macOS sips) and Emacs can show; sites that could send AVIF send one of these.
ACCEPT = "image/png,image/jpeg,image/webp,image/gif,image/svg+xml;q=0.9,text/html;q=0.8,*/*;q=0.5"
TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp",
         "image/svg+xml": ".svg", "image/heic": ".heic", "image/heif": ".heif", "image/tiff": ".tiff",
         "image/bmp": ".bmp"}
SIGNATURES = {b"\x89PNG\r\n\x1a\n": ".png", b"\xff\xd8\xff": ".jpg", b"GIF87a": ".gif", b"GIF89a": ".gif"}
SHOWABLE = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"}  # Emacs shows these; others get a PNG copy
# Emacs's vterm runs the Emacs command an escape sequence names, if vterm-eval-cmds allows it.
EMACS_COMMAND = "ollama-web-show-picture"


def graphviz():
    """The path of Graphviz's dot command, or None. Emacs may start the chat without Homebrew on its PATH."""
    return shutil.which("dot") or next(
        (p for p in ("/opt/homebrew/bin/dot", "/usr/local/bin/dot") if os.access(p, os.X_OK)), None)


def new_path(folder, title, ext):
    """A new file in folder, named by the time and title, e.g. 2026-11-29_18-04-05-home-network.svg."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40].strip("-") or "picture"
    stem = f"{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}-{slug}"
    path, n = folder / f"{stem}{ext}", 1
    while path.exists():
        n += 1
        path = folder / f"{stem}-{n}{ext}"
    return path


def private_folder(folder):
    """The folder in folder for the pictures of chats that aren't saved (/private); deleted when ollama-web ends."""
    return folder / f"private-{os.getpid()}"


def remove_private(folder):
    """Delete this ollama-web's private pictures, and those an ollama-web that was killed left behind."""
    for sub in folder.glob("private-*"):
        pid = sub.name.removeprefix("private-")
        if pid == str(os.getpid()) or (pid.isdigit() and not _running(int(pid))):
            shutil.rmtree(sub, ignore_errors=True)


def _running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # someone else's process
        return True
    return True


def svg_problem(svg):
    """Why this SVG text can't be drawn, or None."""
    if len(svg) > MAX_SVG_CHARS:
        return f"the SVG is {len(svg):,} characters; at most {MAX_SVG_CHARS:,}"
    try:
        root = ElementTree.fromstring(svg)
    except ElementTree.ParseError as e:
        return f"the SVG isn't valid XML: {e}"
    if root.tag.rsplit("}", 1)[-1] != "svg":
        return "the SVG must be one <svg> element with everything inside it"
    if root.get("viewBox") is None and (root.get("width") is None or root.get("height") is None):
        return "the <svg> element needs width and height (or a viewBox)"
    return None


def dot_to_svg(dot, source):
    """Graphviz DOT source laid out and drawn as SVG text by the dot command; raises ValueError on a bad graph."""
    if len(source) > MAX_SVG_CHARS:
        raise ValueError(f"the graph is {len(source):,} characters; at most {MAX_SVG_CHARS:,}")
    try:
        res = subprocess.run([dot, "-Tsvg"], input=source, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as e:
        raise ValueError("Graphviz took over a minute; make the graph smaller") from e
    if res.returncode or "<svg" not in res.stdout:
        raise ValueError(f"Graphviz couldn't read the graph: {res.stderr.strip()[:500] or 'no output'}")
    return res.stdout


def showable(path):
    """path, or for a kind Emacs can't show (HEIC, TIFF, BMP) a PNG copy of it beside it."""
    if path.suffix in SHOWABLE or not shutil.which("sips"):
        return path
    png = path.with_suffix(".png")
    subprocess.run(["sips", "-s", "format", "png", str(path), "--out", str(png)], capture_output=True, timeout=60)
    return png if png.exists() else path


class _Pictures(HTMLParser):
    """A page's pictures: (description, address) for its main picture (og:image) and each <img> big enough."""

    def __init__(self, base):
        super().__init__(convert_charrefs=True)
        self.base, self.found, self.seen = base, [], set()

    def _add(self, what, src):
        if not src or src.startswith("data:"):
            return
        url = urllib.parse.urljoin(self.base, src.strip())
        if url.startswith(("http://", "https://")) and url not in self.seen:
            self.seen.add(url)
            self.found.append((" ".join(what.split())[:120], url))

    def handle_starttag(self, tag, attrs):
        a = {k: v or "" for k, v in attrs}
        if tag == "meta" and a.get("property", a.get("name")) in ("og:image", "twitter:image"):
            self._add("the page's main picture", a.get("content"))
        elif tag == "img":
            sizes = [int(v) for k in ("width", "height") if (v := a.get(k, "")).isdigit()]
            if any(s < MIN_PAGE_PICTURE for s in sizes):
                return
            src = a.get("src")
            if not src or src.startswith("data:"):  # lazy loading: a placeholder until it scrolls into view
                srcset = a.get("srcset") or a.get("data-srcset") or ""
                src = (a.get("data-src") or a.get("data-lazy-src") or a.get("data-original")
                       or (srcset.split(",")[0].split() or [""])[0])
            self._add(a.get("alt") or Path(urllib.parse.urlparse(src or "").path).name, src)


def page_pictures(html, base):
    parser = _Pictures(base)
    parser.feed(html)
    return parser.found[:MAX_PAGE_PICTURES]


def download(url):
    """(bytes, extension, []) for the picture at url; for a web page (None, None, its pictures as
    [(description, address), ...]).

    Raises ValueError for anything else: an HTTP error, a file that isn't a picture, one too large."""
    if not url.startswith(("http://", "https://")):
        if not re.match(r"[\w-]+(\.[\w-]+)+(/|$)", url):
            raise ValueError("give a web address (http:// or https://)")
        url = "https://" + url
    try:
        req = urllib.request.Request(ascii_url(url), headers={"User-Agent": UA, "Accept": ACCEPT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read(MAX_DOWNLOAD_BYTES + 1)
            kind, charset = resp.headers.get_content_type(), resp.headers.get_content_charset() or "utf-8"
            url = resp.geturl()  # after redirects, so a page's relative picture addresses resolve
    except urllib.error.HTTPError as e:
        e.close()
        raise ValueError(f"{url}: HTTP {e.code} {e.reason}") from e
    except (OSError, ValueError) as e:  # URLError, timeouts, an address HTTP can't carry
        raise ValueError(f"{url}: {getattr(e, 'reason', e)}") from e
    except http.client.HTTPException as e:  # e.g. the picture cut off midway
        raise ValueError(f"{url}: {type(e).__name__}: {e}") from e
    if len(body) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"{url}: over {MAX_DOWNLOAD_BYTES // 1_000_000} MB")
    ext = TYPES.get(kind) or next((e for sig, e in SIGNATURES.items() if body.startswith(sig)), None)
    if ext:
        return body, ext, []
    if kind in ("text/html", "application/xhtml+xml"):
        try:
            html = body.decode(charset, errors="replace")
        except LookupError:
            html = body.decode("utf-8", errors="replace")
        return None, None, page_pictures(html, url)
    raise ValueError(f"{url} is {kind}, not a picture this can show ({', '.join(sorted(TYPES))})")


def in_emacs_vterm():
    """Whether the chat runs in an Emacs vterm, which runs the commands emacs/ollama-web.el lets it."""
    return "vterm" in os.environ.get("INSIDE_EMACS", "") and sys.stdout.isatty()


def emacs_request(path):
    """The escape sequence that asks Emacs to show the picture at path beside the chat, when the chat runs in an
    Emacs vterm; else "". vterm runs the command (if vterm-eval-cmds allows it: emacs/ollama-web.el adds it) when
    it next redraws the screen, so print it with some text."""
    if not in_emacs_vterm():
        return ""
    quoted = '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'
    return f"\x1b]51;E{EMACS_COMMAND} {quoted}\x1b\\"

