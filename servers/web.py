"""MCP server that gives a model web access: web_search and web_fetch (web pages and PDFs).

web_search uses Ollama's web search API when OLLAMA_API_KEY is set (a free key from
https://ollama.com/settings/keys; queries then go to ollama.com), and DuckDuckGo otherwise or if that fails.
web_fetch reads pages directly, and opens them in a real browser (Google Chrome, or Playwright's Chromium) when
a site blocks simple readers with a bot check or the page needs JavaScript.
"""

import contextlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from typing import Annotated

from documents import pdf_text
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "").strip()
MAX_DOWNLOAD_BYTES = 30_000_000  # PDFs larger than this aren't fetched; HTML is cut here
MAX_SNIPPET_CHARS = 500  # per search result; Ollama's results can carry long page extracts
MAX_FETCH_CHARS = 5000  # pages up to this size come back whole; longer ones are cut here without a query
BROWSER_WAIT = 15  # seconds a bot check may take to let the browser through
# A bot check's page (e.g. Cloudflare's "Just a moment..."), told apart from a real page by its title.
BOT_CHECK = re.compile(r"<title>[^<]*(just a moment|attention required|are you a robot|verify you are human|"
                       r"access denied|pardon our interruption)[^<]*</title>", re.IGNORECASE)
NEEDS_JAVASCRIPT = re.compile(r"enable javascript|javascript (is )?(required|disabled)|requires javascript",
                              re.IGNORECASE)
EXCERPT_CHARS = 3000  # budget for query-matched passages from long pages
CHUNK_CHARS = 400  # target passage size for matching
STOPWORDS = frozenset(
    "a an and are as at be by did do does for from has have how i in is it its me of on or "
    "page that the this to was were what when where which who why will with".split()
)

mcp = MCPServer(
    "web",
    instructions=(
        "You have internet access via web_search and web_fetch. Use them for anything current, "
        "factual, or that you are unsure about. If the search snippets already answer the question, "
        "answer from them; only web_fetch a page when you need its details, and pass query with what "
        "you are looking for so long pages return the relevant passages. Cite source URLs."
    ),
    log_level="WARNING",
)

READS = ToolAnnotations(read_only_hint=True, open_world_hint=True)


class BotCheck(ToolError):
    """The site answered with a bot check instead of the page (only a real browser gets through)."""


def is_bot_check(html):
    return len(html) < 200_000 and bool(BOT_CHECK.search(html[:20_000]))


def http_fetch(url, data=None, timeout=20):
    """(body bytes, content type, charset) of url; bodies over MAX_DOWNLOAD_BYTES are cut there."""
    req = urllib.request.Request(url, data=data, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(MAX_DOWNLOAD_BYTES + 1)
            return body, resp.headers.get_content_type(), resp.headers.get_content_charset() or "utf-8"
    except urllib.error.HTTPError as e:
        with e:
            body = e.read(200_000).decode("utf-8", errors="replace")
        if e.code in (403, 429, 503) and is_bot_check(body):
            raise BotCheck(f"{url}: the site blocks simple readers with a bot check (HTTP {e.code})") from e
        raise ToolError(f"{url}: {e}") from e
    except OSError as e:  # URLError, timeouts; ToolError passes the message to the model
        raise ToolError(f"{url}: {e}") from e


def decode(body, charset):
    try:
        return body[:MAX_DOWNLOAD_BYTES].decode(charset, errors="replace")
    except LookupError:  # a charset name Python doesn't know
        return body[:MAX_DOWNLOAD_BYTES].decode("utf-8", errors="replace")


def http_get(url, data=None, timeout=20):
    body, _, charset = http_fetch(url, data, timeout)
    return decode(body, charset)


class _DDGParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results, self._field = [], None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        cls = attrs.get("class", "")
        if tag == "a" and "result__a" in cls:
            href = attrs.get("href", "")
            # DDG sometimes wraps links: //duckduckgo.com/l/?uddg=<real url>
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            self.results.append({"title": "", "url": qs.get("uddg", [href])[0], "snippet": ""})
            self._field = "title"
        elif "result__snippet" in cls and self.results:
            self._field = "snippet"

    def handle_endtag(self, tag):
        if tag in ("a", "td", "div"):
            self._field = None

    def handle_data(self, data):
        if self._field and self.results:
            self.results[-1][self._field] += data


def ollama_search(query, max_results):
    """Results from Ollama's web search API (https://docs.ollama.com/capabilities/web-search)."""
    req = urllib.request.Request(
        "https://ollama.com/api/web_search",
        data=json.dumps({"query": query, "max_results": max(1, min(max_results, 10))}).encode(),
        headers={"Authorization": f"Bearer {OLLAMA_API_KEY}", "Content-Type": "application/json", "User-Agent": UA},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        results = json.load(resp)["results"]
    return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")} for r in results]


def duckduckgo_search(query, max_results):
    body = urllib.parse.urlencode({"q": query}).encode()
    page = http_get("https://html.duckduckgo.com/html/", data=body)
    parser = _DDGParser()
    parser.feed(page)
    results = [r for r in parser.results if "duckduckgo.com/y.js" not in r["url"]][:max_results]  # skip ads
    if not results and "anomaly-modal" in page:
        # Bot check after too many searches; saying "No results." would mislead the model.
        hint = "" if OLLAMA_API_KEY else (" (with a free ollama.com API key in OLLAMA_API_KEY, searches use "
                                          "Ollama's web search instead)")
        raise ToolError(f"DuckDuckGo is temporarily blocking automated searches (bot check); search is unavailable{hint}")
    return results


@mcp.tool(structured_output=False, annotations=READS)
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web. Returns titles, URLs and snippets."""
    max_results = max_results or 5
    results = None
    if OLLAMA_API_KEY:
        try:
            results = ollama_search(query, max_results)
        except (OSError, ValueError, KeyError, TypeError) as e:  # bad key, outage, ...: fall back
            print(f"Ollama web search failed, using DuckDuckGo: {e}", file=sys.stderr)
    if results is None:
        results = duckduckgo_search(query, max_results)
    if not results:
        return "No results."
    return "\n\n".join(
        f"{i}. {one_line(r['title'], 200)}\n{r['url']}\n{one_line(r['snippet'], MAX_SNIPPET_CHARS)}"
        for i, r in enumerate(results, 1)
    )


def one_line(text, width):
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


class _TextExtractor(HTMLParser):
    """Collects visible text. A real parser, because attribute values (e.g. Wikipedia's JSON) contain '>'.

    It tracks open elements roughly as a browser does: an end tag also closes whatever was left open inside it.
    Otherwise one broken skipped element hides the rest of the page, e.g. an icon's <svg> "closed" with another
    <svg> (seen on thenewstack.io).
    """

    # Not "form": some sites (ASP.NET WebForms) wrap the whole page in one.
    SKIP = {"script", "style", "noscript", "svg", "template", "head", "nav", "header", "footer", "aside"}
    BLOCK = {
        "p", "div", "br", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6", "section",
        "article", "table", "ul", "ol", "dl", "dt", "dd", "pre", "blockquote", "figcaption",
    }
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self._open, self._skip = [], [], 0  # open elements; how many of them are SKIP ones

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK:
            self.parts.append("\n")
        if tag == "body":
            self._close("head")  # recover from an unclosed <head>
        if tag not in self.VOID:
            self._open.append(tag)
            self._skip += tag in self.SKIP

    def handle_startendtag(self, tag, attrs):  # <br/>, <path .../>: nothing stays open
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.BLOCK:
            self.parts.append("\n")
        self._close(tag)

    def _close(self, tag):
        """Close the innermost open tag, and everything left open inside it; an end tag never opened is ignored."""
        for i in range(len(self._open) - 1, -1, -1):
            if self._open[i] == tag:
                self._skip -= sum(t in self.SKIP for t in self._open[i:])
                del self._open[i:]
                return

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def page_text(url):
    body, kind, charset = http_fetch(url)
    if kind == "application/pdf" or body.startswith(b"%PDF-"):
        if len(body) > MAX_DOWNLOAD_BYTES:
            raise ToolError(f"{url}: the PDF is over {MAX_DOWNLOAD_BYTES // 1_000_000} MB")
        try:
            return pdf_text(body)[0]
        except ValueError as e:
            raise ToolError(f"{url}: {e}") from e
    return html_text(decode(body, charset))


def html_text(page):
    """The readable text of an HTML page."""
    # Keep only the main content when the page marks it; site menus cost the model prompt time.
    main = re.search(r"(?is)<main\b.*?</main>", page) or re.search(r"(?is)<article\b.*?</article>", page)
    if main:
        page = main.group(0)
    parser = _TextExtractor()
    parser.feed(page)
    text = re.sub(r"[ \t\r\f\v]+", " ", "".join(parser.parts))
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _terms(text):
    words = re.findall(r"[a-z0-9]+(?:[.'][a-z0-9]+)*", text.lower())
    # Fold plurals so "races" matches "race"; real stemming isn't worth a dependency here.
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words if w not in STOPWORDS]


def _chunks(text):
    """Split page text into ~CHUNK_CHARS passages along paragraph, line, then sentence boundaries."""
    units = []
    for para in text.split("\n\n"):
        pieces = [para] if len(para) <= CHUNK_CHARS else re.split(r"\n|(?<=[.!?])\s+", para)
        for piece in pieces:
            piece = piece.strip()
            while len(piece) > 2 * CHUNK_CHARS:  # long runs without breaks, e.g. flattened tables
                cut = piece.rfind(" ", 0, CHUNK_CHARS)
                cut = cut if cut > 0 else CHUNK_CHARS
                units.append(piece[:cut])
                piece = piece[cut:].strip()
            if piece:
                units.append(piece)
    chunks = []
    for unit in units:
        if chunks and len(chunks[-1]) + len(unit) < CHUNK_CHARS:
            chunks[-1] += "\n" + unit
        else:
            chunks.append(unit)
    return chunks


def _excerpts(text, query):
    """The passages most relevant to query (BM25), in page order, or None if nothing matches."""
    chunks = _chunks(text)
    wanted = set(_terms(query))
    docs = [_terms(c) for c in chunks]
    avg_len = sum(map(len, docs)) / len(docs) or 1
    df = Counter(t for d in docs for t in set(d) & wanted)
    n = len(docs)
    raw = []
    for d in docs:
        tf = Counter(t for t in d if t in wanted)
        raw.append(sum(
            math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(d) / avg_len))
            for t, f in tf.items()
        ))
    if not any(raw):
        return None
    # The passage after a match often holds the content under a matching heading.
    score = [s + 0.5 * (raw[i - 1] if i else 0) for i, s in enumerate(raw)]
    picked, used = [], 0
    for i in sorted(range(n), key=lambda i: -score[i]):
        if score[i] > 0 and used + len(chunks[i]) <= EXCERPT_CHARS:
            picked.append(i)
            used += len(chunks[i])
    picked.sort()
    out = chunks[picked[0]]
    for prev, i in zip(picked, picked[1:]):
        out += ("\n" if i == prev + 1 else "\n...\n") + chunks[i]
    return (
        f"[Passages matching {query!r} from a {len(text):,}-char page. "
        f"Call again with a different query, or without one for the page start.]\n{out}"
    )


@mcp.tool(structured_output=False, annotations=READS)
def web_fetch(
    url: str,
    query: Annotated[
        str, Field(description="What you need from the page, e.g. '2021 census population'. Recommended.")
    ] = "",
) -> str:
    """Fetch a web page and return its readable text.

    Short pages come back whole. For long pages, pass query to get the passages most
    relevant to it from anywhere on the page; without one you only get the page start.
    """
    if not url.startswith(("http://", "https://")):
        if not re.match(r"[\w-]+(\.[\w-]+)+(/|$)", url):  # e.g. python.org/downloads gets https://
            raise ToolError("web_fetch takes a web address (http:// or https://)")
        url = "https://" + url
    try:
        text = page_text(url)
        blocked = None
    except BotCheck as e:
        text, blocked = "", e
    if blocked or not text or (len(text) < 500 and NEEDS_JAVASCRIPT.search(text)):
        # Blocked, or a page that only shows up with JavaScript: open it in a real browser.
        try:
            text = html_text(browser_html(url))
        except ToolError as e:
            if blocked:
                raise ToolError(f"{blocked}, and opening it in a browser didn't work either: {e}") from e
            return f"[The page has no readable text without JavaScript, and a browser couldn't open it: {e}]"
        if not text:
            return "[The page has no readable text, even in a browser. Try another source.]"
    if len(text) <= MAX_FETCH_CHARS:
        return text
    note = ""
    if query:
        excerpts = _excerpts(text, query)
        if excerpts:
            return excerpts
        note = f"[No passages matched {query!r}; showing the page start.]\n"
    return (
        f"{note}{text[:MAX_FETCH_CHARS]}\n...[truncated: first {MAX_FETCH_CHARS:,} of {len(text):,} chars; "
        "pass query to search the whole page]"
    )


def browser_html(url):
    """The page's HTML after a real browser has run it, for pages that need JavaScript or block simple readers.

    Uses Google Chrome if it's installed, else Playwright's own Chromium (.venv/bin/playwright install chromium),
    with a fresh profile each time: none of your logins or cookies.
    """
    try:
        from playwright.sync_api import Error as PlaywrightError, sync_playwright
    except ImportError as e:
        raise ToolError("browser support isn't installed (.venv/bin/pip install playwright)") from e
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    with sync_playwright() as p:
        browser, problems = None, []
        for channel, name in (("chrome", "Google Chrome"), (None, "Playwright's Chromium")):
            try:
                browser = p.chromium.launch(channel=channel, headless=True, timeout=30_000,
                                            args=["--disable-blink-features=AutomationControlled"],
                                            proxy={"server": proxy} if proxy else None)
                break
            except PlaywrightError as e:
                first = str(e).splitlines()[0].removeprefix("BrowserType.launch: ").rstrip(".")
                problems.append(f"{name}: {'not installed' if 'xecutable doesn' in first else first}")
        if not browser:
            raise ToolError(f"no browser could start ({'; '.join(problems)}). Install Google Chrome, or run "
                            ".venv/bin/playwright install chromium")
        try:
            # Headless Chrome names itself "HeadlessChrome", which bot checks refuse; say what it is instead.
            ua = UA.replace("Chrome/130", f"Chrome/{browser.version.split('.')[0]}")
            page = browser.new_context(user_agent=ua, locale="en-US").new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            deadline = time.monotonic() + BROWSER_WAIT
            while is_bot_check(page.content()) and time.monotonic() < deadline:
                page.wait_for_timeout(1000)  # a bot check usually lets a browser through within seconds
            with contextlib.suppress(PlaywrightError):
                page.wait_for_load_state("networkidle", timeout=5_000)
            html = page.content()
        except PlaywrightError as e:
            raise ToolError(f"the browser couldn't load it ({str(e).splitlines()[0]})") from e
        finally:
            browser.close()
    if is_bot_check(html):
        raise ToolError("its bot check didn't let a browser through either")
    return html


if __name__ == "__main__":
    mcp.run()
