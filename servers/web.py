"""MCP server that gives a model web access: web_search and web_fetch (web pages and PDFs).

web_search uses Ollama's web search API when OLLAMA_API_KEY is set (a key from
https://ollama.com/settings/keys; the search itself needs usage credits or a paid plan there, seen 2026-12-10; queries
then go to ollama.com), and DuckDuckGo otherwise or if that fails. When
DuckDuckGo blocks automated searches (a bot check: often behind a company VPN, whose one address many people share),
finds nothing or answers with pages that don't mention the search's words, it tries DuckDuckGo Lite, then Brave
Search, then Bing, then Wikipedia's own search. If none has such results, the first ones found come with a note, so
the model doesn't take a failed search for "it doesn't exist".
web_fetch reads pages directly, and opens them in a real browser (Playwright's Chromium, or Google Chrome) when
a site blocks simple readers with a bot check or the page needs JavaScript.
"""

import base64
import contextlib
import getpass
import html
import http.client
import json
import math
import os
import plistlib
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Annotated

from documents import MAX_ZIP_UNCOMPRESSED, check_zip_safety, doc_text, pdf_text
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from net import UA, ascii_url
from pydantic import Field

OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "").strip()
MAX_DOWNLOAD_BYTES = 30_000_000  # PDFs larger than this aren't fetched; HTML is cut here
MAX_SNIPPET_CHARS = 500  # per search result; Ollama's results can carry long page extracts
MAX_FETCH_CHARS = 5000  # pages up to this size come back whole; longer ones are cut here without a query
BROWSER_WAIT = 15  # seconds a bot check may take to let the browser through
# A company can turn off programs' control of Google Chrome (policy RemoteDebuggingAllowed: false, as on the
# Pinterest laptops, 2026-12-09), which is how Playwright drives it: Chrome then never answers and the launch times out
# after 30 s. Playwright's own Chromium (Chrome for Testing) isn't under that policy.
CHROME_POLICIES = (Path("/Library/Managed Preferences/com.google.Chrome.plist"),
                   Path("/Library/Managed Preferences") / getpass.getuser() / "com.google.Chrome.plist")
# Wikipedia refuses a browser's name from an address that sends it many requests (HTTP 429, "please respect our
# robot policy", seen behind the company VPN); its policy asks programs to name themselves, which it lets through.
CLIENT_UA = "ollama-web/1.0 (a local chat client) Python-urllib"
WIKI_RETRY_SECONDS = 2  # after Wikipedia's "too many requests", once
# A bot check's page (e.g. Cloudflare's "Just a moment..."), told apart from a real page by its title.
BOT_CHECK = re.compile(r"<title>[^<]*(just a moment|attention required|are you a robot|verify you are human|"
                       r"access denied|pardon our interruption)[^<]*</title>", re.IGNORECASE)
NEEDS_JAVASCRIPT = re.compile(r"enable javascript|javascript (is )?(required|disabled)|requires javascript",
                              re.IGNORECASE)
EXCERPT_CHARS = 3000  # budget for query-matched passages from long pages
CHUNK_CHARS = 400  # target passage size for matching
CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]+")  # Japanese kana and Chinese characters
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


class RateLimited(ToolError):
    """The site refused for now: too many requests (HTTP 429), e.g. from a company VPN's shared address."""


def is_bot_check(html):
    return len(html) < 200_000 and bool(BOT_CHECK.search(html[:20_000]))


def http_fetch(url, data=None, timeout=20):
    """(body bytes, content type, charset or None) of url; bodies over MAX_DOWNLOAD_BYTES are cut there."""
    try:
        host = urllib.parse.urlsplit(url).hostname or ""
        ua = CLIENT_UA if host.endswith((".wikipedia.org", ".wikimedia.org")) else UA
        req = urllib.request.Request(ascii_url(url), data=data, headers={"User-Agent": ua})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(MAX_DOWNLOAD_BYTES + 1)
            return body, resp.headers.get_content_type(), resp.headers.get_content_charset()
    except urllib.error.HTTPError as e:
        with e:
            try:
                body = e.read(200_000).decode("utf-8", errors="replace")
            except (OSError, http.client.HTTPException):
                body = ""
        if e.code in (403, 429, 503) and is_bot_check(body):
            raise BotCheck(f"{url}: the site blocks simple readers with a bot check (HTTP {e.code})") from e
        if e.code == 429:
            raise RateLimited(f"{url}: {e}") from e
        raise ToolError(f"{url}: {e}") from e
    # URLError, timeouts, an address it can't send (ValueError), a reply cut off (HTTPException). ToolError passes
    # the message to the model; anything else reaches it only as "Error executing tool".
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise ToolError(f"{url}: {type(e).__name__}: {e}" if isinstance(e, http.client.HTTPException)
                        else f"{url}: {e}") from e


# A page's own <meta charset="..."> or <meta http-equiv="Content-Type" content="...; charset=...">.
META_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?([\w.:-]+)""", re.I)
# What browsers read these labels as: supersets, so a page labeled with the old name still decodes.
CHARSET_ALIASES = {"gb2312": "gb18030", "gbk": "gb18030", "shift_jis": "cp932", "x-sjis": "cp932",
                   "euc-kr": "cp949", "iso-8859-1": "cp1252", "latin1": "cp1252", "us-ascii": "cp1252"}


def decode(body, charset):
    """body as text. charset: the HTTP header's; without one, the page's own <meta charset> (older Chinese and
    Japanese sites declare GBK or Shift_JIS only there), else UTF-8."""
    if not charset:
        found = META_CHARSET.search(body[:4096])
        charset = found[1].decode("ascii") if found else "utf-8"
    charset = CHARSET_ALIASES.get(charset.lower(), charset)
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
        if tag == "a" and ("result__a" in cls or "result-link" in cls):  # DuckDuckGo's page, or its Lite one
            href = attrs.get("href", "")
            # DDG sometimes wraps links: //duckduckgo.com/l/?uddg=<real url>
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            self.results.append({"title": "", "url": qs.get("uddg", [href])[0], "snippet": ""})
            self._field = "title"
        elif ("result__snippet" in cls or "result-snippet" in cls) and self.results:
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


def duckduckgo_search(query, max_results, lite=False):
    """lite: DuckDuckGo Lite, which answered in real chats while the other page was blocking (2026-12-01)."""
    if lite:
        page = http_get("https://lite.duckduckgo.com/lite/?" + urllib.parse.urlencode({"q": query}))
    else:
        page = http_get("https://html.duckduckgo.com/html/", data=urllib.parse.urlencode({"q": query}).encode())
    parser = _DDGParser()
    parser.feed(page)
    results = [r for r in parser.results if "duckduckgo.com/y.js" not in r["url"]][:max_results]  # skip ads
    if not results and "anomaly-modal" in page:
        # Bot check after too many searches; saying "No results." would mislead the model.
        raise ToolError("DuckDuckGo is blocking automated searches for now (a bot check)")
    return results


class _BingParser(HTMLParser):
    """Results on Bing's page: in each <li class="b_algo">, the link in its first <h2>, and the first <p> after it."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results, self._field, self._h2 = [], None, False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "li" and "b_algo" in (attrs.get("class") or "").split():
            self.results.append({"title": "", "url": "", "snippet": ""})
            self._h2 = False
        elif not self.results:
            return
        elif tag == "h2":
            self._h2 = True
        elif tag == "a" and self._h2 and not self.results[-1]["url"]:
            self.results[-1]["url"] = bing_target(attrs.get("href") or "")
            self._field = "title"
        elif tag == "p" and self.results[-1]["url"] and not self.results[-1]["snippet"]:
            self._field = "snippet"

    def handle_endtag(self, tag):
        if (tag, self._field) in (("a", "title"), ("p", "snippet")):
            self._field = None

    def handle_data(self, data):
        if self._field:
            self.results[-1][self._field] += data


def bing_target(href):
    """Where a Bing result's link goes: Bing links to bing.com/ck/a?...&u=a1<the address, in base64>."""
    u = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("u", [""])[0]
    if u.startswith("a1"):
        try:
            return base64.urlsafe_b64decode(u[2:] + "=" * (-len(u[2:]) % 4)).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            pass
    return href


def bing_search(query, max_results):
    parser = _BingParser()
    parser.feed(http_get("https://www.bing.com/search?" + urllib.parse.urlencode({"q": query})))
    found = [r for r in parser.results if r["url"].startswith(("http://", "https://")) and r["title"].strip()]
    for r in found:
        r["snippet"] = re.sub(r"\s*Read more$", "", r["snippet"].strip())  # the link at the end of a cut snippet
    return found[:max_results]


def brave_search(query, max_results):
    """Brave Search's results. Its links go through search.brave.com/go/...; web_fetch follows them (brave_target)."""
    page = http_get("https://search.brave.com/search?" + urllib.parse.urlencode({"q": query}))
    results = []
    for block in page.split('data-type="web"')[1:]:
        link = re.search(r'<a href="([^"]+)"', block)
        title = re.search(r'class="title[^"]*"[^>]*title="([^"]*)"', block)
        snippet = re.search(r'class="content[^"]*"[^>]*>(.*?)</div>', block, re.DOTALL)
        if not (link and title):
            continue
        url = html.unescape(link.group(1))
        results.append({"title": html.unescape(title.group(1)),
                        "url": "https://search.brave.com" + url if url.startswith("/go/") else url,
                        "snippet": html.unescape(re.sub(r"<[^>]*>", "", snippet.group(1))) if snippet else ""})
    return [r for r in results if r["url"].startswith(("http://", "https://"))][:max_results]


def brave_target(url):
    """Where a Brave Search result link (search.brave.com/go/...) leads: its page names the address."""
    found = re.search(r'class="destination[^"]*" href="(https?://[^"]+)"', http_get(url))
    if not found:
        raise ToolError(f"{url}: Brave didn't say where this link leads; fetch the site's own address instead")
    return html.unescape(found.group(1))


def wikipedia_search(query, max_results):
    """Wikipedia's own search, which answered behind the company VPN when the search engines didn't (2026-12-09):
    only encyclopedia articles, so it comes last. A query in Chinese or Japanese searches that language's Wikipedia.
    It wants every word in an article, so a long query that finds nothing is tried again with any of its words."""
    lang = "ja" if re.search(r"[\u3040-\u30ff]", query) else "zh" if re.search(r"[\u4e00-\u9fff]", query) else "en"
    words = [w for w in re.findall(r"\w+", query) if w.lower() not in STOPWORDS]
    hits = []
    for text in dict.fromkeys([query, " OR ".join(words)]) if len(words) > 1 else [query]:
        url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "search", "format": "json", "srlimit": max(1, min(max_results, 10)),
             "srsearch": text})
        try:
            page = http_get(url)
        except RateLimited:
            time.sleep(WIKI_RETRY_SECONDS)
            page = http_get(url)
        try:
            hits = json.loads(page)["query"]["search"]
        except (ValueError, KeyError, TypeError) as e:
            raise ToolError(f"Wikipedia's search answered with something else ({type(e).__name__})") from e
        if hits:
            break
    article = f"https://{lang}.wikipedia.org/wiki/"
    return [{"title": h["title"], "url": article + urllib.parse.quote(h["title"].replace(" ", "_")),
             "snippet": html.unescape(re.sub(r"<[^>]*>", "", h.get("snippet", "")))} for h in hits[:max_results]]


SEARCHES = (("DuckDuckGo Lite", lambda q, n: duckduckgo_search(q, n, lite=True)), ("Brave", brave_search),
            ("Bing", bing_search), ("Wikipedia", wikipedia_search))  # in this order when DuckDuckGo's won't do


def free_search(query, max_results):
    """DuckDuckGo's results, or else the first of SEARCHES' that mention the search's words: the next one is tried
    when one blocks the search, finds nothing or answers with unrelated pages (as Bing does behind the company
    VPN). If none mention them, the first results found; web_search marks them as unrelated."""
    try:
        results, blocked = duckduckgo_search(query, max_results), None
    except ToolError as e:  # its bot check, or it can't be reached
        results, blocked = [], e
    if results and not off_topic(query, results):
        return results
    unrelated, problems = results, ["DuckDuckGo's results were unrelated"] if results else []
    for name, search in SEARCHES:
        try:
            results = search(query, max_results)
        except ToolError as e:
            problems.append(f"{name} failed ({e})")
            continue
        if results and not off_topic(query, results):
            if blocked or problems:  # in ollama-web's logs/web.log
                print(f"{blocked or problems[0]}; searched with {name}", file=sys.stderr)
            return results
        problems.append(f"{name}'s results were unrelated" if results else f"{name} found nothing")
        unrelated = unrelated or results
    failed = [p for p in problems if " failed (" in p]
    if unrelated or not (blocked or failed):  # every search answered; none found anything
        return unrelated
    hint = "" if OLLAMA_API_KEY else (" (with an ollama.com API key in OLLAMA_API_KEY, and usage credits or a "
                                      "paid plan there, searches use Ollama's web search instead)")
    if not blocked:  # "No results." would read as "it doesn't exist"
        raise ToolError(f"Nothing found, but not every search worked: DuckDuckGo found nothing; {', '.join(problems)}")
    raise ToolError(f"Search is unavailable for now: {blocked}; {', '.join(problems)}{hint}")


def off_topic(query, results):
    """No result mentions two of the query's words (or half, for a short query): e.g. Bing answering a search it
    takes for a bot's with unrelated pages (seen: "Lyons Gulch Recreation Site" gave genealogy pages of people named
    Lyons, "Lions Galach Recreation Site" the Detroit Lions). Chinese and Japanese have no spaces between words, so
    their two-character pieces count."""
    words = set()
    for word in re.findall(r"\w+", query.lower()):
        if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", word):
            words.update(word[i:i + 2] for i in range(len(word) - 1))
        elif len(word) >= 3 and word not in STOPWORDS:
            words.add(word)
    texts = [f"{r['title']} {r['snippet']} {r['url']}".lower() for r in results]
    best = max((sum(w in text for w in words) for text in texts), default=0)
    return bool(words) and best < min(2, math.ceil(len(words) / 2))


@mcp.tool(structured_output=False, annotations=READS)
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web. Returns titles, URLs and snippets."""
    max_results = max_results or 5
    results = None
    if OLLAMA_API_KEY:
        try:
            results = ollama_search(query, max_results)
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:  # bad key, outage, ...: fall back
            print(f"Ollama web search failed, using DuckDuckGo: {e}", file=sys.stderr)
    if not results:  # also when Ollama's search found nothing
        results = free_search(query, max_results)
    if not results:
        return "No results."
    note = ("[None of these results mention the search's words: the search engine may be answering automated "
            "searches with unrelated pages. Don't take this to mean it doesn't exist: try other words, or tell the "
            "user the search isn't working.]\n\n") if off_topic(query, results) else ""
    return note + "\n\n".join(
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
        self._pre, self.pre_texts = 0, []  # open <pre>s; their text, kept as written (see html_text)

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK:
            self.parts.append("\n")
        if tag == "body":
            self._close("head")  # recover from an unclosed <head>
        if tag not in self.VOID:
            self._open.append(tag)
            self._skip += tag in self.SKIP
            self._pre += tag == "pre"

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
                self._pre -= self._open[i:].count("pre")
                del self._open[i:]
                return

    def handle_data(self, data):
        if self._skip:
            return
        if self._pre:  # code: its indentation is its structure (YAML, Python)
            self.pre_texts.append(data)
            data = f"\0{len(self.pre_texts) - 1}\0"
        self.parts.append(data)


_WEB_DOC_MIMES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.oasis.opendocument.text": ".odt",
    "application/vnd.oasis.opendocument.spreadsheet": ".ods",
    "application/vnd.oasis.opendocument.presentation": ".odp",
    "application/epub+zip": ".epub",
    "application/rtf": ".rtf",
    "text/rtf": ".rtf",
    "application/msword": ".doc",
    "application/vnd.ms-excel": ".xls",
    "application/vnd.ms-powerpoint": ".ppt",
}
_WEB_DOC_EXTS = frozenset(_WEB_DOC_MIMES.values())
_WEB_ZIP_DOC_EXTS = frozenset({".docx", ".xlsx", ".pptx", ".odt", ".ods", ".odp", ".epub"})


def page_text(url):
    body, kind, charset = http_fetch(url)
    url_ext = Path(urllib.parse.urlsplit(url).path).suffix.lower()
    doc_ext = ".pdf" if body.startswith(b"%PDF-") else _WEB_DOC_MIMES.get(kind) or (
        url_ext if url_ext in _WEB_DOC_EXTS else ""
    )
    if doc_ext:
        if len(body) > MAX_DOWNLOAD_BYTES:
            raise ToolError(f"{url}: the document is over {MAX_DOWNLOAD_BYTES // 1_000_000} MB")
        try:
            if doc_ext in _WEB_ZIP_DOC_EXTS:
                check_zip_safety(body, limit=min(MAX_DOWNLOAD_BYTES, MAX_ZIP_UNCOMPRESSED))
            return doc_text(body, ext=doc_ext)[0]
        except ValueError as e:
            raise ToolError(f"{url}: {e}") from e
    if kind in ("text/html", "application/xhtml+xml") or looks_like_html(body):
        return html_text(decode(body, charset))
    if kind.startswith(("image/", "audio/", "video/", "font/")) or b"\0" in body[:8192]:
        raise ToolError(f"{url} is {kind}, not a page with text (show_web_picture shows a picture)")
    # Plain text, JSON, a raw source file: as it is (an HTML parser drops "<stdio.h>" and the indentation).
    return decode(body, charset).strip()


def looks_like_html(body):
    """For a page sent without its type (Python then says text/plain) or as a download."""
    start = body[:1024].lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    return start.startswith((b"<!doctype html", b"<html", b"<head", b"<!--")) or b"<body" in body[:8192].lower()


def html_text(page):
    """The readable text of an HTML page."""
    # Keep only the main content when the page marks it; site menus cost the model prompt time. One <article> is
    # the content; with several (a forum thread, a blog's list, a "Related" teaser first) they all are.
    main = re.search(r"(?is)<main\b.*?</main>", page)
    if not main and len(re.findall(r"(?i)<article\b", page)) == 1:
        main = re.search(r"(?is)<article\b.*?</article>", page)
    if main:
        page = main.group(0)
    parser = _TextExtractor()
    parser.feed(page.replace("\0", ""))  # \0 marks the text of <pre>s
    parser.close()
    text = re.sub(r"[ \t\r\f\v]+", " ", "".join(parser.parts))
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return re.sub(r"\0(\d+)\0", lambda m: parser.pre_texts[int(m[1])], text)


def _terms(text):
    text = text.lower()
    words = re.findall(r"[a-z0-9]+(?:[.'][a-z0-9]+)*", text)
    # Fold plurals so "races" matches "race"; real stemming isn't worth a dependency here.
    terms = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words if w not in STOPWORDS]
    for word in re.findall(r"\w+", text):
        if CJK.search(word):  # no spaces between words: its two-character pieces, as off_topic counts them
            for run in CJK.findall(word):
                terms += [run[i:i + 2] for i in range(len(run) - 1)] or [run]
        elif not word.isascii():  # e.g. Russian, Korean, or "café"
            terms.append(word)
    return terms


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
    if urllib.parse.urlparse(url).hostname == "search.brave.com" and urllib.parse.urlparse(url).path.startswith("/go/"):
        url = brave_target(url)  # a Brave Search result's link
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


_no_browser = ""  # why no browser could start, once that happened


def chrome_blocked():
    """Whether the company's settings for Google Chrome stop programs from controlling it (see CHROME_POLICIES)."""
    for path in CHROME_POLICIES:
        try:
            with path.open("rb") as f:
                if plistlib.load(f).get("RemoteDebuggingAllowed") is False:
                    return True
        except (OSError, ValueError, AttributeError):  # no such policy file, or not a plist of settings
            pass
    return False


def browser_html(url):
    """The page's HTML after a real browser has run it, for pages that need JavaScript or block simple readers.

    Uses Playwright's own Chromium (made for this Playwright version: .venv/bin/playwright install --only-shell
    chromium), else Google Chrome if the company's settings let programs control it, with a fresh profile each
    time: none of your logins or cookies. If neither starts, later pages don't try again (a try can take 30 s) until
    ollama-web starts again.
    """
    global _no_browser
    if _no_browser:
        raise ToolError(_no_browser)
    try:
        from playwright.sync_api import Error as PlaywrightError, sync_playwright
    except ImportError as e:
        raise ToolError("browser support isn't installed (.venv/bin/pip install playwright)") from e
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    with sync_playwright() as p:
        browser, problems = None, []
        for channel, name in ((None, "Playwright's Chromium"), ("chrome", "Google Chrome")):
            if channel == "chrome" and chrome_blocked():
                problems.append("Google Chrome: the company's settings don't let programs control it")
                continue
            try:
                browser = p.chromium.launch(channel=channel, headless=True, timeout=30_000,
                                            args=["--disable-blink-features=AutomationControlled"],
                                            proxy={"server": proxy} if proxy else None)
                break
            except PlaywrightError as e:
                first = str(e).splitlines()[0].removeprefix("BrowserType.launch: ").rstrip(".")
                problems.append(f"{name}: {'not installed' if 'xecutable doesn' in first else first}")
        if not browser:
            _no_browser = (f"no browser could start ({'; '.join(problems)}). Run .venv/bin/playwright install "
                           "--only-shell chromium, then start ollama-web again")
            raise ToolError(_no_browser)
        try:
            # Headless Chrome names itself "HeadlessChrome", which bot checks refuse; say what it is instead.
            ua = UA.replace("Chrome/130", f"Chrome/{browser.version.split('.')[0]}")
            page = browser.new_context(user_agent=ua, locale="en-US").new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            deadline = time.monotonic() + BROWSER_WAIT
            while time.monotonic() < deadline:  # a bot check usually lets a browser through within seconds
                try:
                    if not is_bot_check(page.content()):
                        break
                except PlaywrightError:  # it is letting it through: the page is navigating
                    pass
                page.wait_for_timeout(1000)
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
