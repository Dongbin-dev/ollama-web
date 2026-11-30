"""Web requests' shared parts: the browser name they send, and addresses HTTP can carry."""

import re
import urllib.parse

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"
VISIBLE_ASCII = "".join(map(chr, range(0x21, 0x7F)))  # left as they are by ascii_url, "%" escapes included


def ascii_url(url):
    """url as HTTP can send it: spaces, control characters and other letters (e.g. Chinese) percent-encoded, and an
    international domain name in its ASCII form (IDNA). Python's HTTP client refuses them otherwise, and models
    copy addresses as browsers show them. Raises ValueError for a domain name with no ASCII form."""
    if url.isascii() and not re.search(r"[\x00-\x20\x7f]", url):
        return url
    parts = urllib.parse.urlsplit(url)
    userinfo, at, hostport = parts.netloc.rpartition("@")
    if not hostport.isascii():
        host, colon, port = hostport.partition(":")  # IPv6 addresses ([::1]) are ASCII, so never here
        try:
            hostport = host.encode("idna").decode("ascii") + colon + port
        except UnicodeError as e:
            raise ValueError(f"{host} isn't a domain name that can be looked up") from e
    quote = lambda text: urllib.parse.quote(text, safe=VISIBLE_ASCII)
    return urllib.parse.urlunsplit((parts.scheme, quote(userinfo) + at + hostport, quote(parts.path),
                                    quote(parts.query), quote(parts.fragment)))
