"""Read a web page as a document: fetch it and keep the text a person would read.

Only the standard library is used. Scripts, styles, navigation, headers, footers and forms are
dropped, and the ``<article>`` or ``<main>`` element is preferred when the page has one. Pages that
build their text with JavaScript come back nearly empty and are refused with a clear message.
"""
from __future__ import annotations

import ipaddress
import re
import socket
import urllib.error
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urlsplit

from knowledge_graph.main import InputError

MAX_PAGE_BYTES = 5_000_000
_SKIP = {"script", "style", "noscript", "template", "svg", "nav", "header", "footer", "aside", "form", "button",
         "select", "iframe", "figure", "menu", "dialog"}
_BLOCK = {"p", "div", "section", "article", "main", "br", "li", "ul", "ol", "tr", "table", "blockquote", "pre",
          "h1", "h2", "h3", "h4", "h5", "h6", "dd", "dt", "hr"}
# Class or id words that mark page furniture, not the text: menus, reference lists, infoboxes, banners.
_FURNITURE = re.compile(r"(?:^|[\s_-])(?:nav|navbox|navigation|menu|sidebar|infobox|toc|breadcrumbs?|reflist|references|"
                        r"footnotes|citations?|catlinks|printfooter|editsection|hatnote|metadata|noprint|cookies?|banner|advert\w*|ads?|"
                        r"promo|share|social|related|newsletter|subscribe|comments|footer|masthead|skip\w*)(?:$|[\s_-])", re.IGNORECASE)
# Headings that open the end matter of an article: lists of sources and links, not the text itself.
# Everything from such a heading to the next heading of the same or a higher level is left out.
_END_MATTER = {
    "references", "footnotes", "citations", "works cited", "bibliography", "further reading",
    "see also", "external links", "notes and references", "references and notes", "explanatory notes", "general and cited sources",
    "literatur", "weblinks", "einzelnachweise", "siehe auch",
    "références", "notes et références", "voir aussi", "liens externes", "bibliographie", "articles connexes",
    "referencias", "véase también", "enlaces externos", "bibliografía",
    "voci correlate", "collegamenti esterni", "bibliografia", "altri progetti",
    "referências", "ver também", "ligações externas",
}
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_FURNITURE_ROLES = {"navigation", "banner", "contentinfo", "complementary", "search", "note", "doc-endnotes"}
# Elements whose closing tag HTML lets an author leave out; the next one of the same kind closes them.
_CLOSED_BY_SIBLING = {"li": {"li"}, "dt": {"dt", "dd"}, "dd": {"dt", "dd"}, "tr": {"tr"}, "td": {"td", "th", "tr"},
                      "th": {"td", "th", "tr"}, "option": {"option"}, "p": _BLOCK - {"br"}}
_VOID = {"br", "hr", "img", "input", "meta", "link", "source", "wbr", "area", "base", "col", "embed", "track"}
_USER_AGENT = "ai-knowledge-graph (document reader)"


class _Reader(HTMLParser):
    """Collects the page title, all readable text, and the text inside <article> / <main>.

    Text is kept one block per line: line breaks inside a paragraph are only how the HTML was
    wrapped, so they become spaces (except in ``<pre>``).
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title, self.all, self.focus = [], [], []
        self._skip = []           # elements open inside the part being left out, outermost first
        self._focus = self._pre = 0
        self._in_title = False
        self._heading = None      # (level, text parts, where it starts in all / focus) while inside <h1>..<h6>
        self._end_matter = 0      # level of the end-matter heading whose section is being left out, or 0

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in _VOID:
            if tag in _BLOCK:
                self._emit("\n")
            return
        while self._skip and tag in _CLOSED_BY_SIBLING.get(self._skip[-1], ()):
            self._skip.pop()
        if self._skip or tag in _SKIP or tag == "sup" or (tag not in ("html", "body", "main", "article") and self._furniture(dict(attrs))):
            self._skip.append(tag)
            return
        if tag in ("article", "main"):
            self._focus += 1
        if tag == "pre":
            self._pre += 1
        if tag in _HEADINGS and self._heading is None:
            if self._end_matter and _HEADINGS[tag] <= self._end_matter:
                self._end_matter = 0  # a new section at this level: the article goes on
            self._heading = (_HEADINGS[tag], [], len(self.all), len(self.focus))
        if tag in _BLOCK:
            self._emit("\n")

    @staticmethod
    def _furniture(attrs):
        if "hidden" in attrs or attrs.get("aria-hidden") == "true" or (attrs.get("role") or "").lower() in _FURNITURE_ROLES:
            return True
        if re.search(r"display\s*:\s*none", attrs.get("style") or ""):
            return True
        return bool(_FURNITURE.search(f"{attrs.get('class') or ''} {attrs.get('id') or ''}"))

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in _VOID:
            return
        if self._skip:
            if tag in self._skip:  # also closes anything inside it that was never closed
                while self._skip.pop() != tag:
                    pass
                return
            if tag not in ("ul", "ol", "dl", "table", "div", "section", "nav", "aside", "header", "footer", "main", "article", "body"):
                return  # a stray closing tag
            self._skip.clear()  # it closes something around the part being left out
        if tag == "pre" and self._pre:
            self._pre -= 1
        if tag in _HEADINGS and self._heading is not None and _HEADINGS[tag] == self._heading[0]:
            level, parts, at_all, at_focus = self._heading
            self._heading = None
            name = re.sub(r"[\s:.\[\]]+", " ", "".join(parts)).strip().casefold()
            name = re.sub(r"^(?:\d+|[ivx]+) ", "", name)  # "7. References"
            if name in _END_MATTER and not self._end_matter:
                self._end_matter = level
                del self.all[at_all:], self.focus[at_focus:]  # the heading itself goes too
        if tag in _BLOCK:
            self._emit("\n")
        if tag in ("article", "main") and self._focus:
            self._focus -= 1

    def handle_data(self, data):
        if self._in_title:
            self.title.append(data)
        elif not self._skip:
            if self._heading is not None:
                self._heading[1].append(data)
            self._emit(data if self._pre else re.sub(r"\s+", " ", data))

    def _emit(self, text):
        if self._end_matter and self._heading is None:
            return
        self.all.append(text)
        if self._focus:
            self.focus.append(text)


def _tidy(parts):
    lines = [" ".join(line.split()) for line in "".join(parts).split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def page_text(html):
    """``(title, text)`` for an HTML document: the readable text, one block per line."""
    reader = _Reader()
    reader.feed(html)
    reader.close()
    focus, everything = _tidy(reader.focus), _tidy(reader.all)
    # An <article> that holds only a teaser is not the page; use it when it carries most of the text.
    text = focus if len(focus) >= 0.4 * len(everything) and len(focus) >= 200 else everything
    return " ".join("".join(reader.title).split()), text


def check_url(url, allow_private=False):
    """Refuse anything that is not a public http(s) address.

    A server that fetches addresses it is given can be pointed at the machine it runs on or at the
    network behind it, so loopback, private and link-local addresses are refused unless asked for.
    """
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise InputError("Give a full web address starting with http:// or https://")
    if allow_private:
        return url.strip()
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parts.hostname, parts.port or 443, proto=socket.IPPROTO_TCP)}
    except OSError:
        raise InputError(f"Could not find the site {parts.hostname}") from None
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        if not ip.is_global:
            raise InputError(f"{parts.hostname} is a local or private address; pages are only read from the public web")
    return url.strip()


class _CheckedRedirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_private):
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl, self.allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_page(url, timeout=20, allow_private=False, opener=None):
    """Fetch ``url`` and return ``(name, text)`` for use as a document.

    The name is the page title followed by the site, so two pages called "Introduction" stay apart
    and the collection shows where a document came from.
    """
    url = check_url(url, allow_private)
    opener = opener or urllib.request.build_opener(_CheckedRedirects(allow_private))
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "text/html, text/plain;q=0.9"})
    try:
        with opener.open(request, timeout=timeout) as response:
            kind = (response.headers.get_content_type() or "").lower()
            if kind not in ("text/html", "application/xhtml+xml", "text/plain", "text/markdown"):
                raise InputError(f"{url} is {kind or 'not a web page'}; download the file and add it as a document")
            raw = response.read(MAX_PAGE_BYTES + 1)
            charset = response.headers.get_content_charset() or "utf-8"
    except urllib.error.HTTPError as e:
        raise InputError(f"{url} answered with an error ({e.code} {e.reason})") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise InputError(f"Could not read {url}: {getattr(e, 'reason', e)}") from None
    if len(raw) > MAX_PAGE_BYTES:
        raise InputError(f"{url} is larger than {MAX_PAGE_BYTES // 1_000_000} MB")
    try:
        body = raw.decode(charset, errors="replace")
    except LookupError:
        body = raw.decode("utf-8", errors="replace")
    host = urlsplit(url).hostname or ""
    host = host[4:] if host.startswith("www.") else host
    if kind.startswith("text/") and kind != "text/html":
        title, text = "", body.strip()
    else:
        title, text = page_text(body)
    if len(text) < 200:
        raise InputError(f"{url} has almost no readable text (it may be drawn by JavaScript or need a sign-in)")
    title = re.sub(r"[\\/\x00-\x1f]+", " ", title).strip()[:80] or urlsplit(url).path.strip("/").replace("/", " ")[:80]
    return (f"{title} ({host})" if title else host), text
