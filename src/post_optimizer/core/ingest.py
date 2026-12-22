"""
Zero-Friction Content Ingest & Fact Extraction (Phase 3 / v11 — zero Streamlit dependency).
Supports:
- Public URLs with SSRF protection: Web articles, GitHub repositories, YouTube links (title + captions)
- Uploaded files: Markdown / Obsidian notes (YAML frontmatter, #tags, [[wikilinks]], callouts) & PDFs
  (uses pypdf/fitz when available + pure-Python FlateDecode/BT-ET fallback extractor)
- Deterministic + optional DSPy LLM automatic fact extraction mapped to Fact Vault categories
"""

import base64
import html
import io
import ipaddress
import json
import re
import socket
import xml.etree.ElementTree as ET
import zlib
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple
from urllib.parse import parse_qs, urljoin, urlparse

import dspy
import requests

from post_optimizer.constants import (
    FACT_VAULT_CATEGORIES,
    INGEST_MAX_BYTES,
    INGEST_MAX_CONTENT_CHARS,
    INGEST_TIMEOUT_SEC,
)
from post_optimizer.helpers import (
    collect_lm_history_usage,
    extract_prediction_usage,
    snapshot_lm_history,
)
from post_optimizer.models import (
    IngestedFactCandidate,
    IngestResult,
    ModelPricing,
    TokenUsage,
)

USER_AGENT = "ContentStudioBot/1.0"

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata",
}

_GITHUB_RESERVED_OWNERS = {
    "about",
    "collections",
    "contact",
    "customer-stories",
    "enterprise",
    "events",
    "explore",
    "features",
    "issues",
    "login",
    "marketplace",
    "new",
    "notifications",
    "orgs",
    "pricing",
    "pulls",
    "search",
    "security",
    "settings",
    "signup",
    "sponsors",
    "topics",
    "trending",
}

_PRICING_RE = re.compile(
    r"(?:\$\s*\d|\d+\s*(?:usd|egp|sar|aed|eur|gbp|جنيه|ج\.م|ريال|درهم|دولار)"
    r"|\b\d+%\s*(?:off|discount)\b|خصم\s*\d+%|free\s+trial|pricing|per\s+month|/mo\b|السعر|باقة|اشتراك)",
    re.IGNORECASE,
)
_CONTACT_LINK_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.-]+|\b(?:dm|whatsapp|telegram|calendly|book\s+a\s+demo|link\s+in\s+bio)\b"
    r"|واتساب|الرسائل\s+الخاصة|راسلنا|ابعت\s+رسالة|تواصل\s+معنا)",
    re.IGNORECASE,
)
_AUDIENCE_RE = re.compile(
    r"(?:\b(?:built\s+for|designed\s+for|ideal\s+for|target\s+audience|for\s+(?:founders|developers|engineers|teams|creators|marketers|businesses|freelancers))\b"
    r"|مناسب\s+ل|مصمم\s+ل|الجمهور\s+المستهدف|لأصحاب\s+المشاريع|للمبرمجين|للمؤسسين)",
    re.IGNORECASE,
)
_METRIC_OR_FEATURE_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?(?:%|x|ms|s|kb|mb|gb|k|m)\b|\b(?:supports?|includes?|features?|built\s+with|zero|fast|automatic|offline|local)\b"
    r"|يدعم|مميزات|تلقائي|بدون|أسرع|يوفر)",
    re.IGNORECASE,
)
_TAG_RE = re.compile(r"(?<![\w#/])#([A-Za-z\u0600-\u06FF][\w\u0600-\u06FF/-]{1,39})")


class IngestError(RuntimeError):
    """Structured error raised when URL/file ingestion or SSRF validation fails."""


# =============================================================================
# 1. SSRF Protection & Safe HTTP Fetch
# =============================================================================


def _is_disallowed_ip(ip_obj: ipaddress._BaseAddress) -> bool:
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def validate_public_url(
    url: str,
    resolver: Optional[Callable[..., Any]] = None,
) -> str:
    """Validate scheme, hostname, and resolved IP addresses to prevent SSRF attacks."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise IngestError("URL is empty.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise IngestError(
            f"Unsupported URL scheme '{parsed.scheme or 'none'}'. Only http and https are allowed."
        )
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise IngestError("URL must include a valid public hostname.")

    if (
        host in _BLOCKED_HOSTNAMES
        or host.endswith(".local")
        or host.endswith(".internal")
        or host.endswith(".localhost")
    ):
        raise IngestError(f"Blocked internal/local hostname: {host}")

    # Direct IP literal check
    try:
        ip_literal = ipaddress.ip_address(host)
        if _is_disallowed_ip(ip_literal):
            raise IngestError(f"Blocked non-public IP address: {host}")
        return cleaned
    except ValueError:
        pass

    # DNS resolution check (guards against DNS rebinding to private/metadata IPs)
    resolve_fn = resolver or socket.getaddrinfo
    try:
        infos = resolve_fn(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError as exc:
        raise IngestError(f"Could not resolve hostname '{host}': {exc}") from exc

    resolved_ips: List[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            resolved_ips.append(str(sockaddr[0]))

    if not resolved_ips:
        raise IngestError(f"Hostname '{host}' resolved to no IP addresses.")

    for ip_str in resolved_ips:
        clean_ip = ip_str.split("%", 1)[0].strip()
        try:
            ip_obj = ipaddress.ip_address(clean_ip)
        except ValueError as exc:
            raise IngestError(
                f"Blocked hostname '{host}' resolving to unparseable IP ({ip_str})."
            ) from exc
        if _is_disallowed_ip(ip_obj):
            raise IngestError(
                f"Blocked hostname '{host}' resolving to non-public IP ({ip_str})."
            )

    return cleaned


def _read_bounded_response_text(resp: Any, max_bytes: int) -> str:
    """Read HTTP response text safely without buffering unbounded payloads into RAM."""
    iter_content = getattr(resp, "iter_content", None)
    if callable(iter_content):
        buf = bytearray()
        try:
            for chunk in iter_content(chunk_size=65536):
                if not chunk:
                    continue
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8", errors="replace")
                remaining = max_bytes - len(buf)
                if remaining <= 0:
                    break
                buf.extend(chunk[:remaining])
                if len(buf) >= max_bytes:
                    break
        finally:
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                close_fn()
        return bytes(buf).decode("utf-8", errors="replace")

    raw_content = getattr(resp, "content", None)
    if isinstance(raw_content, (bytes, bytearray)):
        if len(raw_content) > max_bytes:
            raw_content = raw_content[:max_bytes]
        return bytes(raw_content).decode("utf-8", errors="replace")
    return str(getattr(resp, "text", "") or "")[:max_bytes]


def _safe_http_get(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = INGEST_TIMEOUT_SEC,
    max_bytes: int = INGEST_MAX_BYTES,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
) -> Tuple[int, str, Dict[str, str]]:
    """Fetch a public URL safely with SSRF checks on initial URL & redirects, plus bounded streaming."""
    safe_url = validate_public_url(url, resolver=resolver)
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)

    getter = http_get or requests.get
    current_url = safe_url
    resp = None
    max_redirects = 3

    for hop in range(max_redirects + 1):
        try:
            resp = getter(
                current_url,
                headers=req_headers,
                timeout=timeout,
                allow_redirects=False,
                stream=True,
            )
        except requests.RequestException as exc:
            raise IngestError(f"HTTP request failed for '{current_url}': {exc}") from exc
        except OSError as exc:
            raise IngestError(f"Network error while fetching '{current_url}': {exc}") from exc

        status = int(getattr(resp, "status_code", 200))
        resp_headers = dict(getattr(resp, "headers", {}) or {})
        if status in (301, 302, 303, 307, 308):
            location = (resp_headers.get("Location") or resp_headers.get("location") or "").strip()
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                close_fn()
            if not location:
                break
            if hop >= max_redirects:
                raise IngestError(
                    f"Too many HTTP redirects (>{max_redirects}) while fetching '{url}'."
                )
            resolved_next = urljoin(current_url, location)
            current_url = validate_public_url(resolved_next, resolver=resolver)
            continue
        break

    assert resp is not None
    status = int(getattr(resp, "status_code", 200))
    resp_headers = dict(getattr(resp, "headers", {}) or {})
    text = _read_bounded_response_text(resp, max_bytes=max_bytes)
    return status, text, resp_headers


# =============================================================================
# 2. Source Detection & Specialized Extractors (HTML, GitHub, YouTube, Obsidian, PDF)
# =============================================================================


def detect_url_source_type(url: str) -> Literal["github", "youtube", "article"]:
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    if host in ("youtube.com", "m.youtube.com", "youtu.be"):
        if extract_youtube_video_id(url):
            return "youtube"

    if host == "github.com":
        if extract_github_owner_repo(url):
            return "github"

    return "article"


def extract_github_owner_repo(url: str) -> Optional[Tuple[str, str]]:
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    if host not in ("github.com", "www.github.com"):
        return None
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        return None
    owner, repo = parts[0], parts[1]
    if owner.lower() in _GITHUB_RESERVED_OWNERS:
        return None
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo:
        return None
    return owner, repo


def extract_youtube_video_id(url: str) -> Optional[str]:
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        return vid if re.match(r"^[A-Za-z0-9_-]{11}$", vid) else None
    if host in ("youtube.com", "m.youtube.com"):
        if parsed.path == "/watch":
            vid = (parse_qs(parsed.query).get("v") or [""])[0]
            return vid if re.match(r"^[A-Za-z0-9_-]{11}$", vid) else None
        for prefix in ("/shorts/", "/embed/", "/live/"):
            if parsed.path.startswith(prefix):
                vid = parsed.path[len(prefix) :].split("/")[0]
                return vid if re.match(r"^[A-Za-z0-9_-]{11}$", vid) else None
    return None


class _HTMLArticleParser(HTMLParser):
    """Lightweight stdlib HTML-to-text article extractor skipping scripts, styles, and nav chrome."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "aside", "iframe"}
    _BLOCK_TAGS = {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "li", "blockquote", "br", "tr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: str = ""
        self.meta_description: str = ""
        self._in_title = False
        self._skip_depth = 0
        self._chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if t == "title":
            self._in_title = True
        elif t == "meta":
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            name = attr_map.get("name", "").lower() or attr_map.get("property", "").lower()
            if name in ("description", "og:description") and not self.meta_description:
                self.meta_description = attr_map.get("content", "").strip()
        elif self._skip_depth == 0:
            if t == "li":
                self._chunks.append("\n- ")
            elif t in self._BLOCK_TAGS:
                self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t == "title":
            self._in_title = False
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title += data
            return
        cleaned = re.sub(r"[ \t\r]+", " ", data)
        if cleaned.strip():
            self._chunks.append(cleaned)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw.splitlines()]
        non_empty = [ln for ln in lines if ln]
        return "\n".join(non_empty)


def extract_html_article(raw_html: str) -> Tuple[str, str, str]:
    """Return (title, meta_description, clean_body_text) from raw HTML."""
    parser = _HTMLArticleParser()
    parser.feed(raw_html or "")
    parser.close()
    title = re.sub(r"\s+", " ", parser.title).strip()
    desc = re.sub(r"\s+", " ", parser.meta_description).strip()
    body = parser.get_text()
    return title, desc, body


def _parse_timedtext_xml(xml_text: str) -> str:
    """Parse YouTube timedtext XML captions into clean prose."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        segs = re.findall(r"<text[^>]*>(.*?)</text>", xml_text, flags=re.DOTALL)
        return " ".join(
            html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
            for s in segs
            if s.strip()
        )

    lines: List[str] = []
    for elem in root.iter():
        if elem.tag.endswith("text") or elem.tag.endswith("p"):
            txt = "".join(elem.itertext())
            cleaned = re.sub(r"\s+", " ", html.unescape(txt)).strip()
            if cleaned:
                lines.append(cleaned)
    return " ".join(lines)


def _ingest_github_url(
    url: str,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
) -> IngestResult:
    pair = extract_github_owner_repo(url)
    if not pair:
        raise IngestError("Invalid GitHub repository URL.")
    owner, repo = pair
    warnings: List[str] = []
    api_headers = {"Accept": "application/vnd.github+json"}
    api_base = "https://api.github.com/repos"

    meta_status, meta_text, _ = _safe_http_get(
        f"{api_base}/{owner}/{repo}",
        headers=api_headers,
        http_get=http_get,
        resolver=resolver,
    )
    repo_meta: Dict[str, Any] = {}
    if meta_status == 200:
        try:
            repo_meta = json.loads(meta_text)
        except Exception:
            warnings.append("Could not parse GitHub repository metadata JSON.")
    else:
        warnings.append(f"GitHub repo API returned HTTP {meta_status}.")

    readme_text = ""
    rm_status, rm_body, _ = _safe_http_get(
        f"{api_base}/{owner}/{repo}/readme",
        headers=api_headers,
        http_get=http_get,
        resolver=resolver,
    )
    if rm_status == 200:
        try:
            rm_json = json.loads(rm_body)
            if isinstance(rm_json, dict) and rm_json.get("content"):
                readme_text = base64.b64decode(rm_json["content"]).decode(
                    "utf-8", errors="replace"
                )
            else:
                readme_text = rm_body
        except Exception:
            readme_text = rm_body
    else:
        warnings.append(f"GitHub README unavailable (HTTP {rm_status}).")

    if meta_status != 200 and rm_status != 200:
        raise IngestError(
            f"GitHub repository '{owner}/{repo}' could not be fetched "
            f"(metadata HTTP {meta_status}, README HTTP {rm_status})."
        )

    title = str(repo_meta.get("full_name") or f"{owner}/{repo}")
    desc = str(repo_meta.get("description") or "").strip()
    homepage = str(repo_meta.get("homepage") or "").strip()
    language = str(repo_meta.get("language") or "").strip()
    stars = repo_meta.get("stargazers_count")
    topics = [str(t) for t in (repo_meta.get("topics") or []) if str(t).strip()]

    header_lines = [f"Repository: {title}", f"URL: {url}"]
    if desc:
        header_lines.append(f"Description: {desc}")
    if language:
        header_lines.append(f"Primary Language: {language}")
    if stars is not None:
        header_lines.append(
            f"GitHub Stars: {stars:,}"
            if isinstance(stars, int)
            else f"GitHub Stars: {stars}"
        )
    if homepage:
        header_lines.append(f"Homepage: {homepage}")
    if topics:
        header_lines.append("Topics: " + ", ".join(topics))

    cleaned_readme = _clean_markdown_body(readme_text) if readme_text else ""
    combined = "\n".join(header_lines)
    if cleaned_readme:
        combined = f"{combined}\n\n{cleaned_readme}"
    combined = combined[:INGEST_MAX_CONTENT_CHARS]

    summary, facts = extract_facts_deterministic(
        combined,
        title=title,
        source_ref=url,
        metadata={
            "owner": owner,
            "repo": repo,
            "language": language,
            "stars": stars,
            "homepage": homepage,
            "description": desc,
        },
    )
    return IngestResult(
        source_type="github",
        source_ref=url,
        title=title,
        raw_text=combined,
        summary=summary,
        tags=topics[:12],
        extracted_facts=facts,
        metadata={
            "owner": owner,
            "repo": repo,
            "language": language,
            "stars": stars,
            "homepage": homepage,
        },
        warnings=warnings,
    )


def _ingest_youtube_url(
    url: str,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
) -> IngestResult:
    video_id = extract_youtube_video_id(url)
    if not video_id:
        raise IngestError("Could not extract YouTube video ID from URL.")

    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    status, page_html, _ = _safe_http_get(
        watch_url,
        headers={"Accept-Language": "en,ar;q=0.9"},
        http_get=http_get,
        resolver=resolver,
    )
    if status >= 400:
        raise IngestError(f"YouTube page returned HTTP {status}.")

    warnings: List[str] = []
    title, meta_desc, _ = extract_html_article(page_html)
    if title.endswith(" - YouTube"):
        title = title[: -len(" - YouTube")].strip()

    short_desc = ""
    desc_match = re.search(r'"shortDescription"\s*:\s*"((?:\\.|[^"\\])*)"', page_html)
    if desc_match:
        try:
            short_desc = json.loads(f'"{desc_match.group(1)}"')
        except Exception:
            short_desc = meta_desc
    elif meta_desc:
        short_desc = meta_desc

    transcript_text = ""
    tracks_key_match = re.search(r'"captionTracks"\s*:\s*', page_html)
    if tracks_key_match:
        try:
            tracks, _ = json.JSONDecoder().raw_decode(page_html, tracks_key_match.end())
            if isinstance(tracks, list) and tracks:
                picked = tracks[0]
                for tr in tracks:
                    lc = str(tr.get("languageCode", "")).lower()
                    if lc.startswith(("ar", "en")):
                        picked = tr
                        break
                base_url = str(picked.get("baseUrl") or "").replace("\\u0026", "&")
                if base_url:
                    c_status, c_xml, _ = _safe_http_get(
                        base_url,
                        http_get=http_get,
                        resolver=resolver,
                    )
                    if c_status == 200 and c_xml.strip():
                        transcript_text = _parse_timedtext_xml(c_xml)
        except Exception as exc:
            warnings.append(f"Could not extract YouTube captions automatically: {exc}")

    if not transcript_text:
        warnings.append(
            "No public captions/transcript track was returned for this YouTube video; "
            "using video title and description. You can also paste the transcript text directly."
        )

    sections = [f"YouTube Video: {title or video_id}", f"URL: {watch_url}"]
    if short_desc:
        sections.append(f"Description:\n{short_desc.strip()}")
    if transcript_text:
        sections.append(f"Transcript:\n{transcript_text.strip()}")

    combined = "\n\n".join(sections)[:INGEST_MAX_CONTENT_CHARS]
    summary, facts = extract_facts_deterministic(
        combined,
        title=title or f"YouTube ({video_id})",
        source_ref=watch_url,
        metadata={"video_id": video_id, "has_transcript": bool(transcript_text)},
    )
    return IngestResult(
        source_type="youtube",
        source_ref=watch_url,
        title=title or f"YouTube ({video_id})",
        raw_text=combined,
        summary=summary,
        extracted_facts=facts,
        metadata={"video_id": video_id, "has_transcript": bool(transcript_text)},
        warnings=warnings,
    )


def _ingest_article_url(
    url: str,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
) -> IngestResult:
    status, body_html, headers = _safe_http_get(
        url,
        headers={"Accept": "text/html,application/xhtml+xml,text/plain;q=0.9"},
        http_get=http_get,
        resolver=resolver,
    )
    if status >= 400:
        raise IngestError(f"URL returned HTTP {status}.")

    ctype = (headers.get("Content-Type") or headers.get("content-type") or "").lower()
    if "text/plain" in ctype or "text/markdown" in ctype:
        res = ingest_markdown_text(
            body_html, filename=Path(urlparse(url).path).name or "article.md"
        )
        return res.model_copy(update={"source_type": "article", "source_ref": url})

    title, desc, body = extract_html_article(body_html)
    if not body and not desc:
        raise IngestError("Could not extract readable text from the page.")

    sections: List[str] = []
    if title:
        sections.append(title)
    if desc and desc not in body[:400]:
        sections.append(desc)
    if body:
        sections.append(body)

    combined = "\n\n".join(sections)[:INGEST_MAX_CONTENT_CHARS]
    summary, facts = extract_facts_deterministic(
        combined,
        title=title or url,
        source_ref=url,
    )
    return IngestResult(
        source_type="article",
        source_ref=url,
        title=title or url,
        raw_text=combined,
        summary=summary,
        extracted_facts=facts,
        metadata={"meta_description": desc},
    )


def ingest_url(
    url: str,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
) -> IngestResult:
    """Ingest a public web article, GitHub repository, or YouTube URL safely."""
    safe_url = validate_public_url(url, resolver=resolver)
    kind = detect_url_source_type(safe_url)
    if kind == "github":
        return _ingest_github_url(safe_url, http_get=http_get, resolver=resolver)
    if kind == "youtube":
        return _ingest_youtube_url(safe_url, http_get=http_get, resolver=resolver)
    return _ingest_article_url(safe_url, http_get=http_get, resolver=resolver)


# =============================================================================
# 3. Markdown / Obsidian & PDF File Ingestion
# =============================================================================


def _parse_yaml_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    """Parse lightweight YAML frontmatter without external PyYAML dependency."""
    match = re.match(
        r"^\ufeff?---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|$)", text, flags=re.DOTALL
    )
    if not match:
        return {}, text

    raw_fm = match.group(1)
    body = text[match.end() :]
    meta: Dict[str, Any] = {}
    current_list_key: Optional[str] = None

    for line in raw_fm.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key is not None:
            val = stripped[2:].strip().strip("'\"")
            if val:
                meta.setdefault(current_list_key, []).append(val)
            continue
        if ":" in line:
            key, rest = line.split(":", 1)
            k = key.strip().lower()
            v = rest.strip()
            if not v:
                meta[k] = []
                current_list_key = k
            elif v.startswith("[") and v.endswith("]"):
                items = [
                    it.strip().strip("'\"")
                    for it in v[1:-1].split(",")
                    if it.strip().strip("'\"")
                ]
                meta[k] = items
                current_list_key = None
            else:
                meta[k] = v.strip("'\"")
                current_list_key = None

    return meta, body


def _clean_markdown_body(md_text: str) -> str:
    """Normalize Markdown & Obsidian syntax (wikilinks, comments, embeds, callouts) into crisp text."""
    text = md_text or ""
    text = re.sub(r"%%.*?%%", "", text, flags=re.DOTALL)
    text = re.sub(
        r"!\[\[([^\]|]+)(?:\|([^\]]+))?\]\]",
        lambda m: (m.group(2) or "").strip(),
        text,
    )
    text = re.sub(
        r"\[\[([^\]|]+)\|([^\]]+)\]\]",
        lambda m: m.group(2).strip(),
        text,
    )
    text = re.sub(
        r"\[\[([^\]]+)\]\]",
        lambda m: m.group(1).split("#")[-1].strip(),
        text,
    )
    text = re.sub(
        r"^>\s*\[!([a-zA-Z_-]+)\]\s*(.*)$",
        lambda m: f"{m.group(1).capitalize()}: {m.group(2).strip()}".strip(),
        text,
        flags=re.MULTILINE,
    )
    # Process Markdown images BEFORE links so `![alt](https://...)` is not mangled into `!alt (url)`
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def ingest_markdown_text(
    text: str,
    filename: str = "note.md",
) -> IngestResult:
    """Ingest Markdown or Obsidian note text, resolving frontmatter, #tags, and [[wikilinks]]."""
    raw = (text or "").strip()
    if not raw:
        raise IngestError("Uploaded Markdown/text file is empty.")

    has_obsidian_markers = bool(
        re.search(
            r"\[\[[^\]]+\]\]|%%.*?%%|^>\s*\[![a-zA-Z_-]+\]",
            raw,
            flags=re.MULTILINE | re.DOTALL,
        )
    )
    frontmatter, body = _parse_yaml_frontmatter(raw)
    if frontmatter:
        has_obsidian_markers = True

    tags: List[str] = []
    fm_tags = frontmatter.get("tags")
    if isinstance(fm_tags, list):
        tags.extend(str(t).lstrip("#").strip() for t in fm_tags if str(t).strip())
    elif isinstance(fm_tags, str) and fm_tags.strip():
        tags.extend(
            t.lstrip("#").strip()
            for t in re.split(r"[,،\s]+", fm_tags)
            if t.strip()
        )
    for m in _TAG_RE.findall(body):
        if m.lower() not in {t.lower() for t in tags}:
            tags.append(m)

    title = str(frontmatter.get("title") or "").strip()
    if not title:
        h1 = re.search(r"^#\s+(.+)$", body, flags=re.MULTILINE)
        title = h1.group(1).strip() if h1 else Path(filename).stem

    cleaned_body = _clean_markdown_body(body)[:INGEST_MAX_CONTENT_CHARS]
    summary, facts = extract_facts_deterministic(
        cleaned_body,
        title=title,
        source_ref=filename,
        metadata={"frontmatter": frontmatter, "tags": tags},
    )

    source_type: Literal["obsidian", "markdown", "text"] = (
        "obsidian"
        if has_obsidian_markers
        else ("text" if filename.lower().endswith(".txt") else "markdown")
    )
    return IngestResult(
        source_type=source_type,
        source_ref=filename,
        title=title,
        raw_text=cleaned_body,
        summary=summary,
        tags=tags[:15],
        extracted_facts=facts,
        metadata={"frontmatter": frontmatter},
    )


def _unescape_pdf_string(raw_bytes: bytes) -> str:
    """Decode PDF literal string escapes (\\n, \\r, \\t, \\(, \\), octal codes)."""
    out = bytearray()
    i = 0
    n = len(raw_bytes)
    while i < n:
        ch = raw_bytes[i]
        if ch == 92 and i + 1 < n:
            nxt = raw_bytes[i + 1]
            escape_map = {
                ord("n"): 10,
                ord("r"): 13,
                ord("t"): 9,
                ord("b"): 8,
                ord("f"): 12,
                ord("("): 40,
                ord(")"): 41,
                ord("\\"): 92,
            }
            if nxt in escape_map:
                out.append(escape_map[nxt])
                i += 2
                continue
            oct_digits = []
            j = i + 1
            while j < n and len(oct_digits) < 3 and 48 <= raw_bytes[j] <= 55:
                oct_digits.append(chr(raw_bytes[j]))
                j += 1
            if oct_digits:
                out.append(int("".join(oct_digits), 8) & 0xFF)
                i = j
                continue
            i += 1
        out.append(ch)
        i += 1
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("latin-1", errors="replace")


def _extract_pdf_text_pure_python(pdf_bytes: bytes) -> str:
    """
    Pure-Python fallback PDF text extractor supporting uncompressed and /FlateDecode
    content streams (`BT ... ET`, `Tj`, `TJ`) so PDFs work with zero extra dependencies.
    """
    streams: List[bytes] = []
    for match in re.finditer(
        rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, flags=re.DOTALL
    ):
        chunk = match.group(1)
        try:
            streams.append(zlib.decompress(chunk))
        except zlib.error:
            streams.append(chunk)

    extracted_lines: List[str] = []
    lit_re = re.compile(rb"\((?:\\.|[^\\()])*\)")

    for stream in streams:
        if b"BT" not in stream and b"Tj" not in stream and b"TJ" not in stream:
            continue
        blocks = re.findall(rb"BT(.*?)ET", stream, flags=re.DOTALL) or [stream]
        for block in blocks:
            parts: List[str] = []
            for m in lit_re.finditer(block):
                raw_inner = m.group(0)[1:-1]
                decoded = _unescape_pdf_string(raw_inner)
                if decoded.strip():
                    parts.append(decoded)
            if parts:
                line = re.sub(r"\s+", " ", " ".join(parts)).strip()
                if line:
                    extracted_lines.append(line)

    return "\n".join(extracted_lines).strip()


def ingest_pdf_bytes(
    pdf_bytes: bytes,
    filename: str = "document.pdf",
) -> IngestResult:
    """Ingest a PDF catalog/document using pypdf/fitz when installed or pure-Python fallback."""
    if not pdf_bytes:
        raise IngestError("Uploaded PDF file is empty.")
    if len(pdf_bytes) > INGEST_MAX_BYTES:
        raise IngestError(
            f"PDF exceeds maximum supported size ({INGEST_MAX_BYTES // (1024 * 1024)} MiB)."
        )

    text = ""
    extractor_used = "pure_python"
    warnings: List[str] = []

    for mod_name in ("pypdf", "PyPDF2"):
        if text:
            break
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(io.BytesIO(pdf_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(p.strip() for p in pages if p.strip())
            if text:
                extractor_used = mod_name
        except Exception:
            continue

    if not text:
        try:
            import fitz  # type: ignore[import-not-found]

            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            pages = [page.get_text("text") or "" for page in doc]
            text = "\n\n".join(p.strip() for p in pages if p.strip())
            if text:
                extractor_used = "fitz"
        except Exception:
            pass

    if not text:
        text = _extract_pdf_text_pure_python(pdf_bytes)

    if not text.strip():
        raise IngestError(
            "Could not extract readable text from this PDF (it may be scanned images). "
            "Install `pypdf` or copy/paste the text directly."
        )

    cleaned = text.strip()[:INGEST_MAX_CONTENT_CHARS]
    title = Path(filename).stem
    first_line = cleaned.splitlines()[0].strip() if cleaned.splitlines() else ""
    if 4 <= len(first_line) <= 100:
        title = first_line

    summary, facts = extract_facts_deterministic(
        cleaned,
        title=title,
        source_ref=filename,
        metadata={"extractor": extractor_used},
    )
    return IngestResult(
        source_type="pdf",
        source_ref=filename,
        title=title,
        raw_text=cleaned,
        summary=summary,
        extracted_facts=facts,
        metadata={"extractor": extractor_used},
        warnings=warnings,
    )


def ingest_uploaded_file(
    filename: str,
    raw_bytes: bytes,
) -> IngestResult:
    """Dispatch uploaded file bytes (.md, .markdown, .txt, .pdf) cleanly."""
    if not raw_bytes:
        raise IngestError("Uploaded file is empty.")
    if len(raw_bytes) > INGEST_MAX_BYTES:
        raise IngestError(
            f"File '{filename}' exceeds {INGEST_MAX_BYTES // (1024 * 1024)} MiB limit."
        )
    lower = (filename or "").lower()
    if lower.endswith(".pdf") or raw_bytes[:5] == b"%PDF-":
        return ingest_pdf_bytes(raw_bytes, filename=filename or "document.pdf")
    decoded = raw_bytes.decode("utf-8", errors="replace")
    return ingest_markdown_text(decoded, filename=filename or "note.md")


# =============================================================================
# 4. Automatic Fact Extraction (Deterministic + Optional DSPy LLM Enrichment)
# =============================================================================


def extract_facts_deterministic(
    text: str,
    title: str = "",
    source_ref: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    max_facts: int = 10,
) -> Tuple[str, List[IngestedFactCandidate]]:
    """
    Extract verified factual candidates mapped to `FACT_VAULT_CATEGORIES` and build a concise
    source summary ready for Content Studio or Multi-Angle Campaign generation.
    """
    meta = metadata or {}
    candidates: List[IngestedFactCandidate] = []
    seen_content: set[str] = set()

    def _add(category: str, content: str) -> None:
        cleaned = re.sub(r"\s+", " ", (content or "").strip(" -•*"))
        if len(cleaned) < 8 or len(cleaned) > 320:
            return
        key = cleaned.lower()
        if key in seen_content or len(candidates) >= max_facts:
            return
        seen_content.add(key)
        cat = category if category in FACT_VAULT_CATEGORIES else FACT_VAULT_CATEGORIES[0]
        candidates.append(IngestedFactCandidate(category=cat, content=cleaned))

    if meta.get("description"):
        _add(
            "Product & Features",
            f"{title}: {meta['description']}" if title else str(meta["description"]),
        )
    if meta.get("homepage"):
        _add("Links & Contacts / DM", f"Official link: {meta['homepage']}")
    if source_ref.startswith(("http://", "https://")):
        _add("Links & Contacts / DM", f"Source reference: {source_ref}")

    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    for ln in lines:
        if len(candidates) >= max_facts:
            break
        if _PRICING_RE.search(ln):
            _add("Pricing & Offers", ln)
        elif _CONTACT_LINK_RE.search(ln):
            _add("Links & Contacts / DM", ln)
        elif _AUDIENCE_RE.search(ln):
            _add("Target Audience", ln)
        elif ln.startswith(("-", "*", "•")) or _METRIC_OR_FEATURE_RE.search(ln):
            _add("Product & Features", ln)

    if not candidates and lines:
        for ln in lines[:3]:
            _add("Product & Features", ln)

    summary_parts: List[str] = []
    if title:
        summary_parts.append(title)
    if candidates:
        summary_parts.append(
            "\n".join(f"- [{f.category}] {f.content}" for f in candidates[:6])
        )
    else:
        summary_parts.append((text or "")[:900].strip())

    summary = "\n\n".join(p for p in summary_parts if p).strip()[:1200]
    return summary, candidates


class FactVaultExtractor(dspy.Signature):
    """Extract concise, strictly grounded brand/product facts and a crisp drafting brief from
    source_text. NEVER invent prices, links, or metrics not explicitly present in source_text.
    Each fact line must use the format `[Category] Fact statement` where Category is one of:
    Product & Features | Pricing & Offers | Links & Contacts / DM | Target Audience | Brand Rules & Voice."""

    title: str = dspy.InputField(desc="Title of the imported document or link")
    source_text: str = dspy.InputField(
        desc="Cleaned text extracted from URL, Markdown/Obsidian, or PDF"
    )
    brief_summary: str = dspy.OutputField(
        desc="Concise 3-5 line drafting brief capturing the core value, numbers, and angle of the source"
    )
    fact_lines: List[str] = dspy.OutputField(
        desc="Up to 8 grounded factual items formatted as '[Category] concrete fact'"
    )


class FactExtractorModule(dspy.Module):
    """Optional DSPy LLM fact extractor that refines deterministic ingest results."""

    def __init__(self) -> None:
        super().__init__()
        self.extract = dspy.ChainOfThought(FactVaultExtractor)
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        title: str,
        source_text: str,
    ) -> Tuple[str, List[IngestedFactCandidate]]:
        self.last_usage = TokenUsage()
        pred = self.extract(
            title=title or "Imported Source",
            source_text=(source_text or "")[:8000],
        )
        self.last_usage = extract_prediction_usage(pred)
        brief = str(getattr(pred, "brief_summary", "") or "").strip()
        raw_lines = getattr(pred, "fact_lines", None) or []

        parsed: List[IngestedFactCandidate] = []
        seen: set[str] = set()
        for line in raw_lines:
            txt = str(line or "").strip(" -•*")
            if not txt:
                continue
            m = re.match(r"^\[([^\]]+)\]\s*(.+)$", txt)
            if m:
                raw_cat, content = m.group(1).strip(), m.group(2).strip()
                cat = (
                    raw_cat
                    if raw_cat in FACT_VAULT_CATEGORIES
                    else FACT_VAULT_CATEGORIES[0]
                )
            else:
                cat, content = FACT_VAULT_CATEGORIES[0], txt
            if content and content.lower() not in seen:
                seen.add(content.lower())
                parsed.append(IngestedFactCandidate(category=cat, content=content))

        return brief, parsed


def enrich_ingest_with_lm(
    result: IngestResult,
    lm: dspy.LM,
    adapter: Optional[Any] = None,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
    extractor: Optional[FactExtractorModule] = None,
) -> IngestResult:
    """Enrich an `IngestResult` with LLM-extracted summary and facts while keeping deterministic fallback."""
    mod = extractor or FactExtractorModule()
    snap = snapshot_lm_history(lm)
    ctx = (
        dspy.context(lm=lm, adapter=adapter, track_usage=True)
        if adapter is not None
        else dspy.context(lm=lm, track_usage=True)
    )
    with ctx:
        brief, llm_facts = mod(title=result.title, source_text=result.raw_text)
    usage = collect_lm_history_usage(
        snap, lm, fallback_usage=mod.last_usage, pricing_map=pricing_map
    )
    return result.model_copy(
        update={
            "summary": brief or result.summary,
            "extracted_facts": llm_facts or result.extracted_facts,
            "usage": result.usage + usage,
        }
    )
