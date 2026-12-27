"""
Content Ingest facade (zero Streamlit, zero direct `requests`/`socket`/`urllib` imports).
Delegates network mechanics to `transport.http_client`, external fetches to `clients/`,
local document parsing to `core.ingest_parsers`, and fact extraction to `core.fact_extractor`.
"""

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple
from urllib.parse import urlparse

from post_optimizer.clients.github_client import (
    extract_github_owner_repo,
    fetch_github_repo,
)
from post_optimizer.clients.web_article_client import fetch_web_article
from post_optimizer.clients.youtube_client import (
    extract_youtube_video_id,
    fetch_youtube_video,
)
from post_optimizer.constants import (
    INGEST_MAX_BYTES,
    INGEST_MAX_CONTENT_CHARS,
    INGEST_TIMEOUT_SEC,
)
from post_optimizer.core.fact_extractor import (
    FactExtractorModule,
    FactVaultExtractor,
    enrich_ingest_with_lm,
    extract_facts_deterministic,
)
from post_optimizer.core.ingest_parsers import (
    IngestError,
    clean_markdown_body,
    extract_html_article,
    extract_pdf_text_pure_python,
    ingest_markdown_text,
    ingest_pdf_bytes,
    ingest_uploaded_file,
    parse_timedtext_xml,
    parse_yaml_frontmatter,
)
from post_optimizer.models import IngestResult
from post_optimizer.transport.http_client import (
    USER_AGENT,
    HttpTransportError,
    read_bounded_response_text,
    safe_http_get,
)
from post_optimizer.transport.http_client import (
    validate_public_url as _transport_validate_public_url,
)

# Backwards-compatible aliases for tests and callers
_clean_markdown_body = clean_markdown_body
_parse_yaml_frontmatter = parse_yaml_frontmatter
_parse_timedtext_xml = parse_timedtext_xml
_extract_pdf_text_pure_python = extract_pdf_text_pure_python


def validate_public_url(
    url: str,
    resolver: Optional[Callable[..., Any]] = None,
) -> str:
    """Validate scheme, hostname, and resolved IP addresses to prevent SSRF attacks."""
    try:
        return _transport_validate_public_url(url, resolver=resolver)
    except HttpTransportError as exc:
        raise IngestError(str(exc)) from exc


def _read_bounded_response_text(resp: Any, max_bytes: int) -> str:
    """Read HTTP response text safely without buffering unbounded payloads into RAM."""
    return read_bounded_response_text(resp, max_bytes=max_bytes)


def _safe_http_get(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = INGEST_TIMEOUT_SEC,
    max_bytes: int = INGEST_MAX_BYTES,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
) -> Tuple[int, str, Dict[str, str]]:
    """Fetch a public URL safely with SSRF checks on initial URL & redirects, plus bounded streaming."""
    try:
        return safe_http_get(
            url,
            headers=headers,
            timeout=timeout,
            max_bytes=max_bytes,
            http_get=http_get,
            resolver=resolver,
            user_agent=USER_AGENT,
        )
    except HttpTransportError as exc:
        raise IngestError(str(exc)) from exc


def detect_url_source_type(url: str) -> Literal["github", "youtube", "article"]:
    """Classify a public URL as GitHub repository, YouTube video, or generic web article."""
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


def _ingest_github_url(
    url: str,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
) -> IngestResult:
    try:
        fetched = fetch_github_repo(url, http_get=http_get, resolver=resolver)
    except HttpTransportError as exc:
        raise IngestError(str(exc)) from exc

    owner: str = fetched["owner"]
    repo: str = fetched["repo"]
    repo_meta: Dict[str, Any] = fetched["repo_meta"]
    readme_text: str = fetched["readme_text"]
    warnings: List[str] = list(fetched["warnings"])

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

    cleaned_readme = clean_markdown_body(readme_text) if readme_text else ""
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
    try:
        fetched = fetch_youtube_video(url, http_get=http_get, resolver=resolver)
    except HttpTransportError as exc:
        raise IngestError(str(exc)) from exc

    video_id: str = fetched["video_id"]
    watch_url: str = fetched["watch_url"]
    page_html: str = fetched["page_html"]
    caption_xml: str = fetched["caption_xml"]
    warnings: List[str] = list(fetched["warnings"])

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

    transcript_text = parse_timedtext_xml(caption_xml) if caption_xml else ""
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
    try:
        body_html, headers = fetch_web_article(url, http_get=http_get, resolver=resolver)
    except HttpTransportError as exc:
        raise IngestError(str(exc)) from exc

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


__all__ = [
    "USER_AGENT",
    "IngestError",
    "FactVaultExtractor",
    "FactExtractorModule",
    "validate_public_url",
    "detect_url_source_type",
    "extract_github_owner_repo",
    "extract_youtube_video_id",
    "extract_html_article",
    "ingest_url",
    "ingest_markdown_text",
    "ingest_pdf_bytes",
    "ingest_uploaded_file",
    "extract_facts_deterministic",
    "enrich_ingest_with_lm",
]
