"""
Pure local document & markup parsers for Content Ingest (HTML, TimedText XML, Markdown/Obsidian, PDF).
Zero HTTP, zero socket, zero Streamlit dependency.
"""

import html
import io
import re
import xml.etree.ElementTree as ET
import zlib
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from post_optimizer.constants import INGEST_MAX_BYTES, INGEST_MAX_CONTENT_CHARS
from post_optimizer.core.fact_extractor import extract_facts_deterministic
from post_optimizer.models import IngestResult

_TAG_RE = re.compile(r"(?<![\w#/])#([A-Za-z\u0600-\u06FF][\w\u0600-\u06FF/-]{1,39})")


class IngestError(RuntimeError):
    """Structured error raised when URL/file ingestion or SSRF validation fails."""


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


def parse_timedtext_xml(xml_text: str) -> str:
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


def parse_yaml_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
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


def clean_markdown_body(md_text: str) -> str:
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
    frontmatter, body = parse_yaml_frontmatter(raw)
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

    cleaned_body = clean_markdown_body(body)[:INGEST_MAX_CONTENT_CHARS]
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
            oct_digits: List[str] = []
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


def extract_pdf_text_pure_python(pdf_bytes: bytes) -> str:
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
        text = extract_pdf_text_pure_python(pdf_bytes)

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
