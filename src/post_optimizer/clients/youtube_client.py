"""Outbound YouTube page and timedtext caption client."""

import json
import re
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from post_optimizer.transport.http_client import HttpTransportError, safe_http_get


def extract_youtube_video_id(url: str) -> Optional[str]:
    """Extract an 11-character YouTube video ID from standard, short, embed, or live URLs."""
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


def fetch_youtube_video(
    url: str,
    *,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Fetch a YouTube watch page HTML and optional timedtext caption XML."""
    video_id = extract_youtube_video_id(url)
    if not video_id:
        raise HttpTransportError("Could not extract YouTube video ID from URL.")

    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    status, page_html, _ = safe_http_get(
        watch_url,
        headers={"Accept-Language": "en,ar;q=0.9"},
        http_get=http_get,
        resolver=resolver,
    )
    if status >= 400:
        raise HttpTransportError(f"YouTube page returned HTTP {status}.")

    warnings: List[str] = []
    caption_xml = ""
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
                    c_status, c_xml, _ = safe_http_get(
                        base_url,
                        http_get=http_get,
                        resolver=resolver,
                    )
                    if c_status == 200 and c_xml.strip():
                        caption_xml = c_xml
        except Exception as exc:
            warnings.append(f"Could not extract YouTube captions automatically: {exc}")

    return {
        "video_id": video_id,
        "watch_url": watch_url,
        "page_html": page_html,
        "caption_xml": caption_xml,
        "warnings": warnings,
    }
