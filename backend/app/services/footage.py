"""Legitimate stock-footage auto-sourcing: search and download b-roll for a scene's topic from Pexels,
Pixabay and Wikimedia Commons - the sources explicitly named for this feature - respecting each one's own
licensing and attribution requirements.

* Pexels and Pixabay need a free API key (Settings -> API keys); Wikimedia Commons needs none.
* Every search result is written to the ``SourcedFootage`` provenance ledger before anything is downloaded
  - license, credit and a link back to the source page - so there is always an audit trail of what was
  found and under what terms, independent of whether it was ever used in a render.
* ``search_all`` fans out across whichever sources are configured and dedupes by (source, source_id).
  ``pick_least_used`` layers scene selection on top of a search's results: it biases away from assets
  already picked for an earlier scene in the same generation, then away from ones this installation has
  historically reused the most - "avoid unnecessary repeats" without needing every scene decided up front.
* Downloads go through ``app.services.remote_media.download``, which already enforces the SSRF/host
  checks and size cap this app uses for every other "fetch a file from a URL" path.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy.orm import Session

from app.models import FootageSource, SourcedFootage, utcnow
from app.services import remote_media
from app.services.settings_store import get_secret
from app.services.storage import get_storage
from app.services.usage import record_usage

log = logging.getLogger(__name__)

PEXELS_SEARCH_URL = "https://api.pexels.com/videos/search"
PIXABAY_SEARCH_URL = "https://pixabay.com/api/videos/"
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "ViralClipAI/0.1 (stock-footage sourcing; +https://github.com/karstenhiemstra/viral-clip-ai)"

_TIMEOUT = httpx.Timeout(10.0, read=20.0)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class FootageError(Exception):
    pass


class MissingApiKey(FootageError):
    def __init__(self, source: str):
        self.source = source
        super().__init__(f"Geen API-key ingesteld voor {source}.")


@dataclass
class FootageClip:
    """One search result: enough to pick, credit and (if chosen) download the asset."""

    source: str
    source_id: str
    query: str
    page_url: str
    download_url: str
    preview_url: str | None
    license: str
    credit: str | None
    width: int | None
    height: int | None
    duration: float | None = None
    row_id: int | None = field(default=None, compare=False)  # set once upsert_footage() has run

    @property
    def orientation(self) -> str:
        if not self.width or not self.height:
            return "unknown"
        return "portrait" if self.height >= self.width else "landscape"


def _client(**headers: str) -> httpx.Client:
    return httpx.Client(timeout=_TIMEOUT, headers={"User-Agent": USER_AGENT, **headers})


# --- Pexels --------------------------------------------------------------------------------------


def _best_pexels_file(files: list[dict[str, Any]], orientation: str) -> dict[str, Any] | None:
    """The smallest file that is still >=1080 on the short side and in the requested orientation (never
    ship an SD file if HD exists; never fetch 4K for a 1080x1920 render); else the largest available."""

    def short_side(f: dict[str, Any]) -> int:
        return min(f.get("width") or 0, f.get("height") or 0)

    matching = [f for f in files if bool(f.get("height", 0) >= f.get("width", 0)) == (orientation == "portrait")]
    pool = matching or files
    hd = [f for f in pool if short_side(f) >= 1080]
    return min(hd, key=short_side) if hd else max(pool, key=short_side, default=None)


def search_pexels(query: str, db: Session, *, per_page: int = 8, orientation: str = "portrait") -> list[FootageClip]:
    key = get_secret(db, "pexels_api_key")
    if not key:
        raise MissingApiKey("Pexels")
    params = {"query": query, "per_page": max(1, min(per_page, 80)), "orientation": orientation}
    try:
        with _client(Authorization=key) as client:
            resp = client.get(PEXELS_SEARCH_URL, params=params)
    except httpx.HTTPError as e:
        raise FootageError(f"Pexels is niet bereikbaar ({type(e).__name__}).") from e
    record_usage("pexels", "videos.search", units=1)
    if resp.status_code == 401:
        raise FootageError("Pexels API-key wordt geweigerd (ongeldig of verlopen).")
    if resp.status_code == 429:
        raise FootageError("Pexels rate limit bereikt, probeer later opnieuw.")
    if resp.status_code != 200:
        raise FootageError(f"Pexels gaf HTTP {resp.status_code} terug.")
    out: list[FootageClip] = []
    for v in resp.json().get("videos", []):
        files = [f for f in v.get("video_files", []) if f.get("file_type") == "video/mp4" and f.get("width")]
        best = _best_pexels_file(files, orientation)
        if not best or not best.get("link"):
            continue
        user = v.get("user") or {}
        out.append(FootageClip(
            source=FootageSource.PEXELS, source_id=str(v["id"]), query=query,
            page_url=v.get("url", ""), download_url=best["link"], preview_url=v.get("image"),
            license="Pexels License (gratis; naamsvermelding gewaardeerd, niet verplicht)",
            credit=user.get("name"), width=best.get("width"), height=best.get("height"),
            duration=v.get("duration"),
        ))
    return out


# --- Pixabay -------------------------------------------------------------------------------------


def search_pixabay(query: str, db: Session, *, per_page: int = 8) -> list[FootageClip]:
    key = get_secret(db, "pixabay_api_key")
    if not key:
        raise MissingApiKey("Pixabay")
    params = {"key": key, "q": query, "per_page": max(3, min(per_page, 200)), "safesearch": "true"}
    try:
        with _client() as client:
            resp = client.get(PIXABAY_SEARCH_URL, params=params)
    except httpx.HTTPError as e:
        raise FootageError(f"Pixabay is niet bereikbaar ({type(e).__name__}).") from e
    record_usage("pixabay", "videos", units=1)
    if resp.status_code == 400:
        raise FootageError("Pixabay API-key wordt geweigerd (ongeldig).")
    if resp.status_code == 429:
        raise FootageError("Pixabay rate limit bereikt, probeer later opnieuw.")
    if resp.status_code != 200:
        raise FootageError(f"Pixabay gaf HTTP {resp.status_code} terug.")
    out: list[FootageClip] = []
    for hit in resp.json().get("hits", []):
        videos = hit.get("videos") or {}
        best = videos.get("large") or videos.get("medium") or videos.get("small") or videos.get("tiny")
        if not best or not best.get("url"):
            continue
        out.append(FootageClip(
            source=FootageSource.PIXABAY, source_id=str(hit["id"]), query=query,
            page_url=hit.get("pageURL", ""), download_url=best["url"], preview_url=hit.get("userImageURL") or None,
            license="Pixabay Content License (gratis; naamsvermelding gewaardeerd, niet verplicht)",
            credit=hit.get("user"), width=best.get("width"), height=best.get("height"), duration=hit.get("duration"),
        ))
    return out


# --- Wikimedia Commons -----------------------------------------------------------------------------


def _strip_html(value: str | None) -> str | None:
    if not value:
        return None
    text = _HTML_TAG_RE.sub("", value).strip()
    return text or None


def search_wikimedia(query: str, *, limit: int = 8) -> list[FootageClip]:
    """No key needed. Commons' search has no video-only filter, so namespace-6 (File:) search is
    over-fetched and then every candidate's real MIME type is checked via imageinfo - a title landing in
    the results is never assumed to be a video until that check passes."""
    try:
        with _client() as client:
            search_resp = client.get(COMMONS_API_URL, params={
                "action": "query", "list": "search", "format": "json",
                "srnamespace": 6, "srlimit": min(max(limit, 1) * 3, 50),
                "srsearch": f"{query} filetype:video",
            })
            if search_resp.status_code == 429:
                raise FootageError("Wikimedia Commons rate limit bereikt, probeer later opnieuw.")
            if search_resp.status_code != 200:
                raise FootageError(f"Wikimedia Commons gaf HTTP {search_resp.status_code} terug.")
            titles = [r["title"] for r in search_resp.json().get("query", {}).get("search", [])]
            if not titles:
                return []
            titles = titles[: max(limit, 1) * 2]
            info_resp = client.get(COMMONS_API_URL, params={
                "action": "query", "format": "json", "prop": "imageinfo",
                "titles": "|".join(titles), "iiprop": "url|size|mime|user|extmetadata",
            })
            if info_resp.status_code != 200:
                raise FootageError(f"Wikimedia Commons gaf HTTP {info_resp.status_code} terug.")
    except httpx.HTTPError as e:
        raise FootageError(f"Wikimedia Commons is niet bereikbaar ({type(e).__name__}).") from e
    pages = info_resp.json().get("query", {}).get("pages", {})
    out: list[FootageClip] = []
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        ii = infos[0]
        if not str(ii.get("mime", "")).startswith("video/") or not ii.get("url"):
            continue
        meta = ii.get("extmetadata") or {}
        license_name = (meta.get("LicenseShortName") or {}).get("value") or "zie bestandspagina op Commons"
        title = page.get("title", "")
        out.append(FootageClip(
            source=FootageSource.WIKIMEDIA, source_id=title, query=query,
            page_url=f"https://commons.wikimedia.org/wiki/{title.replace(' ', '_')}",
            download_url=ii["url"], preview_url=ii.get("thumburl") or ii.get("url"),
            license=license_name, credit=_strip_html((meta.get("Artist") or {}).get("value")),
            width=ii.get("width"), height=ii.get("height"), duration=ii.get("duration"),
        ))
        if len(out) >= limit:
            break
    return out


# --- combined search + provenance ----------------------------------------------------------------


def upsert_footage(db: Session, clips: list[FootageClip]) -> list[FootageClip]:
    """Write every result to the provenance ledger (get-or-create by source+source_id) and attach each
    clip's row id. Runs for every result a search returns, used or not, so the ledger covers what was
    *seen* as well as what was downloaded."""
    for clip in clips:
        row = db.query(SourcedFootage).filter_by(source=clip.source, source_id=clip.source_id).one_or_none()
        if row is None:
            row = SourcedFootage(source=clip.source, source_id=clip.source_id)
            db.add(row)
        row.query = clip.query
        row.page_url = clip.page_url
        row.download_url = clip.download_url
        row.preview_url = clip.preview_url
        row.license = clip.license
        row.credit = clip.credit
        row.width = clip.width
        row.height = clip.height
        row.duration = clip.duration
        db.flush()
        clip.row_id = row.id
    db.commit()
    return clips


def search_all(
    query: str, db: Session, *, per_source: int = 4, sources: tuple[str, ...] | None = None,
    orientation: str = "portrait",
) -> dict[str, Any]:
    """Search every requested source for ``query`` (default: all three). A source that has no key or is
    unreachable never aborts the others - its message is reported per-source instead, so the caller (or a
    human) can see *why* a source contributed nothing. Returns {"clips": [...], "errors": {source: msg}}."""
    wanted = sources or FootageSource.ALL
    clips: list[FootageClip] = []
    errors: dict[str, str] = {}
    seen: set[tuple[str, str]] = set()

    def _add(result: list[FootageClip]) -> None:
        for c in result:
            key = (c.source, c.source_id)
            if key in seen:
                continue
            seen.add(key)
            clips.append(c)

    if FootageSource.PEXELS in wanted:
        try:
            _add(search_pexels(query, db, per_page=per_source, orientation=orientation))
        except FootageError as e:
            errors[FootageSource.PEXELS] = str(e)
    if FootageSource.PIXABAY in wanted:
        try:
            _add(search_pixabay(query, db, per_page=per_source))
        except FootageError as e:
            errors[FootageSource.PIXABAY] = str(e)
    if FootageSource.WIKIMEDIA in wanted:
        try:
            _add(search_wikimedia(query, limit=per_source))
        except FootageError as e:
            errors[FootageSource.WIKIMEDIA] = str(e)

    upsert_footage(db, clips)
    return {"clips": clips, "errors": errors}


def pick_least_used(
    clips: list[FootageClip], db: Session, already_picked: set[tuple[str, str]] | None = None,
) -> FootageClip | None:
    """Pick the best candidate for one scene: prefer a clip not already picked for an earlier scene in
    this same generation, then the one this installation has historically reused the least. Avoids
    needing every scene's footage decided up front to still "avoid unnecessary repeats" overall."""
    already_picked = already_picked or set()
    candidates = [c for c in clips if (c.source, c.source_id) not in already_picked] or list(clips)
    if not candidates:
        return None
    ids = [c.row_id for c in candidates if c.row_id is not None]
    usage = {r.id: r.used_count for r in db.query(SourcedFootage).filter(SourcedFootage.id.in_(ids))} if ids else {}
    return min(candidates, key=lambda c: usage.get(c.row_id, 0))


def mark_used(db: Session, clip: FootageClip) -> None:
    if not clip.row_id:
        return
    row = db.get(SourcedFootage, clip.row_id)
    if row is not None:
        row.used_count += 1
        row.last_used_at = utcnow()
        db.commit()


def check_key(source: str, key: str) -> tuple[bool, str]:
    """One cheap real request with a given (not-yet-saved) key, for the Settings page's "test connection"."""
    try:
        if source == FootageSource.PEXELS:
            with _client(Authorization=key) as client:
                resp = client.get(PEXELS_SEARCH_URL, params={"query": "nature", "per_page": 1})
            if resp.status_code == 401:
                return False, "Pexels API-key wordt geweigerd (ongeldig of verlopen)."
            if resp.status_code != 200:
                return False, f"Pexels gaf HTTP {resp.status_code} terug."
            return True, "Verbonden met de Pexels Video API."
        if source == FootageSource.PIXABAY:
            with _client() as client:
                resp = client.get(PIXABAY_SEARCH_URL, params={"key": key, "q": "nature", "per_page": 3})
            if resp.status_code == 400:
                return False, "Pixabay API-key wordt geweigerd (ongeldig)."
            if resp.status_code != 200:
                return False, f"Pixabay gaf HTTP {resp.status_code} terug."
            return True, "Verbonden met de Pixabay API."
        return False, f"Onbekende footage-bron: {source}."
    except httpx.HTTPError as e:
        return False, f"{source.title()} is niet bereikbaar vanaf deze computer ({type(e).__name__})."


def download_clip(clip: FootageClip, db: Session) -> Path:
    """Download (or return the already-cached copy of) one clip's file."""
    row = db.get(SourcedFootage, clip.row_id) if clip.row_id else None
    storage = get_storage()
    if row and row.storage_key and storage.exists(row.storage_key):
        return storage.local_path(row.storage_key)
    tmp = remote_media.download(clip.download_url)
    key = f"footage/{clip.source}/{clip.source_id}{tmp.suffix or '.mp4'}"
    size = tmp.stat().st_size
    storage.put_file(key, tmp)
    if row is not None:
        row.storage_key = key
        row.bytes = size
        db.commit()
    return storage.local_path(key)
