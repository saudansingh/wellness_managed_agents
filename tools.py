import os
import time

import requests
from bs4 import BeautifulSoup
from googleapiclient.discovery import build
from langchain_core.tools import tool

# =========================================================
# Config helpers (read lazily so load order of .env never matters)
# =========================================================
def _env(name: str) -> str:
    value = os.getenv(name, "")
    return "" if value.startswith("YOUR_") else value


# =========================================================
# Tiny TTL cache: saves YouTube quota (100 units/search) and latency
# =========================================================
_CACHE: dict = {}
_CACHE_TTL_SECONDS = 3600
_CACHE_MAX_ENTRIES = 200


def _cache_get(key):
    entry = _CACHE.get(key)
    if not entry:
        return None
    stored_at, value = entry
    if time.monotonic() - stored_at > _CACHE_TTL_SECONDS:
        _CACHE.pop(key, None)
        return None
    return value


def _cache_set(key, value):
    if len(_CACHE) >= _CACHE_MAX_ENTRIES:
        oldest = min(_CACHE, key=lambda k: _CACHE[k][0])
        _CACHE.pop(oldest, None)
    _CACHE[key] = (time.monotonic(), value)


# =========================================================
# HELPER: Token budget trimming (no network calls)
# =========================================================
def trim_to_token_budget(raw_text: str, max_tokens: int = 1200) -> str:
    """
    Trims text to roughly `max_tokens` using the ~4 characters per token rule of thumb,
    cutting at a sentence or line boundary where possible. Replaces the old chunker,
    which made one Gemini count_tokens API call per sentence.
    """
    limit = max_tokens * 4
    if len(raw_text) <= limit:
        return raw_text.strip()

    cut = raw_text[:limit]
    boundary = max(cut.rfind("\n"), cut.rfind(". "))
    if boundary > limit * 0.5:
        cut = cut[: boundary + 1]
    return cut.strip()


# =========================================================
# TOOL 1: YouTube Search Tool
# =========================================================
_youtube_client = None


def _get_youtube_client(api_key: str):
    global _youtube_client
    if _youtube_client is None:
        _youtube_client = build("youtube", "v3", developerKey=api_key, cache_discovery=False)
    return _youtube_client


@tool
def search_youtube_videos(query: str, max_results: int = 2) -> str:
    """
    Searches YouTube for instructional or exercise videos.
    Returns title and URL pairs.
    """
    api_key = _env("YOUTUBE_API_KEY")
    if not api_key:
        return "YouTube search is currently disabled (missing YOUTUBE_API_KEY)."

    max_results = max(1, min(int(max_results), 5))
    cache_key = ("yt", query.strip().lower(), max_results)
    cached = _cache_get(cache_key)
    if cached:
        return cached

    try:
        response = _get_youtube_client(api_key).search().list(
            q=query,
            part="id,snippet",
            type="video",
            maxResults=max_results,
        ).execute()

        video_results = []
        for item in response.get("items", []):
            title = item["snippet"]["title"]
            video_id = item["id"]["videoId"]
            video_results.append(
                f"VIDEO_TITLE: {title} | VIDEO_URL: https://www.youtube.com/watch?v={video_id}"
            )

        if not video_results:
            return f"No verified video assets found for query: '{query}'."

        result = "\n".join(video_results)
        _cache_set(cache_key, result)
        return result

    except Exception as e:
        return f"Error executing YouTube search tool: {str(e)}"


# =========================================================
# TOOL 2: Web Search & Scraping Tool
# =========================================================
_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


def _fetch_page_text(url: str) -> str:
    """Returns cleaned article text for a URL, or '' if it can't be read."""
    try:
        page = requests.get(url, headers=_BROWSER_HEADERS, timeout=5)
        if page.status_code != 200:
            return ""
        soup = BeautifulSoup(page.text, "html.parser")
        for element in soup(["script", "style", "nav", "footer", "header", "aside", "form", "iframe"]):
            element.decompose()

        blocks = []
        for tag in soup.find_all(["p", "li", "h1", "h2", "h3"]):
            text = tag.get_text().strip()
            if len(text) > 30:
                blocks.append(text)
        return trim_to_token_budget("\n".join(blocks), max_tokens=1200)
    except Exception:
        return ""


@tool
def search_and_scrape_recipe(query: str) -> str:
    """
    Queries Google Custom Search for recipes and parses content.
    """
    api_key = _env("GOOGLE_SEARCH_API_KEY")
    cx = _env("GOOGLE_CX")
    if not api_key or not cx:
        return "Recipe search is currently disabled (missing GOOGLE_SEARCH_API_KEY or GOOGLE_CX)."

    cache_key = ("recipe", query.strip().lower())
    cached = _cache_get(cache_key)
    if cached:
        return cached

    try:
        response = requests.get(
            "https://www.googleapis.com/customsearch/v1",
            params={"key": api_key, "cx": cx, "q": query, "num": 3},
            timeout=5,
        )
        data = response.json()

        # Surface real API failures (quota, bad key) instead of calling them "no results".
        if "error" in data:
            reason = data["error"].get("message", "unknown error")
            return f"Recipe search failed: {reason}"

        items = data.get("items", [])
        if not items:
            return f"Could not locate recipe sources for query: '{query}'."

        # Try the top results until one can actually be read.
        for item in items[:2]:
            body = _fetch_page_text(item["link"])
            if body:
                result = (
                    f"SOURCE_WEBSITE: {item['title']}\n"
                    f"SOURCE_URL: {item['link']}\n\n"
                    f"RAW_SCRAPED_DATA:\n{body}"
                )
                _cache_set(cache_key, result)
                return result

        links = ", ".join(i["link"] for i in items[:2])
        return f"Found sources ({links}) but their content could not be read."

    except Exception as e:
        return f"Error executing recipe scraper tool: {str(e)}"
