import os
import re
import feedparser
import httpx
from dotenv import load_dotenv

load_dotenv()

# Default live Delhi emergency RSS feeds + optional custom Google Alert RSS URL in .env
DEFAULT_FEEDS = [
    "https://news.google.com/rss/search?q=Delhi+fire+OR+gas+leak+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
    "https://news.google.com/rss/search?q=Delhi+waterlogging+OR+road+accident+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
]


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def fetch_live_emergency_alerts(seen_links: set[str], max_new: int = 3) -> list[dict]:
    """Fetches unseen emergency headlines from Google Alerts / News RSS feeds."""
    custom_rss = os.getenv("GOOGLE_ALERT_RSS_URL", "").strip()
    feeds = ([custom_rss] if custom_rss else []) + DEFAULT_FEEDS

    new_items = []
    with httpx.Client(timeout=10.0, follow_redirects=True) as client:
        for url in feeds:
            if not url or len(new_items) >= max_new:
                continue
            try:
                resp = client.get(url)
                resp.raise_for_status()
                parsed = feedparser.parse(resp.text)
                for entry in parsed.entries:
                    link = getattr(entry, "link", "").strip()
                    title = _strip_html(getattr(entry, "title", ""))
                    summary = _strip_html(getattr(entry, "summary", ""))
                    if not link or link in seen_links or not title:
                        continue
                    seen_links.add(link)
                    raw_text = f"{title}. {summary}" if summary and summary != title else title
                    new_items.append({
                        "raw_text": raw_text[:600],
                        "source": "google_alerts_rss",
                        "link": link,
                    })
                    if len(new_items) >= max_new:
                        break
            except Exception:
                continue

    return new_items