# src/extract_text.py
import requests
from bs4 import BeautifulSoup
from newspaper import Article
from urllib.parse import urlparse
import re

def extract_with_newspaper3k(url: str):
    """
    Try extracting article text using Newspaper3k.
    Returns dict or None if it fails.
    """
    try:
        article = Article(url)
        article.download()
        article.parse()

        return {
            "title": article.title or None,
            "text": article.text or None,
            "author": article.authors[0] if article.authors else None,
            "date": article.publish_date.isoformat() if article.publish_date else None,
            "top_image": article.top_image or None,
            "source": "newspaper3k",
        }

    except Exception:
        return None


def clean_text(text: str):
    """
    Basic cleaning for fallback extractor.
    Removes scripts, styles, super short lines, and duplicate whitespace.
    """
    if not text:
        return ""

    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_with_custom(html: str, url: str = None):
    """
    Custom fallback extractor using BeautifulSoup.
    Extracts title, main text, author if possible.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Title
    title_tag = soup.find("h1") or soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else None

    # Remove scripts, navbars, footers
    for bad in soup(["script", "style", "header", "footer", "nav"]):
        bad.extract()

    # Extract paragraphs
    paragraphs = [p.get_text(strip=True) for p in soup.find_all("p")]
    paragraphs = [p for p in paragraphs if len(p.split()) > 4]  # filter tiny lines
    text = "\n\n".join(paragraphs)

    # Author extraction (simple, optional)
    author = None
    author_meta = soup.find(attrs={"name": "author"})
    if author_meta and author_meta.get("content"):
        author = author_meta["content"]

    # Publish date (very optional)
    date = None
    date_meta = soup.find("meta", {"property": "article:published_time"})
    if date_meta and date_meta.get("content"):
        date = date_meta["content"]

    # Image
    top_image = None
    og_image = soup.find("meta", property="og:image")
    if og_image and og_image.get("content"):
        top_image = og_image["content"]

    return {
        "title": title,
        "text": clean_text(text),
        "author": author,
        "date": date,
        "top_image": top_image,
        "source": "custom",
    }


def extract_article_from_url(url: str):
    """
    Full pipeline:
    1) Try Newspaper3k
    2) If fail → fallback to custom extractor
    """
    # First try newspaper3k
    result = extract_with_newspaper3k(url)
    if result and result.get("text"):
        return result

    # If that fails → fetch HTML manually
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=15)
        r.raise_for_status()
        html = r.text
    except Exception:
        return None

    return extract_with_custom(html, url=url)


def extract_article_from_html(html: str):
    """Allows extraction from raw HTML directly."""
    return extract_with_custom(html)
