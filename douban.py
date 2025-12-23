import os
import random
import re
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup


BASE_URL = "https://movie.douban.com/subject/{movie_id}/reviews"
REVIEW_URL = "https://movie.douban.com/review/{review_id}/"
REVIEW_API_URL = "https://movie.douban.com/j/review/{review_id}/full"
PAGE_SIZE = 20  # 20 reviews per page
OUTPUT_PATH = Path("data/douban_comments.csv")


def build_headers(cookie: Optional[str]) -> dict:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/123.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    }
    if cookie:
        headers["Cookie"] = cookie
    return headers


def clean_snippet(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"\(\s*展开\s*\)$", "", text)
    text = re.sub(r"(展开|收起)$", "", text).strip()
    return text


def extract_review_id(item: BeautifulSoup) -> str:
    rid = item.get("data-rid") or item.get("id") or ""
    if rid and rid.isdigit():
        return rid
    link = item.select_one("a.title-link") or item.select_one("h2 a")
    if link and link.get("href"):
        m = re.search(r"/review/(\\d+)/", link["href"])
        if m:
            return m.group(1)
    return ""


def parse_hidden_full(soup: BeautifulSoup, rid: str) -> Optional[str]:
    if not rid:
        return None
    node = soup.find(id=f"review_{rid}_full") or soup.find("div", class_="hidden")
    if node:
        return node.get_text(" ", strip=True)
    return None


def fetch_full_review(
    session: requests.Session,
    review_id: str,
    cookie: Optional[str] = None,
    proxies: Optional[dict] = None,
    debug: bool = False,
) -> Optional[str]:
    """Fetch full content of a single review."""
    url = REVIEW_URL.format(review_id=review_id)
    headers = build_headers(cookie)
    headers["Referer"] = url
    text: Optional[str] = None

    try:
        resp = session.get(url, headers=headers, timeout=10, proxies=proxies)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        node = soup.select_one("div.review-content") or soup.select_one(
            "div.review-content.clearfix"
        )
        if node:
            text = node.get_text(" ", strip=True)
    except Exception as exc:
        if debug:
            status = getattr(locals().get("resp", None), "status_code", "n/a")
            print(f"[debug] html full fetch failed for {review_id}: {exc} (status={status})")

    if text:
        return text

    # Fallback: AJAX endpoint triggered by “展开” button
    api_url = REVIEW_API_URL.format(review_id=review_id)
    api_headers = build_headers(cookie)
    api_headers["Referer"] = url
    api_headers["X-Requested-With"] = "XMLHttpRequest"
    api_headers["Accept"] = "application/json, text/plain, */*"
    try:
        resp = session.get(api_url, headers=api_headers, timeout=10, proxies=proxies)
        resp.raise_for_status()
        data = resp.json()
        html = data.get("html") or data.get("body") or ""
        if html:
            soup = BeautifulSoup(html, "lxml")
            text = soup.get_text(" ", strip=True)
        elif debug:
            print(f"[debug] api full fetch empty html for {review_id}: keys={list(data.keys())}")
    except Exception as exc:
        if debug:
            status = getattr(locals().get("resp", None), "status_code", "n/a")
            snippet = ""
            try:
                snippet = resp.text[:120]
            except Exception:
                pass
            print(f"[debug] api full fetch failed for {review_id}: {exc} (status={status}) {snippet}")

    return text


def fetch_page(
    session: requests.Session,
    movie_id: str,
    start: int,
    cookie: Optional[str] = None,
    proxies: Optional[dict] = None,
    fetch_full: bool = True,
    inner_delay: tuple = (0.2, 0.6),
) -> List[str]:
    """Fetch one page of reviews; optionally expand each item."""
    url = BASE_URL.format(movie_id=movie_id)
    headers = build_headers(cookie)
    headers["Referer"] = url

    params = {
        "sort": "hotest",
        "start": start,
    }
    resp = session.get(
        url,
        headers=headers,
        params=params,
        timeout=10,
        proxies=proxies,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")

    items = soup.select("div.review-item")
    comments: List[str] = []

    for item in items:
        short_node = item.select_one(".short-content")
        short_text = clean_snippet(short_node.get_text(" ", strip=True)) if short_node else ""

        review_id = extract_review_id(item)
        full_text: Optional[str] = parse_hidden_full(soup, review_id)
        if fetch_full and not full_text and review_id:
            full_text = fetch_full_review(
                session,
                review_id,
                cookie=cookie,
                proxies=proxies,
                debug=bool(os.getenv("DOUBAN_DEBUG")),
            )
            time.sleep(random.uniform(*inner_delay))

        text = full_text or short_text
        if fetch_full and not full_text and os.getenv("DOUBAN_DEBUG"):
            print(f"[debug] no full text, fallback to short. review_id={review_id!r} short_len={len(short_text)}")
        if text:
            comments.append(text)
    return comments


def fetch_comments(
    movie_id: str,
    pages: int = 50,
    cookie: Optional[str] = None,
    proxies: Optional[dict] = None,
    delay_range: tuple = (1.0, 3.0),
    fetch_full: bool = True,
) -> List[str]:
    """Fetch multiple pages of reviews."""
    all_comments: List[str] = []
    session = requests.Session()

    for page in range(pages):
        start = page * PAGE_SIZE
        try:
            page_comments = fetch_page(
                session,
                movie_id,
                start,
                cookie=cookie,
                proxies=proxies,
                fetch_full=fetch_full,
            )
            all_comments.extend(page_comments)
            print(f"Page {page + 1}/{pages}: collected {len(page_comments)} comments")
        except Exception as exc:  # noqa: BLE001
            print(f"Page {page + 1} failed: {exc}")
        time.sleep(random.uniform(*delay_range))
    return all_comments


def save_comments(comments: List[str], output_path: Path = OUTPUT_PATH) -> None:
    """Save comments to CSV, dropping duplicates and empties."""
    df = pd.DataFrame({"comment": comments})
    df["comment"] = df["comment"].astype(str).str.strip()
    df = df[df["comment"].ne("")].drop_duplicates()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} unique comments to {output_path}")


def main() -> None:
    movie_id = os.getenv("DOUBAN_MOVIE_ID", "1292402")  # Default: LOTR: Return of the King
    cookie = os.getenv("DOUBAN_COOKIE")
    proxies = None  # Example: {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}
    fetch_full = os.getenv("DOUBAN_FETCH_FULL", "1") != "0"

    comments = fetch_comments(
        movie_id=movie_id,
        pages=50,
        cookie=cookie,
        proxies=proxies,
        fetch_full=fetch_full,
    )
    save_comments(comments, OUTPUT_PATH)


if __name__ == "__main__":
    main()
