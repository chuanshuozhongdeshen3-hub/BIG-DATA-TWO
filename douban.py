import os
import random
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup


BASE_URL = "https://movie.douban.com/subject/{movie_id}/comments"
PAGE_SIZE = 20  # Douban comment page size
OUTPUT_PATH = Path("data/douban_comments.csv")


def fetch_page(
    movie_id: str,
    start: int,
    cookie: Optional[str] = None,
    proxies: Optional[dict] = None,
) -> List[str]:
    """Fetch a single page of comments and return plain text list."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/123.0.0.0 Safari/537.36"
        ),
        "Referer": BASE_URL.format(movie_id=movie_id),
    }
    if cookie:
        headers["Cookie"] = cookie

    params = {
        "start": start,
        "limit": PAGE_SIZE,
        "status": "P",
        "sort": "new_score",
    }
    resp = requests.get(
        BASE_URL.format(movie_id=movie_id),
        headers=headers,
        params=params,
        timeout=10,
        proxies=proxies,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    comments = [span.get_text(strip=True) for span in soup.select("span.short")]
    return [c for c in comments if c]


def fetch_comments(
    movie_id: str,
    pages: int = 50,
    cookie: Optional[str] = None,
    proxies: Optional[dict] = None,
    delay_range: tuple = (1.0, 3.0),
) -> List[str]:
    """Fetch multiple pages and respect a friendly delay."""
    all_comments: List[str] = []
    for page in range(pages):
        start = page * PAGE_SIZE
        try:
            page_comments = fetch_page(movie_id, start, cookie=cookie, proxies=proxies)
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
    movie_id = os.getenv("DOUBAN_MOVIE_ID", "1292052")  # Default: Shawshank Redemption
    cookie = os.getenv("DOUBAN_COOKIE")  # Optional: set to bypass Douban throttling
    proxies = None  # Example: {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}

    comments = fetch_comments(movie_id=movie_id, pages=50, cookie=cookie, proxies=proxies)
    save_comments(comments, OUTPUT_PATH)


if __name__ == "__main__":
    main()
