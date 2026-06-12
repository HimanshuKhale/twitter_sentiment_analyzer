"""
x_live_scroll_to_csv.py

Live X/Twitter search scraper for classroom/research use.

What it does:
- Opens an X search page for a keyword.
- Scrolls the timeline.
- Extracts up to N loaded posts.
- Saves a CSV with:
  subject_keyword, post_text, comments, reposts, likes, views, bookmarks,
  post_url, author_handle, author_name, posted_at

Important:
- X is a dynamic website and often requires login.
- First run this in headed mode so you can log in manually.
- The script uses a persistent Playwright browser profile so the login can be reused.
- Use this only for pages/data you are allowed to access and for compliant research/classroom use.

Install:
    pip install playwright pandas beautifulsoup4
    playwright install chromium

Example:
    python x_live_scroll_to_csv.py --keyword RCB --output rcb_live_posts.csv --max-posts 100 --mode live --headed

For latest tab:
    python x_live_scroll_to_csv.py --keyword RCB --output rcb_latest_posts.csv --max-posts 100 --mode latest --headed
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote_plus

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError


ENGAGEMENT_KEYS = {
    "reply": "comments",
    "replies": "comments",
    "comment": "comments",
    "comments": "comments",
    "repost": "reposts",
    "reposts": "reposts",
    "retweet": "reposts",
    "retweets": "reposts",
    "like": "likes",
    "likes": "likes",
    "view": "views",
    "views": "views",
    "bookmark": "bookmarks",
    "bookmarks": "bookmarks",
}


def parse_number(value: str) -> int:
    """Parse numbers like 1.6K, 21K, 1.2M, 80341 into integers."""
    if value is None:
        return 0

    raw = str(value).strip().replace(",", "")
    if not raw:
        return 0

    match = re.search(r"([\d.]+)\s*([KMBkmb]?)", raw)
    if not match:
        return 0

    number = float(match.group(1))
    suffix = match.group(2).lower()

    multiplier = 1
    if suffix == "k":
        multiplier = 1_000
    elif suffix == "m":
        multiplier = 1_000_000
    elif suffix == "b":
        multiplier = 1_000_000_000

    return int(number * multiplier)


def parse_engagement_aria(label: str) -> Dict[str, int]:
    """
    Parse aria-label strings like:
    "1669 replies, 21051 reposts, 80341 likes, 939 bookmarks, 1764042 views"
    """
    result = {
        "comments": 0,
        "reposts": 0,
        "likes": 0,
        "views": 0,
        "bookmarks": 0,
    }

    if not label:
        return result

    chunks = re.split(r",|\.", label)

    for chunk in chunks:
        chunk = chunk.strip()
        match = re.search(r"([\d,.]+(?:\.\d+)?\s*[KMBkmb]?)\s+([A-Za-z]+)", chunk)
        if not match:
            continue

        number_text = match.group(1)
        metric_word = match.group(2).lower()
        metric_key = ENGAGEMENT_KEYS.get(metric_word)

        if metric_key:
            result[metric_key] = parse_number(number_text)

    return result


def clean_text(text: str) -> str:
    text = text or ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_tweet_from_article(article_html: str, subject_keyword: str) -> Optional[Dict[str, object]]:
    soup = BeautifulSoup(article_html, "html.parser")

    text_node = soup.select_one('[data-testid="tweetText"]')
    if not text_node:
        return None

    post_text = clean_text(text_node.get_text(" ", strip=True))
    if not post_text:
        return None

    # Post URL/status URL
    post_url = ""
    status_link = soup.find("a", href=re.compile(r"/status/\d+"))
    if status_link and status_link.get("href"):
        href = status_link["href"]
        post_url = href if href.startswith("http") else "https://x.com" + href

    # Author handle: usually first profile link before status link
    author_handle = ""
    author_name = ""

    user_links = soup.find_all("a", href=re.compile(r"^/[^/]+$|^https://x\.com/[^/]+$"))
    for link in user_links:
        href = link.get("href", "")
        handle = href.rstrip("/").split("/")[-1]
        if handle and handle not in ["home", "explore", "notifications", "messages", "i"]:
            author_handle = "@" + handle.lstrip("@")
            break

    # Author name from User-Name block
    user_name_node = soup.select_one('[data-testid="User-Name"]')
    if user_name_node:
        user_name_text = clean_text(user_name_node.get_text(" ", strip=True))
        # Remove handle and dates from a noisy string as best effort
        if author_handle:
            author_name = user_name_text.split(author_handle.replace("@", ""))[0].strip()
        else:
            author_name = user_name_text.strip()

    # Posted time
    posted_at = ""
    time_node = soup.find("time")
    if time_node:
        posted_at = time_node.get("datetime") or clean_text(time_node.get_text(" ", strip=True))

    # Engagement metrics
    metrics = {
        "comments": 0,
        "reposts": 0,
        "likes": 0,
        "views": 0,
        "bookmarks": 0,
    }

    group_nodes = soup.find_all(attrs={"role": "group"})
    for group in group_nodes:
        aria = group.get("aria-label", "")
        parsed = parse_engagement_aria(aria)
        for key, value in parsed.items():
            metrics[key] = max(metrics.get(key, 0), value)

    # Fallback from individual buttons if group aria-label is absent/incomplete.
    button_map = {
        "reply": "comments",
        "retweet": "reposts",
        "like": "likes",
    }

    for testid, metric_key in button_map.items():
        btn = soup.select_one(f'[data-testid="{testid}"]')
        if btn:
            aria = btn.get("aria-label", "")
            parsed = parse_engagement_aria(aria)
            if parsed.get(metric_key, 0):
                metrics[metric_key] = max(metrics[metric_key], parsed[metric_key])

    return {
        "subject_keyword": subject_keyword,
        "post_text": post_text,
        "comments": metrics["comments"],
        "reposts": metrics["reposts"],
        "likes": metrics["likes"],
        "views": metrics["views"],
        "bookmarks": metrics["bookmarks"],
        "post_url": post_url,
        "author_handle": author_handle,
        "author_name": author_name,
        "posted_at": posted_at,
    }


def build_search_url(keyword: str, mode: str) -> str:
    encoded = quote_plus(keyword)

    if mode == "latest":
        return f"https://x.com/search?q={encoded}&src=typed_query&f=live"
    if mode == "media":
        return f"https://x.com/search?q={encoded}&src=typed_query&f=media"
    if mode == "people":
        return f"https://x.com/search?q={encoded}&src=typed_query&f=user"

    return f"https://x.com/search?q={encoded}&src=typed_query"


def save_csv(rows: List[Dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "subject_keyword",
        "post_text",
        "comments",
        "reposts",
        "likes",
        "views",
        "bookmarks",
        "post_url",
        "author_handle",
        "author_name",
        "posted_at",
    ]

    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def collect_posts(
    keyword: str,
    output_path: Path,
    max_posts: int = 100,
    mode: str = "live",
    headed: bool = True,
    user_data_dir: Path = Path(".x_playwright_profile"),
    max_scrolls: int = 80,
    scroll_pause: float = 2.0,
) -> List[Dict[str, object]]:
    search_url = build_search_url(keyword, mode)
    rows_by_key: Dict[str, Dict[str, object]] = {}

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(user_data_dir),
            headless=not headed,
            viewport={"width": 1440, "height": 1100},
            args=[
                "--disable-blink-features=AutomationControlled",
                "--start-maximized",
            ],
        )

        page = context.pages[0] if context.pages else context.new_page()
        page.goto(search_url, wait_until="domcontentloaded", timeout=60_000)

        print(f"Opened: {search_url}")
        print("If X asks you to log in, complete login in the browser window.")
        print("The script will wait and then start collecting visible posts...")

        try:
            page.wait_for_selector('article[data-testid="tweet"]', timeout=60_000)
        except PlaywrightTimeoutError:
            print("No tweets found within 60 seconds.")
            print("Possible reasons: not logged in, rate limited, page not loaded, or search has no results.")
            context.close()
            return []

        stable_rounds = 0
        last_count = 0

        for scroll_number in range(1, max_scrolls + 1):
            articles = page.locator('article[data-testid="tweet"]')
            article_count = articles.count()

            for i in range(article_count):
                try:
                    html = articles.nth(i).inner_html(timeout=5_000)
                    row = extract_tweet_from_article(html, keyword)
                except Exception:
                    continue

                if not row:
                    continue

                key = row.get("post_url") or row.get("post_text", "")[:180]
                if key and key not in rows_by_key:
                    rows_by_key[str(key)] = row

            current_count = len(rows_by_key)
            print(f"Scroll {scroll_number}/{max_scrolls}: collected {current_count}/{max_posts}")

            if current_count >= max_posts:
                break

            if current_count == last_count:
                stable_rounds += 1
            else:
                stable_rounds = 0

            # Stop if many scrolls do not add anything.
            if stable_rounds >= 8:
                print("No new posts found after repeated scrolls. Stopping.")
                break

            last_count = current_count

            page.mouse.wheel(0, 1600)
            time.sleep(scroll_pause)

        rows = list(rows_by_key.values())[:max_posts]
        save_csv(rows, output_path)

        print(f"\nSaved {len(rows)} posts to: {output_path}")

        context.close()
        return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Scroll X search results and export posts to CSV.")
    parser.add_argument("--keyword", required=True, help="Search term / subject keyword, e.g. RCB")
    parser.add_argument("--output", default="x_posts.csv", help="Output CSV path")
    parser.add_argument("--max-posts", type=int, default=100, help="Maximum posts to collect")
    parser.add_argument(
        "--mode",
        choices=["top", "latest", "media", "people"],
        default="latest",
        help="Search tab/mode. latest usually gives more scrollable results.",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Run with visible browser. Recommended because X often requires login.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run headless. Works only if login/session is already available.",
    )
    parser.add_argument(
        "--profile-dir",
        default=".x_playwright_profile",
        help="Persistent browser profile directory for login/session reuse.",
    )
    parser.add_argument("--max-scrolls", type=int, default=80, help="Maximum scroll attempts")
    parser.add_argument("--scroll-pause", type=float, default=2.0, help="Seconds to wait after each scroll")

    args = parser.parse_args()

    headed = True
    if args.headless:
        headed = False
    if args.headed:
        headed = True

    collect_posts(
        keyword=args.keyword,
        output_path=Path(args.output),
        max_posts=args.max_posts,
        mode=args.mode,
        headed=headed,
        user_data_dir=Path(args.profile_dir),
        max_scrolls=args.max_scrolls,
        scroll_pause=args.scroll_pause,
    )


if __name__ == "__main__":
    main()
