# backend/chatbot/rag/website_scraper.py
import requests
from bs4 import BeautifulSoup
import os
import json

FAST_SITES = [
    "https://www.nu.edu.pk",
    "https://www.nu.edu.pk/Admissions/EligibilityCriteria",
    "https://www.nu.edu.pk/Campus/Lahore",
    "https://www.nu.edu.pk/Campus/Islamabad",
    "https://www.nu.edu.pk/Admissions/TestPattern",
    "https://www.nu.edu.pk/Admissions/FAQ"
    
]

SAVE_PATH = os.path.join(os.path.dirname(__file__), "..", "docs", "website_text.json")
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)


# Convert <table> → markdown table string
def convert_table_to_markdown(table):
    headers = [th.get_text(" ", strip=True) for th in table.find_all("th")]
    rows = []

    for tr in table.find_all("tr")[1:]:
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td"])]
        if cells:
            rows.append(cells)

    if not headers:
        return ""

    md = "| " + " | ".join(headers) + " |\n"
    md += "| " + " | ".join(["---"] * len(headers)) + " |\n"
    for r in rows:
        md += "| " + " | ".join(r) + " |\n"

    return md


# Convert HTML → Markdown using BeautifulSoup
def html_to_markdown(html):
    soup = BeautifulSoup(html, "html.parser")

    # Remove noise
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()

    # Headings
    for h in soup.find_all(["h1", "h2", "h3", "h4"]):
        try:
            if h.name and len(h.name) > 1 and h.parent:
                level = int(h.name[1])
                h.insert_before("\n" + "#" * level + " " + h.get_text(strip=True) + "\n")
                h.decompose()
        except Exception:
            continue

    # Lists
    for li in soup.find_all("li"):
        try:
            if li.parent:
                li.insert_before("\n- " + li.get_text(strip=True))
                li.decompose()
        except Exception:
            continue

    # Tables
    for table in soup.find_all("table"):
        try:
            if table.parent:
                md = convert_table_to_markdown(table)
                table.insert_before("\n" + md + "\n")
                table.decompose()
        except Exception:
            continue

    # Bold text
    for b in soup.find_all(["b", "strong"]):
        try:
            if b.parent:
                text = b.get_text(strip=True)
                b.insert_before(f"**{text}**")
                b.decompose()
        except Exception:
            continue

    # Links
    for a in soup.find_all("a", href=True):
        try:
            if a.parent:
                text = a.get_text(strip=True)
                href = a.get("href", "")
                a.insert_before(f"[{text}]({href})")
                a.decompose()
        except Exception:
            continue

    return soup.get_text("\n", strip=True)


def crawl_fast_pages(max_chars_per_page=50000, retries=3, timeout=20):
    """
    Crawl FAST website pages and save them as JSON.
    - max_chars_per_page: max number of characters per page
    - retries: number of attempts for failed requests
    - timeout: seconds to wait for response
    """
    pages = []

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/129.0.0.0 Safari/537.36"
        )
    }

    session = requests.Session()
    session.headers.update(headers)

    for url in FAST_SITES:
        for attempt in range(1, retries + 1):
            try:
                r = session.get(url, timeout=timeout)
                r.raise_for_status()  # raise error for non-200 responses
                soup = BeautifulSoup(r.content, "html.parser")

                # Remove noise
                for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
                    tag.decompose()

                html = str(soup)
                markdown = html_to_markdown(html)[:max_chars_per_page]

                if markdown.strip():
                    pages.append({"url": url, "text": markdown})
                    print(f"✔ Extracted + formatted: {url}")
                else:
                    print(f"⚠️ No content extracted from: {url}")

                break  # exit retry loop if successful

            except Exception as e:
                if attempt < retries:
                    print(f"⚠️ Retry {attempt} for {url} due to error: {e}")
                else:
                    print(f"❌ Failed {url} after {retries} attempts: {e}")

    # Save JSON
    try:
        with open(SAVE_PATH, "w", encoding="utf-8") as f:
            json.dump(pages, f, ensure_ascii=False, indent=2)
        print(f"✅ Saved {len(pages)} pages → {SAVE_PATH}")
    except Exception as e:
        print(f"❌ Failed to save JSON: {e}")

    return pages
