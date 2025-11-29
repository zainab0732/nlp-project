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

    # Remove useless tags
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()

    # Convert headings <h1>-<h4> to markdown
    for h in soup.find_all(["h1", "h2", "h3", "h4"]):
        level = int(h.name[1])
        h.insert_before("\n" + "#" * level + " " + h.get_text(strip=True) + "\n")
        h.decompose()

    # Convert <li> → Markdown lists
    for li in soup.find_all("li"):
        li.insert_before("\n- " + li.get_text(strip=True))
        li.decompose()

    # Convert tables
    for table in soup.find_all("table"):
        md = convert_table_to_markdown(table)
        table.insert_before("\n" + md + "\n")
        table.decompose()

    # For bold tags
    for b in soup.find_all(["b", "strong"]):
        text = b.get_text(strip=True)
        b.insert_before(f"**{text}**")
        b.decompose()

    # Convert links
    for a in soup.find_all("a", href=True):
        text = a.get_text(strip=True)
        href = a["href"]
        a.insert_before(f"[{text}]({href})")
        a.decompose()

    markdown_text = soup.get_text("\n", strip=True)
    return markdown_text


def crawl_fast_pages(max_chars_per_page=50000):
    pages = []

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/129.0.0.0 Safari/537.36"
    }

    session = requests.Session()
    session.headers.update(headers)

    for url in FAST_SITES:
        try:
            r = session.get(url, timeout=10)
            if r.status_code != 200:
                print(f"⚠️ Skipped {url}: status {r.status_code}")
                continue

            soup = BeautifulSoup(r.content, "html.parser")

            # Clean noise before conversion
            for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
                tag.decompose()

            html = str(soup)

            markdown = html_to_markdown(html)[:max_chars_per_page]

            if markdown:
                pages.append({"url": url, "text": markdown})
                print(f"✔ Extracted + formatted: {url}")

        except Exception as e:
            print(f"❌ Failed {url}: {e}")
            continue

    with open(SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved {len(pages)} pages → {SAVE_PATH}")
    return pages
