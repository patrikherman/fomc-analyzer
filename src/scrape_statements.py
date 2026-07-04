"""
Scrape all FOMC statements from the Federal Reserve website.

The Fed organizes statements in two places:
- Current (2015+): https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
- Historical (pre-2015): https://www.federalreserve.gov/monetarypolicy/fomc_historical_year.htm

Each statement lives at a URL like:
  /newsevents/pressreleases/monetary{YYYYMMDD}a.htm

Usage:
    python src/scrape_statements.py
    
Output:
    data/fomc_statements.csv  (date, url, text, paragraphs_json)
"""

import re
import json
import time
import logging
from pathlib import Path
from datetime import datetime

import requests
import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://www.federalreserve.gov"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; FOMC-Analyzer/1.0; "
        "academic research project; +https://github.com)"
    )
}
REQUEST_DELAY = 1.5  # seconds between requests — be polite to the Fed


def get_calendar_page(year: int | None = None) -> str:
    """Fetch the FOMC calendar/historical page HTML."""
    if year and year < 2015:
        url = f"{BASE_URL}/monetarypolicy/fomc_historical_year.htm"
    else:
        url = f"{BASE_URL}/monetarypolicy/fomccalendars.htm"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.text


def extract_statement_urls_from_calendar(html: str) -> list[dict]:
    """
    Parse the FOMC calendar page and extract statement links.
    Returns list of dicts with 'date' and 'url' keys.
    """
    soup = BeautifulSoup(html, "lxml")
    statements = []

    # Find all links that point to monetary policy press releases
    for link in soup.find_all("a", href=True):
        href = link["href"]
        text = link.get_text(strip=True).lower()

        # Match statement links — they contain 'monetary' and end in 'a.htm'
        # or are PDF statements
        if "monetary" in href and ("pressreleases" in href or "monetarypolicy" in href):
            if href.endswith(".htm") or href.endswith(".html"):
                # Extract date from URL pattern like monetary20250319a.htm
                date_match = re.search(r"monetary(\d{8})", href)
                if date_match:
                    date_str = date_match.group(1)
                    full_url = href if href.startswith("http") else BASE_URL + href
                    statements.append({
                        "date": date_str,
                        "url": full_url,
                    })

    # Deduplicate by date
    seen = set()
    unique = []
    for s in statements:
        if s["date"] not in seen:
            seen.add(s["date"])
            unique.append(s)

    return sorted(unique, key=lambda x: x["date"])


def extract_historical_statement_urls() -> list[dict]:
    """
    Get statement URLs from the historical archive (pre-2015).
    The historical page links to year-specific pages.
    """
    # First get the main historical page
    resp = requests.get(
        f"{BASE_URL}/monetarypolicy/fomc_historical_year.htm",
        headers=HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")

    # Find links to individual year pages
    year_links = []
    for link in soup.find_all("a", href=True):
        href = link["href"]
        # Year pages look like /monetarypolicy/fomchistorical2014.htm
        if re.search(r"fomchistorical\d{4}", href):
            full_url = href if href.startswith("http") else BASE_URL + href
            year_links.append(full_url)

    statements = []
    for year_url in tqdm(year_links, desc="Scanning historical years"):
        time.sleep(REQUEST_DELAY)
        try:
            resp = requests.get(year_url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            page_statements = extract_statement_urls_from_calendar(resp.text)
            statements.extend(page_statements)
        except Exception as e:
            logger.warning(f"Failed to process {year_url}: {e}")

    return statements


def scrape_statement_text(url: str) -> dict:
    """
    Fetch a single FOMC statement page and extract the text.
    Returns dict with 'full_text' and 'paragraphs' (list of strings).
    """
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")

    # The statement text is typically in a div with specific classes
    # Try multiple selectors since the Fed's HTML has changed over the years
    content = None
    for selector in [
        "div.col-xs-12.col-sm-8.col-md-8",  # modern layout
        "div#content",                         # older layout
        "div.article",                         # alternative
        "td.TextNormal",                       # very old layout
    ]:
        content = soup.select_one(selector)
        if content:
            break

    if not content:
        # Fallback: grab the main content area
        content = soup.find("main") or soup.find("body")

    if not content:
        return {"full_text": "", "paragraphs": []}

    # Extract paragraphs, filtering out navigation, headers, footers
    paragraphs = []
    for p in content.find_all("p"):
        text = p.get_text(strip=True)
        # Filter out boilerplate
        if (
            len(text) > 30
            and "For release" not in text
            and "For immediate release" not in text
            and "Implementation Note" not in text
            and "Last Update" not in text
            and "Board of Governors" not in text
            and "Federal Reserve System" not in text
            and "media inquiries" not in text.lower()
        ):
            paragraphs.append(text)

    full_text = "\n\n".join(paragraphs)
    return {"full_text": full_text, "paragraphs": paragraphs}


def build_dataset() -> pd.DataFrame:
    """
    Main function: discover all statement URLs, scrape them, build a DataFrame.
    """
    logger.info("Step 1: Collecting statement URLs from current calendar...")
    calendar_html = get_calendar_page()
    current_statements = extract_statement_urls_from_calendar(calendar_html)
    logger.info(f"  Found {len(current_statements)} from current calendar")

    logger.info("Step 2: Collecting statement URLs from historical archive...")
    historical_statements = extract_historical_statement_urls()
    logger.info(f"  Found {len(historical_statements)} from historical archive")

    # Merge and deduplicate
    all_statements = {}
    for s in historical_statements + current_statements:
        all_statements[s["date"]] = s  # current overwrites historical if duplicate
    statements = sorted(all_statements.values(), key=lambda x: x["date"])
    logger.info(f"  Total unique statements: {len(statements)}")

    # Scrape each statement
    logger.info("Step 3: Scraping statement texts...")
    rows = []
    for stmt in tqdm(statements, desc="Scraping statements"):
        time.sleep(REQUEST_DELAY)
        try:
            result = scrape_statement_text(stmt["url"])
            date = datetime.strptime(stmt["date"], "%Y%m%d")
            rows.append({
                "date": date.strftime("%Y-%m-%d"),
                "date_raw": stmt["date"],
                "url": stmt["url"],
                "full_text": result["full_text"],
                "paragraphs": json.dumps(result["paragraphs"]),
                "num_paragraphs": len(result["paragraphs"]),
                "num_words": len(result["full_text"].split()),
            })
        except Exception as e:
            logger.warning(f"Failed to scrape {stmt['url']}: {e}")

    df = pd.DataFrame(rows)
    logger.info(f"  Successfully scraped {len(df)} statements")
    return df


def main():
    data_dir = Path(__file__).parent.parent / "data"
    data_dir.mkdir(exist_ok=True)
    output_path = data_dir / "fomc_statements.csv"

    if output_path.exists():
        logger.info(f"Dataset already exists at {output_path}")
        existing = pd.read_csv(output_path)
        logger.info(f"  Contains {len(existing)} statements")
        logger.info(f"  Date range: {existing['date'].min()} to {existing['date'].max()}")

        response = input("Re-scrape? This will overwrite existing data. [y/N]: ")
        if response.lower() != "y":
            logger.info("Keeping existing data.")
            return

    df = build_dataset()

    # Basic validation
    empty = df[df["num_words"] < 50]
    if len(empty) > 0:
        logger.warning(
            f"  {len(empty)} statements have fewer than 50 words — "
            f"may need manual inspection: {empty['date'].tolist()}"
        )

    df.to_csv(output_path, index=False)
    logger.info(f"Saved to {output_path}")

    # Print summary
    print("\n=== Dataset Summary ===")
    print(f"Total statements: {len(df)}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Avg words per statement: {df['num_words'].mean():.0f}")
    print(f"Min words: {df['num_words'].min()}, Max words: {df['num_words'].max()}")

    # Show a sample
    print(f"\nMost recent statement ({df.iloc[-1]['date']}):")
    print(df.iloc[-1]["full_text"][:300] + "...")


if __name__ == "__main__":
    main()
