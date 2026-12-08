#!/usr/bin/env python3
"""
Syarah used-car scraper for a university ML course project (academic, non-commercial).

Permission notes (see README.md for the full writeup):
  - https://syarah.com/robots.txt disallows the human-facing "/filters" search page
    and most query strings, but explicitly allows the sitemap files and does NOT
    disallow individual "/en/cardetail/<slug>" pages. This script therefore never
    requests "/filters", "/api/", "/car-info/", "/dealer/", or any other disallowed
    path -- it only reads the sitemap XML and individual cardetail pages, both of
    which are allowed for generic user agents.
  - Each cardetail page is server-rendered HTML with an embedded JSON blob
    (window.FULL_PAGE_DATA) containing all fields needed -- no API calls, no
    JS execution, no login, no CAPTCHA bypass of any kind.

Usage:
    python3 scrape_syarah.py --limit 2000
    python3 scrape_syarah.py --report-only        # just (re)print the data-quality report
"""

import argparse
import csv
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE = "https://syarah.com"
SITEMAP_URL = f"{BASE}/sitemaps/en/cardetail.xml"
OUT_CSV = Path("syarah_2026_raw.csv")
ERROR_LOG = Path("scrape_errors.log")
REPORT_FILE = Path("data_quality_report.txt")

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36 "
    "SyarahAcademicResearchBot/1.0 (+meme.aladsani@gmail.com; "
    "university ML course project, non-commercial, academic use only)"
)

MIN_DELAY = 2.0
MAX_DELAY = 3.0
MAX_CONSECUTIVE_BLOCKS = 2  # stop immediately if we see this many 403/429 in a row

REQUIRED_COLUMNS = [
    "Make", "Type", "Year", "Origin", "Color", "Options", "Engine_Size",
    "Fuel_Type", "Gear_Type", "Mileage", "Region", "Price", "Negotiable",
]
META_COLUMNS = ["listing_id", "scraped_at", "source_url"]
EXTRA_COLUMNS = [
    "Body_Type", "Interior_Color", "Cylinders", "Drivetrain_Type",
    "Doors", "Seats", "Number_of_Keys", "Dealer_Name",
    "List_Date", "Lot_Age_Days", "Options_Full_List",
    "Finance_Monthly_Payment_Est", "Finance_First_Payment",
    "Finance_Last_Payment", "Finance_Installment_Period_Months",
    "Discount_Amount_SAR",
    "Warranty_Price", "Warranty_VAT", "Warranty_Price_With_VAT",
]
ALL_COLUMNS = REQUIRED_COLUMNS + META_COLUMNS + EXTRA_COLUMNS


def log_error(message):
    with ERROR_LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()}\t{message}\n")


def get_session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en"})
    return s


def fetch_used_car_slugs(session):
    """Sitemap is explicitly listed in robots.txt and not under any Disallow rule."""
    resp = session.get(SITEMAP_URL, timeout=30)
    resp.raise_for_status()
    locs = re.findall(r"<loc>([^<]+)</loc>", resp.text)
    slugs = []
    for loc in locs:
        if "-used-" not in loc:
            continue
        slug = loc.rstrip("/").rsplit("/", 1)[-1]
        slugs.append(slug)
    return slugs


def already_scraped_ids():
    if not OUT_CSV.exists():
        return set()
    ids = set()
    with OUT_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lid = row.get("listing_id")
            if lid:
                ids.add(str(lid))
    return ids


def slug_to_id(slug):
    m = re.search(r"-(\d+)$", slug)
    return m.group(1) if m else None


def extract_record(html, slug, source_url):
    idx = html.find("window.FULL_PAGE_DATA")
    if idx == -1:
        return None, "FULL_PAGE_DATA not found (sold/removed/unexpected page?)"
    start = html.find("{", idx)
    decoder = json.JSONDecoder()
    try:
        data, _ = decoder.raw_decode(html, start)
    except json.JSONDecodeError as e:
        return None, f"JSON parse error: {e}"

    pd = data.get("postDetails", {})
    if not pd or not pd.get("details"):
        # The listing was delisted/sold since the sitemap was generated; Syarah
        # 301-redirects these to a generic category page that still has an
        # (empty) FULL_PAGE_DATA shell instead of a car record.
        return None, "listing redirected/delisted (empty postDetails -- no longer a live car page)"

    d = pd.get("details", {})
    dc = d.get("details_card", {})
    g4 = pd.get("g4Data", {})
    analytics = pd.get("analytics", {})
    price_block = pd.get("price", {})
    finance_price = price_block.get("finance_price", {})
    warranty_price = d.get("warranty_price_details", {})
    options_block = pd.get("options", {})

    def node_name(key):
        return dc.get(key, {}).get("name")

    # flatten the full feature checklist (Safety / Comfort / Technologies / ...)
    feature_names = []
    for group in options_block.get("options") or []:
        for item in group.get("data") or []:
            name = item.get("name")
            if name:
                feature_names.append(name.strip())

    record = {
        "Make": node_name("make"),
        "Type": node_name("model"),
        "Year": node_name("years"),
        "Origin": node_name("car_origin"),
        "Color": node_name("exterior_color"),
        "Options": node_name("extension"),
        "Engine_Size": node_name("engine_size"),
        "Fuel_Type": node_name("fuel_types"),
        "Gear_Type": node_name("transmission_type"),
        "Mileage": dc.get("milage", {}).get("id"),
        "Region": g4.get("post_city"),
        "Price": price_block.get("vat_price", {}).get("text"),
        "Negotiable": "",  # not exposed anywhere on Syarah; see README

        "listing_id": d.get("id") or slug_to_id(slug),
        "scraped_at": datetime.now(timezone.utc).isoformat(),
        "source_url": source_url,

        "Body_Type": analytics.get("shape"),
        "Interior_Color": node_name("interior_color"),
        "Cylinders": node_name("cylinders"),
        "Drivetrain_Type": node_name("drivetrain_type"),
        "Doors": dc.get("doors", {}).get("name"),
        "Seats": dc.get("seats", {}).get("name"),
        "Number_of_Keys": dc.get("number_of_keys", {}).get("name"),
        "Dealer_Name": d.get("warranty_card", {}).get("wakeel", {}).get("name"),
        "List_Date": g4.get("list_date"),
        "Lot_Age_Days": g4.get("lot_age"),
        "Options_Full_List": "; ".join(feature_names) if feature_names else "",
        "Finance_Monthly_Payment_Est": finance_price.get("text"),
        "Finance_First_Payment": finance_price.get("first_payment"),
        "Finance_Last_Payment": finance_price.get("last_payment"),
        "Finance_Installment_Period_Months": finance_price.get("installment_period"),
        "Discount_Amount_SAR": g4.get("post_discount"),
        "Warranty_Price": warranty_price.get("price"),
        "Warranty_VAT": warranty_price.get("vat"),
        "Warranty_Price_With_VAT": warranty_price.get("priceWithVat"),
    }
    return record, None


def append_rows(rows):
    file_exists = OUT_CSV.exists()
    with OUT_CSV.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ALL_COLUMNS)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def scrape(limit):
    session = get_session()

    print("Fetching sitemap (allowed path) to enumerate used-car listings...")
    slugs = fetch_used_car_slugs(session)
    print(f"Found {len(slugs)} used-car listings in the sitemap.")

    done_ids = already_scraped_ids()
    print(f"{len(done_ids)} listings already saved in {OUT_CSV} -- will be skipped.")

    pending = [s for s in slugs if slug_to_id(s) not in done_ids]
    pending = pending[:limit]
    print(f"Collecting up to {len(pending)} new listings this run (limit={limit}).")

    buffer = []
    consecutive_blocks = 0
    collected = 0

    for i, slug in enumerate(pending, 1):
        url = f"{BASE}/en/cardetail/{slug}"
        try:
            resp = session.get(url, timeout=20)
        except requests.RequestException as e:
            log_error(f"NETWORK_ERROR\t{slug}\t{e}")
            time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))
            continue

        if resp.status_code in (403, 429):
            consecutive_blocks += 1
            log_error(f"HTTP_{resp.status_code}\t{slug}")
            print(f"WARNING: got HTTP {resp.status_code} on {slug}.")
            if consecutive_blocks >= MAX_CONSECUTIVE_BLOCKS:
                print(
                    f"\nSTOPPING: {consecutive_blocks} consecutive "
                    f"{resp.status_code} responses -- this looks like rate-limiting "
                    "or blocking, not a transient issue. Per the collection rules, "
                    "I will not retry with workarounds. Please check manually before "
                    "re-running."
                )
                if buffer:
                    append_rows(buffer)
                    collected += len(buffer)
                print(f"Saved {collected} new records before stopping.")
                return
            time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))
            continue
        else:
            consecutive_blocks = 0

        if resp.status_code != 200:
            log_error(f"HTTP_{resp.status_code}\t{slug}")
            time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))
            continue

        # Syarah always serves UTF-8; don't trust requests' charset auto-detection
        # (it occasionally mis-guesses on pages with mixed Arabic/English content,
        # producing mojibake in the Arabic fallback text for untranslated makes/models).
        resp.encoding = "utf-8"

        lowered = resp.text.lower()
        if "captcha" in lowered or "are you human" in lowered:
            print("\nSTOPPING: page content suggests a CAPTCHA/bot challenge. "
                  "Not proceeding further, per the hard rules.")
            log_error(f"CAPTCHA_SUSPECTED\t{slug}")
            if buffer:
                append_rows(buffer)
                collected += len(buffer)
            print(f"Saved {collected} new records before stopping.")
            return

        record, err = extract_record(resp.text, slug, url)
        if err:
            log_error(f"PARSE_SKIP\t{slug}\t{err}")
        else:
            buffer.append(record)

        if len(buffer) >= 100:
            append_rows(buffer)
            collected += len(buffer)
            print(f"[{i}/{len(pending)}] Saved batch -- {collected} new records so far.")
            buffer = []

        time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))

    if buffer:
        append_rows(buffer)
        collected += len(buffer)

    print(f"\nDone. Collected {collected} new records this run.")
    print(f"Total rows in {OUT_CSV}: {len(already_scraped_ids())}")


def is_blank(v):
    return v is None or str(v).strip() == ""


def write_quality_report():
    if not OUT_CSV.exists():
        print(f"{OUT_CSV} does not exist yet -- nothing to report on.")
        return

    with OUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    n = len(rows)
    lines = []
    lines.append("Syarah Used-Car Raw Data -- Data Quality Report")
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Total rows: {n}")
    lines.append("")

    lines.append("Missing values per column:")
    for col in ALL_COLUMNS:
        missing = sum(1 for r in rows if is_blank(r.get(col)))
        pct = (missing / n * 100) if n else 0
        lines.append(f"  {col}: {missing} missing ({pct:.1f}%)")
    lines.append("")

    no_price = sum(1 for r in rows if is_blank(r.get("Price")))
    lines.append(f"Listings with no price: {no_price} ({(no_price/n*100 if n else 0):.1f}%)")
    lines.append(f"Listings with no Negotiable value: {n} (100.0%) -- "
                  "field not exposed anywhere on Syarah, see README")
    lines.append("")

    def to_number(s):
        if is_blank(s):
            return None
        try:
            return float(str(s).replace(",", "").strip())
        except ValueError:
            return None

    low_price = [r for r in rows if (p := to_number(r.get("Price"))) is not None and p < 1000]
    high_mileage = [r for r in rows if (m := to_number(r.get("Mileage"))) is not None and m > 1_000_000]
    bad_year = []
    for r in rows:
        y = to_number(r.get("Year"))
        if y is not None and (y < 1980 or y > 2027):
            bad_year.append(r)

    lines.append("Unusual values (reported only, not fixed):")
    lines.append(f"  Price under 1,000 SAR: {len(low_price)} listing(s)")
    for r in low_price[:10]:
        lines.append(f"    listing_id={r.get('listing_id')} price={r.get('Price')}")
    lines.append(f"  Mileage over 1,000,000 km: {len(high_mileage)} listing(s)")
    for r in high_mileage[:10]:
        lines.append(f"    listing_id={r.get('listing_id')} mileage={r.get('Mileage')}")
    lines.append(f"  Year outside 1980-2027: {len(bad_year)} listing(s)")
    for r in bad_year[:10]:
        lines.append(f"    listing_id={r.get('listing_id')} year={r.get('Year')}")

    report_text = "\n".join(lines)
    REPORT_FILE.write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"\nReport written to {REPORT_FILE}")


def main():
    parser = argparse.ArgumentParser(description="Scrape Syarah used-car listings (raw, academic use).")
    parser.add_argument("--limit", type=int, default=2000,
                        help="Max NEW listings to collect this run (default 2000).")
    parser.add_argument("--report-only", action="store_true",
                        help="Skip scraping; just regenerate the data-quality report from the existing CSV.")
    args = parser.parse_args()

    if args.report_only:
        write_quality_report()
        return

    scrape(args.limit)
    write_quality_report()


if __name__ == "__main__":
    main()
