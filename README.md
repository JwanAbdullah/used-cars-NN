# Syarah Used-Car Raw Dataset (2026)

Collected for a university machine-learning course project. **Academic, non-commercial
use only.** No personal data (seller names, phone numbers, photos) was collected.

## Collection details

- **Source:** https://syarah.com (Saudi Arabia used/new car marketplace)
- **Collection date:** 2026-12-08
- **Method:** Server-rendered HTML pages that embed a JSON blob
  (`window.FULL_PAGE_DATA`) with the full car record. No API calls, no JS
  execution, no login, no CAPTCHA bypass.
- **Rate limit:** 1 request every 2-3 seconds, sequential (no parallelism), with
  an honest `User-Agent` identifying this as an academic research bot with a
  contact email.
- **Cap:** first run targeted 2,000 listings; a backfill pass (replacing
  removed bad rows, see "Known limitations") ended up collecting slightly
  more than the original cap. The user was asked and chose to keep all
  collected rows rather than truncate. Final count: **2,141 rows**. The
  script is resumable (skips `listing_id`s already in the CSV on
  subsequent runs).

## Permission check (done before any collection)

`https://syarah.com/robots.txt` disallows the human-facing `/filters` search page
and almost all query strings, but:
- Does **not** disallow individual car detail pages at `/en/cardetail/<slug>`.
- Explicitly lists and allows the sitemap files (`/sitemaps/en/*.xml`).

So this script never requests `/filters`, `/api/`, `/car-info/`, `/dealer/`, or
any other disallowed path. It only reads:
1. `https://syarah.com/sitemaps/en/cardetail.xml` (allowed, lists every car page)
2. `https://syarah.com/en/cardetail/<slug>` for each used-car listing (allowed)

Syarah's Terms & Conditions and Privacy Policy (checked at `/en/terms-landing`
and `/en/privacy-policy`) contain no clause prohibiting automated access to
public pages.

## Collection scope

- The sitemap listed 3,916 total car detail pages, of which **2,964** are used
  cars (slug contains `-used-`) and 956 are new cars (excluded -- out of scope
  for this project).
- This run collected **2,141** of the 2,964 used-car listings (see
  `data_quality_report.txt` for the exact row count and missing-value
  breakdown). The remainder were not collected in this run.

## Schema

Required columns (match `UsedCarsSA_Clean_EN.csv` exactly, same order):

`Make, Type, Year, Origin, Color, Options, Engine_Size, Fuel_Type, Gear_Type, Mileage, Region, Price, Negotiable`

Plus metadata: `listing_id, scraped_at, source_url`

Plus approved extra columns (all come from the same page request, no extra
cost), added **after** the required/metadata columns:

- `Body_Type` -- e.g. Sedan, SUV, Van
- `Interior_Color`
- `Cylinders`
- `Drivetrain_Type` -- e.g. FWD, AWD
- `Doors`, `Seats`, `Number_of_Keys`
- `Dealer_Name` -- the business/dealer name Syarah sourced the car from (not a
  personal name)
- `List_Date`, `Lot_Age_Days` -- when the listing went live and how long it's
  been listed
- `Options_Full_List` -- the full flattened feature checklist (Safety,
  Comfort, Technologies, etc.), separate from the required `Options` column
  which holds the trim-level category (e.g. "Full Option")
- `Finance_Monthly_Payment_Est`, `Finance_First_Payment`, `Finance_Last_Payment`,
  `Finance_Installment_Period_Months` -- financing figures shown on the page,
  **not** the car's cash price
- `Discount_Amount_SAR` -- discount already baked into the listed price
- `Warranty_Price`, `Warranty_VAT`, `Warranty_Price_With_VAT` -- cost of an
  optional extended warranty, separate from the car price

### Price field verification

`FULL_PAGE_DATA` contains several price-related numbers on each car's page.
Before collecting at scale, one sample listing (id 319456) was checked against
the page's own visible text:

> "...priced at 25,500 SAR including VAT. You can finance it with a monthly
> installment starting from 573 SAR."

This confirms `price.vat_price.text` ("25,500") is the main cash price a
visitor sees, and `price.finance_price` ("573") is the financing/installment
figure, not the price. `Price` in this dataset is `price.vat_price.text` --
every other price-like number is kept in its own clearly-named extra column
(see above) rather than overloading the required `Price` column.

## Bugs found and fixed during collection

Two pipeline bugs were caught and corrected before finalizing the dataset
(these are fixes to our own collection code, not changes to the source data):

1. **Character-encoding bug.** `requests` occasionally mis-detected the
   response charset, producing mojibake instead of proper UTF-8 for the
   Arabic fallback text Syarah uses when a make/model has no English
   translation. Fixed by forcing `resp.encoding = "utf-8"` in the script;
   the 76 rows affected before the fix were re-fetched and corrected.
2. **Phantom "delisted" rows.** A small number of sitemap entries point to
   listings that have since sold or been removed. Syarah 301-redirects
   these to a generic category page that still contains an empty
   `FULL_PAGE_DATA` JSON shell -- so the page loads successfully (HTTP 200)
   but is not actually a car record. The script originally saved these as
   near-blank rows. Fixed the extractor to detect this case (empty
   `postDetails`) and skip it with a logged reason instead. 88 such listings
   were encountered and logged to `scrape_errors.log` across the full
   collection; none are present in the final CSV.

## Known limitations

- **`Negotiable` is empty for every row.** Every listing sampled on Syarah
  today is the company's own fixed-price inventory (`owned_by_us: 1`) --
  there is no "negotiable" concept anywhere in the page data. This is a
  structural difference from the Kaggle dataset, which appears to be sourced
  from private-seller classified ads where negotiation applies. This column
  is kept (not dropped) to match the required schema, but every value is
  blank, as collected -- it was not fabricated or inferred.
- **No horsepower, fuel-consumption, or raw engine-spec fields** exist
  anywhere on Syarah's car pages (checked and confirmed absent).
- `Price` is the *displayed* price as shown on the page at scrape time
  (after VAT, after any already-applied discount) -- it is not a
  historical or negotiated price.
- Raw data only: no rows dropped, no values filled in, no unit conversion, no
  spelling/category normalization. The only processing applied is removing
  exact duplicate `listing_id`s and splitting fields into columns.
- See `data_quality_report.txt` for row counts, missing-value counts per
  column, and flagged unusual values (reported only, not corrected here --
  cleaning happens in a separate notebook).

## Files

- `scrape_syarah.py` -- the collection script (resumable, rate-limited,
  incremental saves every 100 records, errors logged to `scrape_errors.log`)
- `syarah_2026_raw.csv` -- the raw collected data
- `data_quality_report.txt` -- row counts / missing values / unusual-value
  report (report only, no cleaning applied)
- `scrape_errors.log` -- skipped listings and errors encountered during
  collection

## No personal data

This dataset contains only vehicle and listing attributes (make, model, year,
price, mileage, features, dealer business name, etc.). No seller names, phone
numbers, personal addresses, or photos were collected or stored.
