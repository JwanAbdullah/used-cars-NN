# Used-Car Price Prediction with a Neural Network (Syarah, 2026)

Team project: predict the price of a used car in Saudi Arabia from its features,
and compare a neural network against a linear-regression baseline.

## Contents

1. [Data collection](#data-collection) — scraping Syarah (`scrape_syarah.py`, `syarah_2026_raw.csv`)
2. [Part 1 — Dataset and Preparation](#part-1--dataset-and-preparation-member-1) (`data_prep/`)
3. [Part 2 — Exploratory Analysis and Linear Regression](#part-2--exploratory-analysis-and-linear-regression-member-2) (`eda_regression/`)

---

## Data collection

Raw dataset: **Syarah Used-Car Raw Dataset (2026)**

Collected for a university machine-learning course project. **Academic, non-commercial
use only.** No personal data (seller names, phone numbers, photos) was collected.

### Collection details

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

### Permission check (done before any collection)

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

### Collection scope

- The sitemap listed 3,916 total car detail pages, of which **2,964** are used
  cars (slug contains `-used-`) and 956 are new cars (excluded -- out of scope
  for this project).
- This run collected **2,141** of the 2,964 used-car listings (see
  `data_quality_report.txt` for the exact row count and missing-value
  breakdown). The remainder were not collected in this run.

### Schema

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

### Bugs found and fixed during collection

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

### Known limitations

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

### Files

- `scrape_syarah.py` -- the collection script (resumable, rate-limited,
  incremental saves every 100 records, errors logged to `scrape_errors.log`)
- `syarah_2026_raw.csv` -- the raw collected data
- `data_quality_report.txt` -- row counts / missing values / unusual-value
  report (report only, no cleaning applied)
- `scrape_errors.log` -- skipped listings and errors encountered during
  collection

### No personal data

This dataset contains only vehicle and listing attributes (make, model, year,
price, mileage, features, dealer business name, etc.). No seller names, phone
numbers, personal addresses, or photos were collected or stored.

---

## Part 1 — Dataset and Preparation (Member 1)

Re-run everything from the repo root:

```bash
python data_prep/prepare_data.py            # uses syarah_2026_raw.csv
```

### Outputs (`data_prep/output/`)

| File | What it is |
|---|---|
| `X_train.csv`, `X_val.csv`, `X_test.csv` | Encoded + scaled feature matrices (111 features) |
| `y_train.csv`, `y_val.csv`, `y_test.csv` | Target: price in SAR (not scaled) |
| `dataset.npz` | Same arrays for `np.load`, plus `feature_names` |
| `cars_clean.csv` | Human-readable cleaned table with a `Split` column — use for EDA plots |
| `preprocessing_meta.json` | Scaler mean/std, reference levels, mappings — needed to encode a new listing for the demo |
| `cleaning_log.txt` | Every cleaning step and the clean-data checks |

Split: 70/15/15 (1,498 / 321 / 322), stratified on price quintiles, seed 42.
Scaler and Luxury_Score weights are fitted on the training set only.

```python
import numpy as np
d = np.load("data_prep/output/dataset.npz", allow_pickle=True)
X_train, y_train = d["X_train"], d["y_train"]
```

---

## Part 2 — Exploratory Analysis and Linear Regression (Member 2)

Re-run from the repo root (needs Part 1's `data_prep/output/`):

```bash
python eda_regression/eda_linear_regression.py
```

Uses Member 1's exact train / validation / test split (1,498 / 321 / 322) and the same
111 encoded, scaled features, so the linear regression is a **fair baseline** for the
neural network. All exploratory plots use the **training split only**.

### Outputs (`eda_regression/output/`)

| File | What it is |
|---|---|
| `01_price_distribution.png` | Price histogram (raw and log10) |
| `02_numeric_features_vs_price.png` | Age, mileage, engine size, luxury score vs price, with correlation r |
| `03_categorical_features_vs_price.png` | Price by body type, brand origin, drivetrain, fuel type |
| `04_price_by_make.png` | Price by the 12 most common makes |
| `05_correlation_heatmap.png` | Correlation matrix of numeric features + main equipment flags |
| `06_lr_top_coefficients.png` | Effect of numeric features and equipment flags in the linear model |
| `07_lr_actual_vs_predicted.png` | Actual vs predicted + residual plot (test set) |
| `08_lr_residuals_by_age.png` | Linear-model error by car age (test set) |
| `lr_metrics.csv` / `.json` | MAE, MSE, RMSE, R², MAPE on train / val / test |
| `lr_predictions_test.csv` | Every test car: actual price, predicted price, error |
| `lr_predictions_val.csv` | Same for the validation set |
| `lr_coefficients.csv` | All 111 coefficients |
| `lr_equation.txt` | The model equation and per-unit effects |
| `eda_summary.txt` | All printed numbers (statistics, correlations, error breakdowns) |

### Baseline metrics (for Member 4's comparison table)

| Split | MAE (SAR) | MSE | RMSE (SAR) | R² | MAPE |
|---|---|---|---|---|---|
| Train | 5,287 | 55,036,437 | 7,419 | 0.913 | 9.5% |
| Validation | 5,463 | 58,310,022 | 7,636 | 0.906 | 9.3% |
| **Test** | **6,261** | **78,937,486** | **8,885** | **0.862** | **11.2%** |

**The neural network has to beat test R² = 0.862 and MAE = 6,261 SAR.**

---

### Report section: Exploratory Analysis and Linear Regression

#### 1. Price distribution

Prices in the training set range from **25,500 to 118,000 SAR**, with a mean of
**59,406 SAR** and a median of **53,000 SAR** (standard deviation 25,109 SAR). The
distribution is **right-skewed** (skewness 0.72): most cars cost 30,000–60,000 SAR,
with a thinner tail of expensive cars. Taking the logarithm of price removes most of
the skew (skewness 0.18). The price range is narrower than a general used-car market
because Syarah lists only its own inspected, fairly recent inventory (Figure 1).

#### 2. How features relate to price

Correlation with price on the training set (Figure 5):

| Feature | Correlation r | Reading |
|---|---|---|
| Engine size | **+0.64** | Strongest single predictor: bigger engines mean bigger, pricier cars |
| Has power seats | +0.47 | Power seats mark higher trims |
| Seats | +0.36 | 7-seat SUVs and vans cost more |
| Luxury score | +0.35 | More equipment, higher price |
| Has sunroof | +0.31 | Another higher-trim marker |
| Mileage | **−0.27** | More kilometres, lower price |
| Cylinders | +0.26 | Overlaps heavily with engine size (r = 0.70 between them) |
| Car age | **−0.02** | Almost no relationship on its own (explained below) |

By category (Figures 3–4, training-set medians):
- **Body type:** crossovers (71,500 SAR) and SUVs (67,000) cost most; pickups (41,100)
  and sedans (46,100) least.
- **Drivetrain:** AWD (95,500) and 4WD (81,500) are far above FWD (49,000).
- **Brand origin:** American brands are the most expensive (93,200), Chinese brands
  the cheapest (40,600).
- **Fuel:** hybrids (95,550) are the most expensive, diesel (41,200) the cheapest,
  because diesels here are mostly work pickups and vans.
- **Make:** Ford (99,250) and Mazda (80,500) sit well above Suzuki (31,900) and
  Renault (33,000).

**Why car age shows no correlation.** Older cars in this inventory tend to be larger
models: age correlates +0.34 with engine size. So when we look at age alone, the
loss of value from ageing is hidden by the fact that older listings are bigger cars.
Once the regression holds the other features fixed, age has a clear effect of about
**−3,400 SAR per year** (section 3). This is a good example of a **confounding
variable**.

**Signs of non-linearity.** Median price by age is not a straight line (76,500 SAR at
age 0, about 50,000 SAR at ages 2–3, then higher again for older, larger cars), the
engine-size plot rises steeply up to about 2.5 L and then flattens, and the
equipment flags are strongly related to each other (e.g. sunroof and panorama roof,
r = 0.74). A straight-line model cannot fully capture these patterns, which is the
motivation for testing a neural network with hidden layers.

#### 3. Linear regression model

We fitted ordinary least squares on the 1,498 training cars using all 111 features:

$$\hat{y} = b_0 + \sum_{j=1}^{111} b_j x_j$$

where numeric features are standardized (z-scores) and categorical features are
one-hot encoded (0/1). The coefficients minimise the mean squared error on the
training set. The full equation is in `lr_equation.txt`.

Effects in real units, holding all other features fixed:

| Feature | Effect on price |
|---|---|
| Car age | **−3,398 SAR per year** |
| Mileage | **−919 SAR per 10,000 km** |
| Engine size | **+6,968 SAR per extra 0.5 L** |
| Seats | +2,886 SAR per extra seat |
| Has power seats | +8,342 SAR |
| Has ADAS (driver assistance) | +4,317 SAR |
| Has sunroof | +3,309 SAR |

Two cautions when reading coefficients:
- **Cylinders gets a negative coefficient** (−9,225 SAR per 2 cylinders) even though
  its correlation with price is positive. Cylinders and engine size carry almost the
  same information (r = 0.70), so the model splits their effect in an unstable way
  (**multicollinearity**). The pair should be read together, not separately.
- The make and brand-origin dummies are **linearly dependent** (every kept make has
  one origin), so their individual coefficients and the intercept are not unique.
  This does not affect the predictions.

#### 4. Baseline results

| Split | MAE (SAR) | MSE | RMSE (SAR) | R² |
|---|---|---|---|---|
| Train | 5,287 | 55,036,437 | 7,419 | 0.913 |
| Validation | 5,463 | 58,310,022 | 7,636 | 0.906 |
| **Test** | **6,261** | **78,937,486** | **8,885** | **0.862** |

On unseen test cars, the linear model explains **86% of the variation in price** and
is off by **6,261 SAR on average (about 11%)**. The drop from train (0.913) to test
(0.862) is small, so the model is not badly overfitting, although 111 features for
1,498 cars leaves some room for it.

Where the linear model struggles (Figures 7–8):
- **Errors grow with price.** Mean absolute error is about 4,900 SAR for cars under
  50,000 SAR but about 11,500 SAR for cars over 100,000 SAR (the residual plot fans out).
- **Rare models are the worst cases.** The largest error is an Infiniti QX70 2018,
  predicted at 103,000 SAR but listed at 49,700 SAR. Rare makes are grouped as "Other",
  so the model cannot learn their specific prices.
- **Older cars (5+ years)** have larger errors, because there are few of them.

#### 5. Summary

Engine size, equipment level, seats and mileage are the clearest price drivers, and
car age matters once the other features are held fixed. The linear regression is a
**strong baseline (test R² = 0.862, MAE = 6,261 SAR)**. The non-linear patterns and
the larger errors on expensive and rare cars are where a neural network could improve.
