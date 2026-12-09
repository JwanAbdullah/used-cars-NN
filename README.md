# Used-Car Price Prediction with a Neural Network (Syarah, 2026)

Team project: predict the price of a used car in Saudi Arabia from its features,
and compare a neural network against a linear-regression baseline.

## Contents

1. [Data collection](#data-collection) — scraping Syarah (`scrape_syarah.py`, `syarah_2026_raw.csv`)
2. [Part 1 — Dataset and Preparation](#part-1--dataset-and-preparation-member-1) (`data_prep/`)
3. [Part 2 — Exploratory Analysis and Linear Regression](#part-2--exploratory-analysis-and-linear-regression-member-2) (`eda_regression/`)
4. [Part 3 — Neural Network and Backpropagation](#part-3--neural-network-and-backpropagation-member-3) (`neural_network/`)
5. [Part 4 — Tuning and Evaluation](#part-4--tuning-and-evaluation-member-4) (`tuning_evaluation/`)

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


---

## Part 3 — Neural Network and Backpropagation (Member 3)

The neural network uses the same 111 encoded and scaled features, train/validation/test
split, and target variable as the linear-regression baseline. The eight original features
shown in the exploratory graphs were selected for interpretability; they were not the only
features used by the regression or neural-network models.

### Run the model

From the repository root:

```bash
python neural_network/neural_network.py
```

The implementation uses NumPy so the forward pass, loss, backpropagation, and parameter
updates are visible rather than hidden inside a machine-learning library.

### Neural-network architecture

```text
111 input features → 64 ReLU neurons → 32 ReLU neurons → 1 linear output
```

The input layer contains the 111 features produced by Part 1. The hidden layers use the
rectified linear unit (ReLU):

$$
\operatorname{ReLU}(z)=\max(0,z)
$$

The output layer is linear because the target is a continuous price in SAR. A sigmoid
activation is not appropriate because it restricts the output to values between 0 and 1.

### Target scaling

The input features are already scaled by Part 1. The target price is standardized using
the training-set mean and standard deviation only:

$$
y_{\text{scaled}}
=
\frac{y-\mu_{\text{train}}}
{\sigma_{\text{train}}}
$$

Predictions are converted back to SAR before calculating the final evaluation metrics.
This keeps the neural-network updates numerically stable and prevents validation or test
information from entering preprocessing.

### Loss function

The network minimizes mean squared error (MSE):

$$
L(\theta)
=
\frac{1}{m}
\sum_{i=1}^{m}
\left(\hat{y}_i-y_i\right)^2
$$

Here, $\theta$ represents all weights and biases, $y_i$ is the actual price, and
$\hat{y}_i$ is the predicted price.

### Training and backpropagation

For each mini-batch, the code:

1. Performs a forward pass through the two hidden layers and output layer.
2. Calculates the MSE loss.
3. Uses `NeuralNetwork.backward()` to apply the chain rule and calculate the gradients
   of the loss with respect to every weight and bias.
4. Uses ADAM to update the parameters in the negative-gradient direction.

The update follows the gradient-descent principle:

$$
\theta_{k+1}
=
\theta_k
-
\eta\nabla L(\theta_k)
$$

where the learning rate is $\eta=0.001$. The model uses mini-batches of 64 cars and
allows up to 500 epochs.

### Validation and early stopping

The validation set is used to select the best point during training. Training stopped at
epoch 72 because the validation loss had not improved for the patience period. The model
restored the parameters from **epoch 32**, which had the lowest validation loss.

The continued decrease in training loss after epoch 32 while validation loss remained
almost constant indicates mild overfitting. The test set was kept separate for the final
evaluation.

### Neural-network results

| Split | MAE (SAR) | MSE | RMSE (SAR) | R² | MAPE |
|---|---:|---:|---:|---:|---:|
| Train | 2,499 | 11,769,063 | 3,430 | 0.982 | 4.5% |
| Validation | 4,694 | 54,205,845 | 7,362 | 0.913 | 7.7% |
| **Test** | **5,316** | **68,509,873** | **8,277** | **0.880** | **9.3%** |

On unseen test cars, the neural network's predictions are off by approximately **5,316 SAR
on average**. The test $R^2$ of **0.880** means that the model explains approximately
88% of the variation in the test-set prices.

### Comparison with the linear-regression baseline

Both models use the same 111 processed features, so this is a model comparison rather
than a feature-count comparison:

| Model | Test MAE (SAR) | Test RMSE (SAR) | Test R² |
|---|---:|---:|---:|
| Linear regression | 6,261 | 8,885 | 0.862 |
| Neural network | **5,316** | **8,277** | **0.880** |

The neural network improves the test MAE by approximately **945 SAR** and increases the
test $R^2$$ by **0.018**. Therefore, it performs slightly better than the linear baseline
on this dataset. This does not prove that a neural network is the best possible model;
tree-based models could be tested in a future extension.

### Outputs (`neural_network/output/`)

| File | What it is |
|---|---|
| `nn_metrics.json` | Train, validation, and test MAE, MSE, RMSE, R², and MAPE |
| `nn_predictions_test.csv` | Actual price, predicted price, error, and absolute error for every test car |
| `training_history.csv` | Training and validation loss for each epoch |
| `training_validation_loss.png` | Loss curves and best epoch marker |
| `nn_actual_vs_predicted.png` | Test-set actual-versus-predicted price plot |
| `nn_residuals.png` | Test-set residual plot |

### Interpretation of the diagnostic plots

- The actual-versus-predicted points mostly follow the perfect-prediction line, showing a
  strong relationship between predicted and actual prices.
- The residuals are generally centered around zero, indicating no large overall bias.
- The residual spread becomes larger for more expensive cars, and several outliers have
  relatively large errors. This explains why RMSE is higher than MAE.

---

## Part 4 — Tuning and Evaluation (Member 4)

The full report with all tables and graphs is in `tuning_evaluation/Member4_Report.html`
(open it in a browser). Copy-ready report text is in `tuning_evaluation/Report_Section.txt`.

### Run

From the repository root (needs `numpy` and `pandas`, no network access):

```bash
python tuning_evaluation/run_evaluation.py   # 9 tuning runs + final evaluation
python tuning_evaluation/build_report.py     # rebuilds Member4_Report.html
```

Part 4 reuses Part 1's prepared data and Part 3's network **unchanged**. Copies are kept in
`tuning_evaluation/inputs/` and `tuning_evaluation/member3_network.py` so the folder runs
on its own.

### Hyperparameter search

Nine configurations: hidden-layer widths (32, 16), (64, 32), (128, 64) × learning rates
0.0001, 0.001, 0.01. Every run used seed 42, batch size 64, Adam, MSE loss on the
standardized target, up to 500 epochs, and early stopping with patience 40.
**The configuration was selected by validation error only**; the test set was used once,
after the selection.

| Hidden layers | Learning rate | Best epoch | Epochs run | Validation RMSE (SAR) |
|---|---:|---:|---:|---:|
| **64, 32** | **0.01** | **108** | **148** | **6,463** |
| 32, 16 | 0.0001 | 365 | 405 | 6,751 |
| 32, 16 | 0.001 | 39 | 79 | 6,754 |
| 32, 16 | 0.01 | 11 | 51 | 6,777 |
| 128, 64 | 0.01 | 26 | 66 | 6,962 |
| 128, 64 | 0.001 | 32 | 72 | 7,044 |
| 128, 64 | 0.0001 | 130 | 170 | 7,134 |
| 64, 32 | 0.001 | 32 | 72 | 7,362 |
| 64, 32 | 0.0001 | 262 | 302 | 7,407 |

**Selected model:** `111 → 64 ReLU → 32 ReLU → 1 linear`, learning rate 0.01. Training
stopped at epoch 148 and the best checkpoint (epoch 108) was restored: validation RMSE
6,463 SAR instead of 6,582 SAR at the last epoch. No dropout or L2 penalty was added.

### Final evaluation

| Model | Split | MAE (SAR) | MSE | RMSE (SAR) | R² | MAPE |
|---|---|---:|---:|---:|---:|---:|
| Neural network (tuned) | Train | 1,398 | 3,623,576 | 1,904 | 0.994 | 2.8% |
| Neural network (tuned) | Validation | 4,306 | 41,776,500 | 6,463 | 0.933 | 7.0% |
| **Neural network (tuned)** | **Test** | **5,546** | **71,965,953** | **8,483** | **0.874** | **9.5%** |
| Linear regression | Train | 5,287 | 55,036,437 | 7,419 | 0.913 | 9.5% |
| Linear regression | Validation | 5,463 | 58,310,022 | 7,636 | 0.906 | 9.3% |
| **Linear regression** | **Test** | **6,261** | **78,937,486** | **8,885** | **0.862** | **11.2%** |

On the 322 test cars, the tuned neural network reduces RMSE by **4.5%** compared with
linear regression (8,483 vs 8,885 SAR) and raises R² from 0.862 to 0.874. The linear
baseline was refitted in Part 4 and matches Part 2's numbers exactly.

**Part 3 vs Part 4.** Part 3's setup (64, 32 with learning rate 0.001) is one of the nine
runs above and gives the same validation RMSE (7,362 SAR). The tuned model has a lower
validation RMSE (6,463 SAR) but a slightly higher test RMSE (8,483 vs 8,277 SAR) than the
Part 3 run. The two are separate experiments; Part 4's choice was made on validation
data only.

### Limitations

- One seed and one validation split; repeated seeds or cross-validation would make the
  comparison more robust.
- Preprocessing was inherited unchanged from Part 1; its category grouping uses the full
  dataset and should be fitted on the training set only in a strict end-to-end evaluation.
- The saved weights expect Part 1's exact 111-feature order.

### Outputs (`tuning_evaluation/`)

| File | What it is |
|---|---|
| `Member4_Report.html` | Full report: tuning, final evaluation, comparison tables and graphs |
| `Report_Section.txt` | Copy-ready report text |
| `README.txt` | Reproduction notes |
| `run_evaluation.py` | Runs the 9 configurations, selects on validation, evaluates the neural network and linear regression |
| `build_report.py` | Builds `Member4_Report.html` from `results/` |
| `member3_network.py` | Copy of Part 3's `neural_network.py` (unchanged) |
| `inputs/` | Copies of Part 1's `dataset.npz` and `preprocessing_meta.json`, and Part 2's `lr_metrics.json` |
| `results/tuning_results.csv` | All 9 runs ranked by validation RMSE |
| `results/<run>_history.csv` | Training and validation loss per epoch for each run |
| `results/selected_hyperparameters.json` | Selected configuration and early-stopping details |
| `results/metrics.json`, `results/model_comparison.csv` | MAE, MSE, RMSE, R², MAPE for both models on every split |
| `results/train_predictions.csv`, `val_predictions.csv`, `test_predictions.csv` | Actual price, both models' predictions and errors for every car |
| `results/training_history.csv` | Loss curves of the selected run |
| `results/training_validation_loss.svg`, `actual_vs_predicted.svg`, `residuals.svg` | Figures |
| `results/selected_model.npz`, `results/linear_model.npz` | Fitted weights |
| `results/run_manifest.json` | Dataset hash, Python and library versions, split sizes |
