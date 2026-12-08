"""
Member 1 — Dataset and Preparation
"My first car: deal or rip-off?"  (Syarah used cars, scraped 2026-12-08)

Run from the repo root:  python data_prep/prepare_data.py
(optional arg: path to a different raw CSV)
Writes everything to data_prep/output/

Pipeline order matters:
  1. clean + translate (row-wise, no statistics -> safe before the split)
  2. feature engineering that uses no target and no fitted statistics
  3. split 70/15/15 (stratified on price bands)
  4. anything FITTED (rarity weights, scaler) is fitted on TRAIN ONLY
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "syarah_2026_raw.csv"
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
SEED = 42
REFERENCE_YEAR = 2026        # data scraped Dec 2026
MIN_CARS_PER_CATEGORY = 15   # see report: keeps 39 models / 71% of cars, ~10+ cars each in train

ARABIC = re.compile(r"[؀-ۿ]")
log = []                     # cleaning log -> output/cleaning_log.txt


def note(msg):
    print(msg)
    log.append(msg)


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
df = pd.read_csv(RAW)
note(f"Loaded {len(df)} rows x {df.shape[1]} columns from {RAW.name}")

# strip stray whitespace everywhere ("Yaris ", "Grey ", "Dongfeng ")
for c in df.select_dtypes(include=["object", "string"]):
    df[c] = df[c].str.strip()

df["Price"] = pd.to_numeric(df["Price"].str.replace(",", ""), errors="raise")

# ---------------------------------------------------------------------------
# 2. Fix Arabic Make / Model using the English URL slug
#    https://syarah.com/en/cardetail/suzuki-dzire-used-315994  ->  suzuki-dzire
# ---------------------------------------------------------------------------
df["slug"] = df["source_url"].str.extract(r"cardetail/(.+)-used-\d+$", expand=False)
assert df["slug"].notna().all(), "every listing should have a slug"

english_makes = sorted(df.loc[~df["Make"].str.contains(ARABIC), "Make"].unique(),
                       key=len, reverse=True)           # longest first: "Land Rover" before "Land"
make_keys = {m.lower().replace(" ", "-"): m for m in english_makes}


def make_from_slug(slug):
    for key, make in make_keys.items():
        if slug.startswith(key + "-"):
            return make, slug[len(key) + 1:]
    raise ValueError(f"no English make matches slug {slug!r}")


n_ar_make = df["Make"].str.contains(ARABIC).sum()
n_ar_type = df["Type"].str.contains(ARABIC).sum()
df[["Make", "Model_Key"]] = df["slug"].apply(lambda s: pd.Series(make_from_slug(s)))
# Model = "make-model" key from the URL: one spelling per model (fixes "Xtrail"/"X-Trail", Arabic names, trailing spaces)
df["Model"] = df["slug"]
note(f"Make: fixed {n_ar_make} Arabic values; Model: fixed {n_ar_type} Arabic values (both taken from the English URL slug)")

# ---------------------------------------------------------------------------
# 3. Brand_Origin  (Maryam's idea) — broad regions
#    NB: the raw "Origin" column is the IMPORT SPEC (Saudi/GCC/Other), not brand country.
# ---------------------------------------------------------------------------
BRAND_ORIGIN = {
    "Japanese": ["Toyota", "Nissan", "Mazda", "Mitsubishi", "Honda", "Suzuki", "Isuzu", "Lexus", "Infiniti"],
    "Korean":   ["Hyundai", "Kia"],
    "Chinese":  ["Geely", "FAW", "Changan", "MG", "GAC", "Chery", "Haval", "Jetour", "JMC", "BAIC", "BYD",
                 "FOTON", "JAC", "Dongfeng", "Hongqi", "Jaecoo", "Lynk and Co", "Maxus"],
    "American": ["Ford", "Chevrolet", "GMC", "Dodge", "Jeep", "Chrysler", "Cadillac"],
    "European": ["Volkswagen", "Renault", "Peugeot", "BMW", "Fiat", "Mini", "Audi", "Mercedes", "Land Rover"],
    # anything else (Ashok Leyland - India, CMC - Taiwan, Victory) -> "Other"
}
brand_to_origin = {b: o for o, brands in BRAND_ORIGIN.items() for b in brands}
df["Brand_Origin"] = df["Make"].map(brand_to_origin).fillna("Other")
note("Brand_Origin counts: " + df["Brand_Origin"].value_counts().to_dict().__str__())
note("  makes mapped to Other: " + str(sorted(df.loc[df.Brand_Origin == "Other", "Make"].unique())))

# ---------------------------------------------------------------------------
# 4. Exterior colour: translate Arabic + collapse 42 shades into 7 groups
# ---------------------------------------------------------------------------
COLOR_GROUPS = {
    "White":            ["white", "أبيض"],
    "Black":            ["black", "أسود"],
    "Grey_Silver":      ["grey", "gray", "silver", "leaden", "رمادي", "فضي", "رصاصي"],
    "Blue":             ["blue", "ازرق", "أزرق", "petrol"],
    "Red":              ["red", "burgundy", "أحمر"],
    "Brown_Beige_Gold": ["brown", "beige", "gold", "bronze", "بني", "بيج", "ذهبي"],
}


def color_group(c):
    c = str(c).lower()
    for group, words in COLOR_GROUPS.items():
        if any(w in c for w in words):
            return group
    return "Other"


df["Color_Group"] = df["Color"].map(color_group)
note("Color: 42 raw spellings -> " + str(df["Color_Group"].value_counts().to_dict()))

# ---------------------------------------------------------------------------
# 5. Small, safe tidy-ups of clean English categoricals
# ---------------------------------------------------------------------------
df["Drivetrain"] = df["Drivetrain_Type"].replace({"Double (4x4)": "4WD"})       # same thing, two labels
df["Body_Type"] = df["Body_Type"].replace({"Truck": "Pickup", "Sport": "Other"})  # 1 and 5 cars
df["Cylinders"] = df["Cylinders"].str.extract(r"(\d+)", expand=False).astype(int)
df["Car_Age"] = (REFERENCE_YEAR - df["Year"]).clip(lower=0)                      # 2027 model-year -> 0

# ---------------------------------------------------------------------------
# 6. Options_Full_List -> premium-feature flags
#    97 distinct features; basics (ABS, radio, airbags) are on ~100% of cars and carry no signal.
# ---------------------------------------------------------------------------
df["features"] = df["Options_Full_List"].fillna("").str.split(";").map(
    lambda l: {x.strip() for x in l if x.strip()})

PREMIUM_FLAGS = {          # flag column  : any of these features switches it on
    "Has_Sunroof":        {"Sunroof", "Panorama Sunroof"},
    "Has_Panorama":       {"Panorama Sunroof"},
    "Has_Leather":        {"Leather Seats", "Leather & fabric seats"},
    "Has_Power_Seats":    {"Power seats"},
    "Has_Seat_Heat_Cool": {"Seats Heating", "Seats Cooling", "seat heating / cooling"},
    "Has_Memory_Seats":   {"Memory Seats"},
    "Has_Camera_360":     {"Camera 360"},
    "Has_Auto_AC":        {"A/C Auto", "A/C Touch"},
    "Has_Keyless":        {"Keyless Entry System"},
    "Has_Navigation":     {"Navigation System"},
    "Has_LED_Lamps":      {"LED Lamps", "Daytime Running Lights"},
    "Has_ADAS":           {"Lane Departure Warning System", "Blind Spot Information",
                           "Forward Collision Warning", "Automatic Emergency Brake", "Radar"},
    "Has_Smartphone":     {"Apple Car Play", "Android Auto", "Wireless Charging", "Phone Mirroring"},
    "Has_Paddle_Shift":   {"Paddle shift"},
}
for col, feats in PREMIUM_FLAGS.items():
    df[col] = df["features"].map(lambda s: int(bool(s & feats)))
note("Premium flags (cars with flag=1): " + str({c: int(df[c].sum()) for c in PREMIUM_FLAGS}))

# ---------------------------------------------------------------------------
# 7. Split 70 / 15 / 15, stratified on price quintiles
#    (so the expensive end isn't accidentally all in one set)
# ---------------------------------------------------------------------------
bands = pd.qcut(df["Price"], 5, labels=False)
idx_train, idx_tmp = train_test_split(df.index, test_size=0.30, random_state=SEED, stratify=bands)
idx_val, idx_test = train_test_split(idx_tmp, test_size=0.50, random_state=SEED, stratify=bands[idx_tmp])
df["Split"] = "train"
df.loc[idx_val, "Split"] = "val"
df.loc[idx_test, "Split"] = "test"
note(f"Split: {df.Split.value_counts().to_dict()}")


# ---------------------------------------------------------------------------
# 8. Luxury score  — fitted on TRAIN only
# ---------------------------------------------------------------------------
def luxury_score(features: set, train_freq: dict) -> float:
    """
    One number: how premium is this car's equipment?

    train_freq[f] = fraction of TRAINING cars that have feature f (0..1), for all 97 features.

    ── YOUR TURN (Maryam) ─────────────────────────────────────────────────
    Default below = "rarity weighting": each feature is worth -log(freq), so ABS
    (on ~100% of cars) adds ~0 and Camera 360 (~7%) adds ~2.7. Fully data-driven.

    Alternative: hand-pick weights from what YOU think buyers pay for, e.g.
        WEIGHTS = {"Panorama Sunroof": 3, "Camera 360": 2, "Leather Seats": 2, ...}
        return sum(WEIGHTS.get(f, 0) for f in features)

    !! Trap: if the score is a weighted sum of ONLY the 14 Has_* flags, it's an exact
       linear combination of them -> perfect multicollinearity in Member 2's linear
       regression. Scoring over ALL 97 features (like the default) avoids that.
    ────────────────────────────────────────────────────────────────────────
    """
    return float(sum(-np.log(train_freq.get(f, 1.0)) for f in features))


train_feats = df.loc[df.Split == "train", "features"]
all_feats = {f for s in df["features"] for f in s}
train_freq = {f: max(train_feats.map(lambda s: f in s).mean(), 1 / len(train_feats)) for f in all_feats}
df["Luxury_Score"] = df["features"].map(lambda s: luxury_score(s, train_freq))

# ---------------------------------------------------------------------------
# 9. Rare-category grouping for Make & Model (vocabulary only, no target -> no leakage)
# ---------------------------------------------------------------------------
for col in ["Make", "Model"]:
    counts = df[col].value_counts()
    keep = counts[counts >= MIN_CARS_PER_CATEGORY].index
    df[col + "_Grp"] = df[col].where(df[col].isin(keep), "Other")
    note(f"{col}: {df[col].nunique()} values -> kept {len(keep)} with >= {MIN_CARS_PER_CATEGORY} cars "
         f"({df[col].isin(keep).mean():.1%} of cars), rest -> 'Other'")

# ---------------------------------------------------------------------------
# 10. Final columns
# ---------------------------------------------------------------------------
NUMERIC = ["Car_Age", "Mileage", "Engine_Size", "Cylinders", "Seats", "Luxury_Score"]
BINARY = list(PREMIUM_FLAGS)
CATEGORICAL = ["Make_Grp", "Model_Grp", "Brand_Origin", "Body_Type", "Fuel_Type", "Gear_Type",
               "Drivetrain", "Region", "Origin", "Color_Group"]
TARGET = "Price"

DROPPED = {
    "Negotiable": "100% empty",
    "Doors": "62% missing; Body_Type + Seats carry the same info",
    "Dealer_Name": "65% missing; seller, not car property",
    "Finance_Monthly_Payment_Est / First / Last / Period": "computed FROM price -> target leakage",
    "Discount_Amount_SAR": "derived from price -> leakage; 45% missing",
    "Warranty_Price / VAT / With_VAT": "add-on product price, not car value",
    "List_Date, Lot_Age_Days": "listing metadata; would not be known for a new listing in the demo the same way",
    "listing_id, scraped_at, source_url": "identifiers",
    "Options (trim name)": "233 model-specific labels ('GL', 'Fleet', ...); equipment captured by flags + Luxury_Score",
    "Options_Full_List": "replaced by 14 Has_* flags + Luxury_Score",
    "Interior_Color": "28 labels, weak signal; dropped to keep features compact",
    "Type, Year, Color, Drivetrain_Type": "replaced by Model, Car_Age, Color_Group, Drivetrain",
    "Number_of_Keys": "almost constant (92% have 1)",
}

# ---------------------------------------------------------------------------
# 11. Clean-data checks (the "confirmation that the dataset is clean")
# ---------------------------------------------------------------------------
final = df[NUMERIC + BINARY + CATEGORICAL + [TARGET, "Split"]]
checks = {
    "no missing values in model columns": final.isna().sum().sum() == 0,
    "no Arabic text left in model columns": not final[CATEGORICAL].apply(
        lambda c: c.astype(str).str.contains(ARABIC)).any().any(),
    "no duplicate listings": not df["listing_id"].duplicated().any(),
    "no duplicate cars (all attributes identical)": not df.drop(
        columns=["listing_id", "scraped_at", "source_url", "slug", "List_Date", "Lot_Age_Days", "features"]
    ).astype(str).duplicated().any(),
    "price in plausible range (> 1,000 SAR)": (df.Price > 1000).all(),
    "mileage in plausible range (0 - 1,000,000 km)": df.Mileage.between(0, 1_000_000).all(),
    "engine size > 0 L": (df.Engine_Size > 0).all(),
    "year 1980 - 2027": df.Year.between(1980, 2027).all(),
    "every listing has a feature list": (df["features"].map(len) > 0).all(),
}
note("\nClean-data checks:")
for k, ok in checks.items():
    note(f"  [{'PASS' if ok else 'FAIL'}] {k}")
assert all(checks.values()), "a clean-data check failed"

# ---------------------------------------------------------------------------
# 12. Encode + scale (scaler fitted on TRAIN only)
# ---------------------------------------------------------------------------
X = pd.get_dummies(final[CATEGORICAL], dtype=int)
# drop one reference level per categorical (the most common one) -> no dummy-variable trap for linear regression
reference = {c: final[c].value_counts().idxmax() for c in CATEGORICAL}
X = X.drop(columns=[f"{c}_{v}" for c, v in reference.items()])
X = pd.concat([final[NUMERIC + BINARY], X], axis=1)

scaler = StandardScaler().fit(X.loc[final.Split == "train", NUMERIC])
X[NUMERIC] = scaler.transform(X[NUMERIC])
y = final[TARGET]

for s in ["train", "val", "test"]:
    m = final.Split == s
    X[m].to_csv(OUT / f"X_{s}.csv", index=False)
    y[m].to_csv(OUT / f"y_{s}.csv", index=False)
np.savez(OUT / "dataset.npz",
         **{f"X_{s}": X[final.Split == s].to_numpy(float) for s in ["train", "val", "test"]},
         **{f"y_{s}": y[final.Split == s].to_numpy(float) for s in ["train", "val", "test"]},
         feature_names=np.array(X.columns))

# human-readable clean table (before encoding) — handy for Member 2's EDA plots
df[["listing_id", "Make", "Model", "Year", "Car_Age", "Mileage", "Engine_Size", "Cylinders", "Seats",
    "Body_Type", "Fuel_Type", "Gear_Type", "Drivetrain", "Region", "Origin", "Brand_Origin",
    "Color_Group", "Make_Grp", "Model_Grp", *BINARY, "Luxury_Score", "Price", "Split", "source_url"]
   ].to_csv(OUT / "cars_clean.csv", index=False)

meta = {
    "target": TARGET, "target_unit": "SAR (raw, not scaled)",
    "numeric_scaled": NUMERIC, "binary": BINARY, "categorical_one_hot": CATEGORICAL,
    "reference_levels_dropped": reference,
    "scaler_mean": dict(zip(NUMERIC, scaler.mean_.round(4).tolist())),
    "scaler_std": dict(zip(NUMERIC, scaler.scale_.round(4).tolist())),
    "feature_names": list(X.columns),
    "rows": {s: int((final.Split == s).sum()) for s in ["train", "val", "test"]},
    "dropped_columns": DROPPED, "seed": SEED, "min_cars_per_category": MIN_CARS_PER_CATEGORY,
    "brand_origin_map": BRAND_ORIGIN, "premium_flags": {k: sorted(v) for k, v in PREMIUM_FLAGS.items()},
    "luxury_train_freq": {k: round(v, 4) for k, v in sorted(train_freq.items())},
}
(OUT / "preprocessing_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
note(f"\nX: {X.shape[1]} features  |  train {meta['rows']['train']}, val {meta['rows']['val']}, test {meta['rows']['test']}")
(OUT / "cleaning_log.txt").write_text("\n".join(log), encoding="utf-8")
