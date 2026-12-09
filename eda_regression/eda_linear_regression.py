"""
Part 2 — Exploratory Analysis and Linear Regression (Member 2)

Uses Member 1's outputs only (no re-cleaning, same splits), so the linear
regression is a fair baseline for the neural network in Parts 3-4.

Run from the repo root:
    python eda_regression/eda_linear_regression.py

Outputs go to eda_regression/output/
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data_prep", "output")
OUT = os.path.join(ROOT, "eda_regression", "output")
os.makedirs(OUT, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
BLUE = "#2E5BBA"

# ------------------------------------------------------------------ data
cars = pd.read_csv(os.path.join(DATA, "cars_clean.csv"))
d = np.load(os.path.join(DATA, "dataset.npz"), allow_pickle=True)
X_train, X_val, X_test = d["X_train"], d["X_val"], d["X_test"]
y_train, y_val, y_test = d["y_train"], d["y_val"], d["y_test"]
features = list(d["feature_names"])

# EDA uses the TRAINING split only, so nothing about val/test leaks into
# our modelling decisions.
eda = cars[cars["Split"] == "train"].copy()
log = []


def say(msg=""):
    print(msg)
    log.append(msg)


say(f"EDA on training split: {len(eda)} cars (of {len(cars)} total)")

# ------------------------------------------------- 1. price distribution
p = eda["Price"]
say("\nPrice (SAR), training split:")
say(f"  mean {p.mean():,.0f} | median {p.median():,.0f} | std {p.std():,.0f}")
say(f"  min {p.min():,.0f} | max {p.max():,.0f} | skewness {p.skew():.2f}")
say(f"  log(price) skewness {np.log(p).skew():.2f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(p / 1000, bins=40, color=BLUE, ax=ax[0])
ax[0].axvline(p.mean() / 1000, color="crimson", ls="--", label=f"Mean {p.mean()/1000:,.0f}k")
ax[0].axvline(p.median() / 1000, color="black", ls=":", label=f"Median {p.median()/1000:,.0f}k")
ax[0].set(title="Price distribution", xlabel="Price (thousand SAR)", ylabel="Number of cars")
ax[0].legend()
sns.histplot(np.log10(p), bins=40, color="#4C9F70", ax=ax[1])
ax[1].set(title="Log10 of price (less skewed)", xlabel="log10(Price in SAR)", ylabel="Number of cars")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "01_price_distribution.png"), dpi=150)
plt.close(fig)

# ---------------------------------------- 2. numeric features vs price
num_feats = [("Car_Age", "Car age (years)"), ("Mileage", "Mileage (km)"),
             ("Engine_Size", "Engine size (L)"), ("Luxury_Score", "Luxury score")]
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, (col, label) in zip(axes.ravel(), num_feats):
    x = eda[col]
    jitter = 0.15 if col in ("Car_Age", "Engine_Size") else 0
    ax.scatter(x + np.random.default_rng(0).uniform(-jitter, jitter, len(x)),
               eda["Price"] / 1000, s=10, alpha=0.35, color=BLUE)
    # straight-line trend for reference
    m, b = np.polyfit(x, eda["Price"] / 1000, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, m * xs + b, color="crimson", lw=2, label="Linear trend")
    r = np.corrcoef(x, eda["Price"])[0, 1]
    ax.set(title=f"{label} vs price  (r = {r:.2f})", xlabel=label, ylabel="Price (thousand SAR)")
    ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "02_numeric_features_vs_price.png"), dpi=150)
plt.close(fig)

# ------------------------------------ 3. categorical features vs price
cat_feats = [("Body_Type", "Body type"), ("Brand_Origin", "Brand origin"),
             ("Drivetrain", "Drivetrain"), ("Fuel_Type", "Fuel type")]
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, (col, label) in zip(axes.ravel(), cat_feats):
    order = eda.groupby(col)["Price"].median().sort_values().index
    counts = eda[col].value_counts()
    sns.boxplot(data=eda, x=col, y=eda["Price"] / 1000, order=order, ax=ax,
                color="#9DB7E8", fliersize=2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{o}\n(n={counts[o]})" for o in order], fontsize=9)
    ax.set(title=f"Price by {label.lower()}", xlabel="", ylabel="Price (thousand SAR)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "03_categorical_features_vs_price.png"), dpi=150)
plt.close(fig)

# top makes
top_makes = eda["Make"].value_counts().head(12).index
sub = eda[eda["Make"].isin(top_makes)]
order = sub.groupby("Make")["Price"].median().sort_values().index
fig, ax = plt.subplots(figsize=(12, 5))
sns.boxplot(data=sub, x="Make", y=sub["Price"] / 1000, order=order, color="#9DB7E8", fliersize=2, ax=ax)
ax.set(title="Price by make (12 most common makes)", xlabel="", ylabel="Price (thousand SAR)")
plt.xticks(rotation=30)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "04_price_by_make.png"), dpi=150)
plt.close(fig)

# ---------------------------------------------- 4. correlation heatmap
corr_cols = ["Price", "Car_Age", "Mileage", "Engine_Size", "Cylinders", "Seats", "Luxury_Score",
             "Has_Sunroof", "Has_Panorama", "Has_Leather", "Has_Power_Seats", "Has_Camera_360",
             "Has_Keyless", "Has_ADAS"]
corr = eda[corr_cols].corr()
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True,
            cbar_kws={"label": "Pearson correlation"}, annot_kws={"size": 8}, ax=ax)
ax.set_title("Correlation matrix (training split)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "05_correlation_heatmap.png"), dpi=150)
plt.close(fig)

say("\nCorrelation with price (training split), strongest first:")
pc = corr["Price"].drop("Price").sort_values(key=abs, ascending=False)
for k, v in pc.items():
    say(f"  {k:<18} {v:+.2f}")

# non-linearity check: average price by car age (shows the curve)
age_tbl = eda.groupby("Car_Age")["Price"].agg(["count", "median"]).reset_index()
say("\nMedian price by car age (training split):")
for _, r in age_tbl.iterrows():
    say(f"  age {int(r.Car_Age):>2}: n={int(r['count']):>4}  median {r['median']:,.0f} SAR")

# ---------------------------------------------- 5. linear regression
# Ordinary least squares on Member 1's encoded + scaled features.
lr = LinearRegression()
lr.fit(X_train, y_train)

rank = np.linalg.matrix_rank(np.c_[np.ones(len(X_train)), X_train])
say(f"\nDesign matrix: {X_train.shape[1]} features + intercept, rank {rank}")
if rank < X_train.shape[1] + 1:
    say("  Note: the Make_Grp and Brand_Origin dummies are linearly dependent "
        "(each kept make has one origin). Predictions are unaffected; the intercept "
        "and those dummy coefficients are not unique individually. Numeric and "
        "Has_* coefficients are unique.")


def metrics(y, yhat):
    mse = mean_squared_error(y, yhat)
    return {"MAE": mean_absolute_error(y, yhat), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y, yhat),
            "MAPE_%": float(np.mean(np.abs((y - yhat) / y)) * 100)}


preds = {"train": lr.predict(X_train), "val": lr.predict(X_val), "test": lr.predict(X_test)}
truth = {"train": y_train, "val": y_val, "test": y_test}
results = {s: metrics(truth[s], preds[s]) for s in preds}

say("\nLinear regression baseline metrics:")
say(f"  {'split':<6} {'MAE':>10} {'MSE':>16} {'RMSE':>10} {'R2':>7} {'MAPE%':>7}")
for s, m in results.items():
    say(f"  {s:<6} {m['MAE']:>10,.0f} {m['MSE']:>16,.0f} {m['RMSE']:>10,.0f} {m['R2']:>7.3f} {m['MAPE_%']:>7.1f}")
neg = int((preds["test"] < 0).sum())
say(f"  negative price predictions on test: {neg}")

pd.DataFrame(results).T.round(4).to_csv(os.path.join(OUT, "lr_metrics.csv"))
with open(os.path.join(OUT, "lr_metrics.json"), "w") as f:
    json.dump(results, f, indent=2)

# predictions file (test split) with car identity for inspection / demo
test_cars = cars[cars["Split"] == "test"].reset_index(drop=True)
same_order = np.allclose(test_cars["Price"].values, y_test)
pred_df = pd.DataFrame({"Actual_Price": y_test, "LR_Predicted_Price": preds["test"].round(0)})
pred_df["Error"] = pred_df["LR_Predicted_Price"] - pred_df["Actual_Price"]
pred_df["Abs_Pct_Error"] = (pred_df["Error"].abs() / pred_df["Actual_Price"] * 100).round(1)
if same_order:
    pred_df.insert(0, "listing_id", test_cars["listing_id"])
    pred_df.insert(1, "Car", test_cars["Model"].str.replace("-", " ").str.title() + " " + test_cars["Year"].astype(str))
pred_df.to_csv(os.path.join(OUT, "lr_predictions_test.csv"), index=False)
pd.DataFrame({"Actual_Price": y_val, "LR_Predicted_Price": preds["val"].round(0)}).to_csv(
    os.path.join(OUT, "lr_predictions_val.csv"), index=False)

# coefficients / equation
coef = pd.DataFrame({"feature": features, "coefficient_SAR": lr.coef_})
coef["abs"] = coef["coefficient_SAR"].abs()
coef = coef.sort_values("abs", ascending=False).drop(columns="abs")
coef.to_csv(os.path.join(OUT, "lr_coefficients.csv"), index=False)

numeric = ["Car_Age", "Mileage", "Engine_Size", "Cylinders", "Seats", "Luxury_Score"]
with open(os.path.join(OUT, "lr_equation.txt"), "w") as f:
    f.write("Linear regression model (fitted on the training split)\n")
    f.write("Price_hat = b0 + sum_j (b_j * x_j)\n")
    f.write("Numeric x_j are standardized (z-scores); one-hot / binary x_j are 0 or 1.\n\n")
    f.write(f"b0 (intercept) = {lr.intercept_:,.0f} SAR\n")
    f.write("  Note: Make_Grp and Brand_Origin dummies are linearly dependent (every kept make\n"
            "  belongs to exactly one origin), so the intercept and the Make/Brand_Origin\n"
            "  coefficients are not unique on their own -- only their sum for a given car is.\n"
            "  The numeric and Has_* coefficients ARE unique and can be read directly.\n\n")
    f.write("Numeric features (effect of +1 standard deviation):\n")
    for c in numeric:
        b = coef.set_index("feature").loc[c, "coefficient_SAR"]
        f.write(f"  {c:<14} {b:+10,.0f} SAR\n")
    f.write("\nAll coefficients, largest absolute value first:\n")
    for _, r in coef.iterrows():
        f.write(f"  {r.feature:<38} {r.coefficient_SAR:+12,.0f}\n")

# per-unit effects of the numeric features (undo the standardization)
meta = json.load(open(os.path.join(DATA, "preprocessing_meta.json")))
units = {"Car_Age": (1, "per extra year of age"), "Mileage": (10_000, "per extra 10,000 km"),
         "Engine_Size": (0.5, "per extra 0.5 L of engine"), "Cylinders": (2, "per 2 extra cylinders"),
         "Seats": (1, "per extra seat")}
cmap = coef.set_index("feature")["coefficient_SAR"]
say("\nLinear-regression effects in real units (holding all other features fixed):")
with open(os.path.join(OUT, "lr_equation.txt"), "a") as f:
    f.write("\nEffects in real units (holding all other features fixed):\n")
    for c, (step, txt) in units.items():
        eff = cmap[c] / meta["scaler_std"][c] * step
        line = f"  {c:<12} {eff:+8,.0f} SAR {txt}"
        f.write(line + "\n")
        say(line)

# coefficient plot: only the uniquely-defined coefficients (numeric + Has_*)
uniq = coef[coef["feature"].isin(numeric) | coef["feature"].str.startswith("Has_")]
top = uniq.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top["feature"], top["coefficient_SAR"] / 1000,
        color=["#C0392B" if v < 0 else BLUE for v in top["coefficient_SAR"]])
ax.axvline(0, color="black", lw=0.8)
ax.set(title="Linear regression: effect of numeric features (per 1 SD)\nand equipment flags (0 → 1)",
       xlabel="Effect on price (thousand SAR)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "06_lr_top_coefficients.png"), dpi=150)
plt.close(fig)

# actual vs predicted + residuals (test split)
yt, yp = y_test / 1000, preds["test"] / 1000
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].scatter(yt, yp, s=14, alpha=0.5, color=BLUE)
lim = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
ax[0].plot(lim, lim, "k--", lw=1, label="Perfect prediction")
ax[0].set(title=f"Linear regression: actual vs predicted (test)\nR² = {results['test']['R2']:.3f}, "
                f"MAE = {results['test']['MAE']:,.0f} SAR",
          xlabel="Actual price (thousand SAR)", ylabel="Predicted price (thousand SAR)")
ax[0].legend()
res = yp - yt
ax[1].scatter(yp, res, s=14, alpha=0.5, color=BLUE)
ax[1].axhline(0, color="black", lw=1)
ax[1].set(title="Residuals vs predicted (test)", xlabel="Predicted price (thousand SAR)",
          ylabel="Prediction error (thousand SAR)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "07_lr_actual_vs_predicted.png"), dpi=150)
plt.close(fig)

# residual pattern vs car age (does the straight line miss a curve?)
test_age = test_cars["Car_Age"].values if same_order else None
if test_age is not None:
    rdf = pd.DataFrame({"Car_Age": test_age, "Residual": res})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=rdf, x="Car_Age", y="Residual", color="#9DB7E8", fliersize=2, ax=ax)
    ax.axhline(0, color="black", lw=1)
    ax.set(title="Linear-regression error by car age (test)", xlabel="Car age (years)",
           ylabel="Prediction error (thousand SAR)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "08_lr_residuals_by_age.png"), dpi=150)
    plt.close(fig)
    say("\nMean LR error by car age (test), thousand SAR:")
    for a, g in rdf.groupby("Car_Age"):
        say(f"  age {int(a):>2}: n={len(g):>3}  mean error {g.Residual.mean():+6.1f}k  mean |error| {g.Residual.abs().mean():5.1f}k")

# price-range error breakdown
bins = [0, 50_000, 100_000, 150_000, np.inf]
labels = ["<50k", "50-100k", "100-150k", ">150k"]
band = pd.cut(y_test, bins=bins, labels=labels)
say("\nLR test error by price band:")
for b in labels:
    m = band == b
    if m.sum():
        say(f"  {b:<9} n={m.sum():>3}  MAE {np.abs(preds['test'][m]-y_test[m]).mean():>8,.0f}  "
            f"MAPE {np.mean(np.abs(preds['test'][m]-y_test[m])/y_test[m])*100:5.1f}%")

with open(os.path.join(OUT, "eda_summary.txt"), "w") as f:
    f.write("\n".join(log) + "\n")
print(f"\nAll outputs written to {OUT}")
