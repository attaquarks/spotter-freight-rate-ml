"""Generates every figure used by the PDF report into reports/figures/."""
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_predict as tp

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

TEAL, ORANGE, GREY, LIGHT = "#064A56", "#C97B2A", "#5F7378", "#D9E2E4"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9DAFB3", "axes.labelcolor": "#455A60", "xtick.color": "#455A60",
                     "ytick.color": "#455A60", "axes.grid": True, "grid.color": LIGHT, "grid.linewidth": 0.8,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})

train, valid, december = tp.load()
train = tp.clean(train)
cities = pd.Index(sorted(set(train["pickup"]) | set(train["delivery"]) | set(valid["pickup"]) | set(valid["delivery"])))
equipment = pd.Index(sorted(train["equipment"].unique()))
X = tp.build(train, cities, equipment)
y = np.log(train["posted_rate"].to_numpy())
rpm = train["posted_rate"] / train["distance"]
plausible = rpm.between(*tp.RPM_BAND)

# 1 — seasonality ------------------------------------------------------------
monthly = train.assign(rpm=rpm).groupby(train["date"].dt.to_period("M"))["rpm"]
median, q1, q3 = monthly.median(), monthly.quantile(0.25), monthly.quantile(0.75)
labels = [str(p) for p in median.index]
fig, ax = plt.subplots(figsize=(8.6, 3.4), dpi=200)
ax.fill_between(labels, q1, q3, color=TEAL, alpha=0.12, label="Middle 50% of loads")
ax.plot(labels, median, color=TEAL, linewidth=2.6, marker="o", markersize=4, label="Median")
ax.annotate(f"${median.iloc[0]:.2f}", (0, median.iloc[0]), xytext=(0, -18), textcoords="offset points", color="#455A60", fontsize=8)
peak = int(np.argmax(median.to_numpy()))
ax.annotate(f"peak ${median.iloc[peak]:.2f}", (peak, median.iloc[peak]), xytext=(-18, 10), textcoords="offset points", color="#455A60", fontsize=8)
ax.set_ylabel("Rate per mile ($)")
ax.set_title("Freight rates are seasonal — median $/mile by month, Jan–Oct 2025", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.tick_params(axis="x", rotation=0, labelsize=8)
fig.tight_layout()
fig.savefig(FIG / "01_seasonality.png")
plt.close(fig)

# 2 — rate vs distance -------------------------------------------------------
sample = train[plausible].sample(6000, random_state=7)
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), dpi=200)
colors = {"Dry Van": TEAL, "Reefer": ORANGE, "Flatbed": GREY}
for eq, grp in sample.groupby("equipment"):
    axes[0].scatter(grp["distance"], grp["posted_rate"], s=4, alpha=0.35, color=colors[eq], label=eq)
    axes[1].scatter(grp["distance"], grp["posted_rate"] / grp["distance"], s=4, alpha=0.18, color=colors[eq])
axes[0].set_title("Rate vs distance: a straight line with a slope", loc="left", fontsize=10, fontweight="bold")
axes[0].set_xlabel("Distance (miles)")
axes[0].set_ylabel("Posted rate ($)")
axes[0].legend(frameon=False, fontsize=7, markerscale=3)
axes[1].axhspan(*tp.RPM_BAND, color=TEAL, alpha=0.08)
axes[1].set_ylim(0, 4.2)
axes[1].set_title("Rate per mile: flat on long hauls", loc="left", fontsize=10, fontweight="bold")
axes[1].set_xlabel("Distance (miles)")
axes[1].set_ylabel("Rate per mile ($)")
fig.tight_layout()
fig.savefig(FIG / "02_rate_vs_distance.png")
plt.close(fig)

# 3 — data quality counts ----------------------------------------------------
issues = [
    ("Rates 2–5× off the lane norm\n(corrupted labels)", 677, ORANGE),
    ("Missing market_index", 374, TEAL),
    ("Missing weight", 300, TEAL),
    ("Negative weight (sign flip)", 292, TEAL),
    ("Validation cities unseen in training", 8, GREY),
]
fig, ax = plt.subplots(figsize=(8.6, 2.9), dpi=200)
names = [i[0] for i in reversed(issues)]
vals = [i[1] for i in reversed(issues)]
bars = ax.barh(names, vals, color=[i[2] for i in reversed(issues)], height=0.62)
for bar, v in zip(bars, vals):
    ax.text(bar.get_width() + 12, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=8.5, color="#1F2A2E")
ax.set_xlim(0, 780)
ax.set_xlabel("Rows / entities affected (out of 48,000 training rows)")
ax.set_title("Five problems in the raw data — every one handled explicitly", loc="left", fontsize=11, fontweight="bold")
ax.tick_params(axis="y", labelsize=8.5)
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(FIG / "03_data_quality.png")
plt.close(fig)

# 4 — validation split timeline ---------------------------------------------
fig, ax = plt.subplots(figsize=(8.6, 2.2), dpi=200)
start = pd.Timestamp("2025-01-01")
months = pd.date_range("2025-01-01", "2025-12-01", freq="MS")
x = np.arange(len(months))
ax.barh(2.35, 10, left=0, color=TEAL, alpha=0.85, height=0.42)
ax.text(4.5, 2.35, "Train  ·  Jan–Oct  ·  48,000 labelled loads", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
ax.barh(1.45, 2, left=10, color=ORANGE, alpha=0.95, height=0.42)
ax.text(10.08, 1.45, "Predict Nov-Dec\n12,000 loads", ha="left", va="center", color="white", fontsize=7.2, fontweight="bold", linespacing=1.15)
ax.barh(0.55, 1, left=8, color=GREY, alpha=0.95, height=0.42)
ax.text(8.5, 0.55, "Holdout Sep", ha="center", va="center", color="white", fontsize=7.5)
ax.barh(0.05, 1, left=9, color=TEAL, alpha=0.75, height=0.42)
ax.text(9.5, 0.05, "Holdout Oct", ha="center", va="center", color="white", fontsize=7.5)
ax.set_yticks([])
ax.set_xticks(x)
ax.set_xticklabels([m.strftime("%b") for m in months], fontsize=8)
ax.set_xlim(-0.4, 12.3)
ax.set_title("No random split: each test month is predicted only from earlier months", loc="left", fontsize=10.5, fontweight="bold")
ax.grid(axis="y", visible=False)
ax.spines["left"].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "04_split.png")
plt.close(fig)

# 5 — October holdout predicted vs actual ------------------------------------
past = (train["date"] < pd.Timestamp("2025-10-01")).to_numpy()
holdout = ((train["date"] >= pd.Timestamp("2025-10-01")) & (train["date"] < pd.Timestamp("2025-11-01"))).to_numpy()
model = tp.train_model(X[past & plausible], y[past & plausible], X[holdout], y[holdout])
pred = np.exp(model.predict(X[holdout]))
truth = train.loc[holdout, "posted_rate"].to_numpy()
ok = plausible[holdout].to_numpy()
res = tp.metrics(truth[ok], pred[ok])

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), dpi=200, gridspec_kw={"width_ratios": [1.35, 1]})
axes[0].scatter(truth[ok], pred[ok], s=4, alpha=0.25, color=TEAL)
lim = [min(truth[ok].min(), pred[ok].min()) * 0.9, max(truth[ok].max(), pred[ok].max()) * 1.05]
axes[0].plot(lim, lim, color=ORANGE, linewidth=1.4, linestyle="--", label="Perfect prediction")
axes[0].set_xlabel("Actual rate ($)")
axes[0].set_ylabel("Predicted rate ($)")
axes[0].set_title(f"October holdout: predicted vs actual\nMAPE {res['mape_pct']:.2f}% · MAE ${res['mae']:.0f} · R² {res['r2']:.3f}", loc="left", fontsize=9.5, fontweight="bold")
axes[0].legend(frameon=False, fontsize=7)
pct_err = 100 * (pred[ok] - truth[ok]) / truth[ok]
axes[1].hist(pct_err, bins=60, range=(-12, 12), color=TEAL, alpha=0.85)
axes[1].axvline(0, color=ORANGE, linewidth=1.2)
axes[1].set_title(f"Error distribution\n(middle 95% within ±{np.percentile(np.abs(pct_err), 95):.1f}%)", loc="left", fontsize=9.5, fontweight="bold")
axes[1].set_xlabel("Percentage error (%)")
axes[1].set_ylabel("Loads")
fig.tight_layout()
fig.savefig(FIG / "05_holdout.png")
plt.close(fig)

# 6 — pipeline diagram (simple boxes, readable in print) ---------------------
from matplotlib.patches import FancyBboxPatch

steps = [
    ("1 · LOAD & CLEAN", "48,000 rows\nfix weight signs, drop\nbad labels, impute"),
    ("2 · FEATURES", "distance, great-circle,\nweight, equipment,\nlocation, seasonality"),
    ("3 · VALIDATE", "2 rolling month\nholdouts, refit on all\nclean rows"),
    ("4 · PREDICT", "12,000 validation loads\n+ 31 December days\n→ scorer → chart"),
]
fig, ax = plt.subplots(figsize=(9.2, 1.75), dpi=200)
ax.set_xlim(0, 10)
ax.set_ylim(0, 2)
ax.axis("off")
for i, (head, body) in enumerate(steps):
    x0 = 0.1 + i * 2.48
    ax.add_patch(FancyBboxPatch((x0, 0.25), 2.1, 1.45, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=0, facecolor="#F1F6F6" if i < 3 else TEAL))
    ax.text(x0 + 0.16, 1.48, head, fontsize=8, fontweight="bold", color=TEAL if i < 3 else "white")
    ax.text(x0 + 0.16, 0.95, body, fontsize=7, color="#2B3A3E" if i < 3 else "white", linespacing=1.35)
    if i < 3:
        ax.annotate("", xy=(x0 + 2.46, 0.98), xytext=(x0 + 2.2, 0.98),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
fig.tight_layout(pad=0.2)
fig.savefig(FIG / "06_pipeline.png")
plt.close(fig)

print("figures written to", FIG)
