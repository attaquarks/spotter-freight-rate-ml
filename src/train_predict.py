"""Freight rate model: time-based validation, then predictions for validation.csv and the December chart.

Run: python src/train_predict.py
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "reports"

# posted_rate / distance outside this band is a corrupted label, not a real rate (~1.4% of rows)
RPM_BAND = (1.4, 4.0)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    december = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
    return train, valid, december


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 292 train rows carry a sign-flipped weight; tonnage cannot be negative.
    df["weight"] = df["weight"].abs()
    df["weight_missing"] = df["weight"].isna().astype(int)
    return df


def haversine(lat1, lon1, lat2, lon2):
    radius = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    return 2 * radius * np.arcsin(np.sqrt(np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))


def build(df: pd.DataFrame, cities: pd.Index, equipment: pd.Index) -> pd.DataFrame:
    """Features that exist for every split. market_index/quote_signal are excluded: December rows do not carry them."""
    out = pd.DataFrame(index=df.index)
    out["distance"] = df["distance"]
    out["haversine"] = haversine(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    out["detour"] = df["distance"] / out["haversine"]
    out["weight"] = df["weight"].fillna(df["weight"].median())
    out["weight_missing"] = df["weight_missing"]
    out["pickup_lat"], out["pickup_lon"] = df["pickup_lat"], df["pickup_lon"]
    out["delivery_lat"], out["delivery_lon"] = df["delivery_lat"], df["delivery_lon"]
    # unseen cities become their own category instead of dropping the row
    out["pickup_id"] = pd.Categorical(df["pickup"], categories=cities).codes
    out["delivery_id"] = pd.Categorical(df["delivery"], categories=cities).codes
    out["equipment"] = pd.Categorical(df["equipment"], categories=equipment).codes
    day = df["date"].dt.dayofyear
    out["dow"] = df["date"].dt.dayofweek
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["year_pos"] = (df["date"] - pd.Timestamp("2025-01-01")).dt.days / 365.25
    for k in (1, 2):
        out[f"sin{k}"] = np.sin(2 * np.pi * k * day / 365.25)
        out[f"cos{k}"] = np.cos(2 * np.pi * k * day / 365.25)
    return out


def coords_for(cities: pd.Series, lookup: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return lookup.loc[cities, "lat"].to_numpy(), lookup.loc[cities, "lon"].to_numpy()


def train_model(X: pd.DataFrame, y: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective="huber",  # residual label corruption should not drag the fit
        n_estimators=4000,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=40,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        verbose=-1,
        random_state=42,
    )
    model.fit(X, y, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(200, verbose=False)])
    return model


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape_pct": float(100 * np.mean(np.abs(err) / y_true)),
        "r2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
    }


def main() -> None:
    train, valid, december = load()
    train, valid = clean(train), clean(valid)

    cities = pd.Index(sorted(set(train["pickup"]) | set(train["delivery"]) | set(valid["pickup"]) | set(valid["delivery"])))
    equipment = pd.Index(sorted(train["equipment"].unique()))
    X = build(train, cities, equipment)
    features = list(X.columns)
    y = np.log(train["posted_rate"].to_numpy())
    plausible = ((train["posted_rate"] / train["distance"]).between(*RPM_BAND)).to_numpy()

    # --- time-based validation: two rolling month holdouts (the target is seasonal, so no random split)
    folds = [("2025-10", "2025-10-01", "2025-11-01"), ("2025-09", "2025-09-01", "2025-10-01")]
    fold_scores, best_iters = {}, []
    for label, start, end in folds:
        past = (train["date"] < pd.Timestamp(start)).to_numpy()
        holdout = ((train["date"] >= pd.Timestamp(start)) & (train["date"] < pd.Timestamp(end))).to_numpy()
        model = train_model(X[past & plausible], y[past & plausible], X[holdout], y[holdout])
        pred = np.exp(model.predict(X[holdout]))
        truth = train.loc[holdout, "posted_rate"].to_numpy()
        fold_scores[label] = {
            "all_rows": metrics(truth, pred),
            "clean_rows": metrics(truth[plausible[holdout]], pred[plausible[holdout]]),
        }
        best_iters.append(model.best_iteration_ or model.n_estimators)
        print(f"holdout {label}: {fold_scores[label]}")

    # --- refit on every clean labelled row; epoch count from the holdouts, scaled for the extra data
    final = lgb.LGBMRegressor(**{**model.get_params(), "n_estimators": int(np.mean(best_iters) * 1.2)})
    final.fit(X[plausible], y[plausible])

    valid["predicted_rate"] = np.exp(final.predict(build(valid, cities, equipment)[features]))
    predictions = valid[["load_id", "predicted_rate"]].copy()
    predictions.to_csv(ROOT / "validation_predictions.csv", index=False)

    # --- December: only the date varies and the lane's coordinates are not in the file, so borrow them
    dec = clean(december)
    coords = pd.concat([
        train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).groupby("city").first()
    dec["pickup_lat"], dec["pickup_lon"] = coords_for(dec["pickup"], coords)
    dec["delivery_lat"], dec["delivery_lon"] = coords_for(dec["delivery"], coords)
    dec["predicted_rate"] = np.exp(final.predict(build(dec, cities, equipment)[features]))
    filled = december.copy()
    filled["predicted_rate"] = dec["predicted_rate"].round(2)
    filled.to_csv(DATA / "december_chart_inputs.csv", index=False)

    # cheap guards so a broken run fails here instead of inside the scorer
    assert len(predictions) == 12_000 and predictions["predicted_rate"].gt(0).all()
    assert sorted(predictions["load_id"]) == [f"TE-{i:06d}" for i in range(1, 12_001)]
    assert list(filled.columns) == ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert len(filled) == 31 and filled["predicted_rate"].gt(0).all()

    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps({
        "label_cleanup": {"band_rate_per_mile": RPM_BAND, "train_rows_dropped": int((~plausible).sum())},
        "folds": fold_scores,
        "features": features,
        "final_estimators": int(final.n_estimators),
        "validation_predictions": {
            "min": round(float(valid["predicted_rate"].min()), 2),
            "median": round(float(valid["predicted_rate"].median()), 2),
            "max": round(float(valid["predicted_rate"].max()), 2),
        },
        "december_predictions": [round(float(v), 2) for v in filled["predicted_rate"]],
    }, indent=2))
    final.booster_.save_model(str(OUT / "model.txt"))
    print("wrote validation_predictions.csv, data/december_chart_inputs.csv, reports/metrics.json")


if __name__ == "__main__":
    main()
