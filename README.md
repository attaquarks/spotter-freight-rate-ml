# Freight Rate Prediction Challenge

Spotter ML Engineer assessment. Predicts `posted_rate` for 12,000 loads in `data/validation.csv`
(Nov–Dec 2025) and for the fixed Lexington → Fort Wayne lane in `data/december_chart_inputs.csv`.
Model: LightGBM on a log target.

## Data

| File | Rows | Use |
|---|---|---|
| `data/train_test.csv` | 48,000 | labelled development data, 2025-01-01 → 2025-10-31 |
| `data/validation.csv` | 12,000 | predictions required, 2025-11-01 → 2025-12-31, no `posted_rate` |
| `data/validation_predictions_template.csv` | 12,000 | `load_id` list to fill |
| `data/december_chart_inputs.csv` | 31 | one row per December day; `predicted_rate` filled by the pipeline |

`docs/Freight_Rate_ML_Assessment.pdf` is the original brief.

## Approach

**Data quality issues found**

| Issue | Rows | Handling |
|---|---|---|
| `weight` negative (sign flipped) | 292 | `abs()` |
| `weight` missing | 300 | median impute + `weight_missing` flag |
| `market_index` missing | 374 | dropped from the feature set entirely (see below) |
| Corrupted labels: `posted_rate / distance` far outside the 1.4–4.0 $/mile band | 677 | excluded from training only (`RPM_BAND`) |
| Same city pair with different `distance` values (e.g. Lexington → Fort Wayne 357.5–383.2 mi) | — | model relies on `distance` + great-circle / detour ratio |
| 8 cities appear in validation but not in train | 8 | encoded as their own categorical code, geo features still work |

**Why `market_index` and `quote_signal` are not features:** they exist in `train_test.csv` and
`validation.csv`, but not in `december_chart_inputs.csv`. Using them would make the December
predictions depend on a forecast of the forecast — an out-of-sample extrapolation with no ground
truth. Dropping them costs ~0.07 pp MAPE on October's clean holdout (2.02% vs 1.95%) and keeps one
model for both deliverables.

**Features:** `distance`, great-circle distance, detour ratio, `weight`, equipment, pickup/delivery
coordinates, pickup/delivery city categories, day-of-week, weekend flag, linear time index, and two
annual Fourier harmonics (captures the $/mile seasonality, visible as a Feb–Jun rise).

**Model:** `LGBMRegressor(objective="huber")` on `log(posted_rate)`. Huber fits residual label
corruption better than L2; the log target matches the multiplicative structure of freight pricing
and optimises percentage error. Final model: 63 leaves, lr 0.03, ~330 rounds, trained on all clean
labelled rows.

**Validation:** two rolling month holdouts, never a random split — the target is seasonal, so a
random split leaks September rates into October rows.

| Holdout | Clean rows MAPE | Clean MAE | Clean R² | All rows MAPE |
|---|---|---|---|---|
| October 2025 (train ≤ Sep) | 2.02% | $45.0 | 0.9977 | 5.04% |
| September 2025 (train ≤ Aug) | 1.96% | $46.5 | 0.9974 | 4.00% |

Clean-row error is ~2%; the "all rows" numbers are dominated by the corrupted labels the model
cannot and should not reproduce (MAE stays ~$100 on those tail rows).

## Run

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python src/train_predict.py                       # writes validation_predictions.csv + fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Runtime: ~60 s on a laptop CPU, no GPU needed.

## Outputs

- `validation_predictions.csv` — 12,000 rows, `load_id,predicted_rate`
- `data/december_chart_inputs.csv` — 31 rows with `predicted_rate` filled
- `scorer_results/candidate_december.png` — provided scorer chart
- `reports/Freight_Rate_Report.pdf` — 5-page report (read this first)
- `reports/figures/` — the six charts used in the report
- `reports/metrics.json` — fold metrics, feature list, December predictions
- `reports/model.txt` — LightGBM booster

To rebuild the report and its charts: `pip install reportlab pillow` then
`python src/make_charts.py && python src/make_pdf.py`.

## Limitations

- December is a pure extrapolation: only the date varies and no December labels exist, so the curve
  comes from annual harmonics learned on Jan–Oct.
- 8 unseen city pairs rely on coordinates, not learned city effects.
- Label corruption is excluded from training but not detectable in the validation answers; ~1.4% of
  the scored rows are unmatchable by any model.
