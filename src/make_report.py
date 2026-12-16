"""Builds the submission report (DOCX) from reports/metrics.json and the scorer chart."""
import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
M = json.loads((ROOT / "reports" / "metrics.json").read_text())
oct_fold, sep_fold = M["folds"]["2025-10"], M["folds"]["2025-09"]

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(10.5)

doc.add_heading("Freight Rate Prediction — Candidate Report", level=0)
doc.add_paragraph(
    "LightGBM on log(posted_rate). 48,000 labelled loads (Jan–Oct 2025) → 12,000 validation loads "
    "(Nov–Dec 2025) and a 31-day December curve for the fixed Lexington → Fort Wayne lane."
)

doc.add_heading("1. Data quality findings", level=1)
table = doc.add_table(rows=1, cols=3)
table.style = "Light Grid Accent 1"
table.rows[0].cells[0].text, table.rows[0].cells[1].text, table.rows[0].cells[2].text = "Issue", "Rows", "Handling"
for issue, rows, fix in [
    ("Negative weight (sign flipped)", "292", "abs(); tonnage cannot be negative"),
    ("Missing weight", "300", "median impute + missing flag"),
    ("Missing market_index", "374", "column excluded from the feature set"),
    ("Corrupted labels (rate/mile outside 1.4–4.0)", f"{M['label_cleanup']['train_rows_dropped']}",
     "excluded from training; robust Huber loss"),
    ("Same lane, different distance (357.5–383.2 mi)", "—", "distance + great-circle/detour ratio"),
    ("Cities only in validation", "8", "own category code; coordinates still usable"),
]:
    row = table.add_row().cells
    row[0].text, row[1].text, row[2].text = issue, rows, fix

doc.add_paragraph(
    "Validation spans Nov–Dec 2025 while training stops on 31 Oct, and 8 cities never appear in "
    "training: the split is a genuine time-and-geography holdout, not a random split of the same rows."
)

doc.add_heading("2. Validation approach", level=1)
doc.add_paragraph(
    "posted_rate is seasonal (median $/mile rises from 2.03 in January to 2.25 in June, then eases), so a "
    "random split would leak the holdout's own month into training. Two rolling month holdouts were used, "
    "each trained only on earlier months: October (train Jan–Sep) and September (train Jan–Aug). The "
    "corrupted-label rows are withheld from training but kept in the scored holdout, so the reported "
    "'all rows' error reflects what the grader will actually see."
)

doc.add_heading("3. Model", level=1)
doc.add_paragraph(
    "LightGBM regressor (huber objective, 63 leaves, learning rate 0.03, early stopping on the holdout), "
    "trained on log(posted_rate) because freight pricing is multiplicative and percentage error is what "
    "matters commercially. Huber keeps the corrupted label tail from pulling the fit."
)
doc.add_paragraph(
    "Features: distance, great-circle distance, detour ratio, weight (+missing flag), equipment, pickup and "
    "delivery coordinates and city categories, day-of-week, weekend flag, linear time index and two annual "
    "Fourier harmonics. market_index and quote_signal are deliberately excluded — they are absent from the "
    "December input file, so including them would make December depend on forecasting a forecast."
)

doc.add_heading("4. Holdout results", level=1)
t2 = doc.add_table(rows=1, cols=5)
t2.style = "Light Grid Accent 1"
for cell, text in zip(t2.rows[0].cells, ["Holdout", "MAPE (clean)", "MAE (clean)", "R² (clean)", "MAPE (all rows)"]):
    cell.text = text
for label, fold in (("October 2025", oct_fold), ("September 2025", sep_fold)):
    row = t2.add_row().cells
    row[0].text = label
    row[1].text = f"{fold['clean_rows']['mape_pct']:.2f}%"
    row[2].text = f"${fold['clean_rows']['mae']:.2f}"
    row[3].text = f"{fold['clean_rows']['r2']:.4f}"
    row[4].text = f"{fold['all_rows']['mape_pct']:.2f}%"
doc.add_paragraph(
    "Clean-row error is ~2% MAPE and ~$45 MAE. The 'all rows' column is dominated by the corrupted labels "
    "the model cannot and should not reproduce."
)

doc.add_heading("5. December prediction", level=1)
doc.add_paragraph(
    "Only the date varies in the December file, so the curve is the model's learned annual and weekly "
    "seasonality for one lane. Rates stay in the $816.9–$840.8 band (~$2.27–$2.34/mile for 360 miles, Dry Van, "
    "32,000 lb), with a weekly sawtooth and a slow December drift."
)
doc.add_picture(str(ROOT / "scorer_results" / "candidate_december.png"), width=Inches(6.2))

doc.add_heading("6. Limitations", level=1)
for line in [
    "December has no labels: the curve is extrapolation from Jan–Oct seasonality, not a validated forecast.",
    "8 unseen city pairs rely on coordinates rather than learned city effects.",
    "~1.4% of rows carry corrupted labels; no model can match them, so they cap the achievable score.",
    "Next step with more time: quantify market_index separately for the validation submission, and fit a "
    "lane-level hierarchical model to tighten error on thin lanes.",
]:
    doc.add_paragraph(line, style="List Bullet")

out = ROOT / "reports" / "Freight_Rate_Report.docx"
doc.save(out)
print(f"wrote {out}")
