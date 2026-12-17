"""Builds the final PDF report (reports/Freight_Rate_Report.pdf). Run after train_predict.py and make_charts.py."""
from pathlib import Path
import json

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "Freight_Rate_Report.pdf"
M = json.loads((ROOT / "reports" / "metrics.json").read_text())

TEAL = colors.HexColor("#064A56")
ORANGE = colors.HexColor("#C97B2A")
INK = colors.HexColor("#1F2A2E")
MUTED = colors.HexColor("#5B6B70")
PANEL = colors.HexColor("#F2F6F6")
RULE = colors.HexColor("#D9E2E4")

FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Body", str(FONTS / "segoeui.ttf")))
pdfmetrics.registerFont(TTFont("Bold", str(FONTS / "segoeuib.ttf")))
pdfmetrics.registerFont(TTFont("Italic", str(FONTS / "segoeuii.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONTS / "consola.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Bold", italic="Italic")

W = A4[0] - 36 * mm

S = {
    "kicker": ParagraphStyle("kicker", fontName="Bold", fontSize=8.5, textColor=TEAL, spaceAfter=6, leading=11),
    "title": ParagraphStyle("title", fontName="Bold", fontSize=30, textColor=INK, leading=34, spaceAfter=6),
    "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=12.5, textColor=MUTED, leading=18, spaceAfter=10),
    "byline": ParagraphStyle("byline", fontName="Body", fontSize=9, textColor=MUTED, leading=13),
    "h1": ParagraphStyle("h1", fontName="Bold", fontSize=17, textColor=TEAL, leading=21, spaceBefore=16, spaceAfter=4),
    "h2": ParagraphStyle("h2", fontName="Bold", fontSize=11.5, textColor=INK, leading=15, spaceBefore=10, spaceAfter=3),
    "body": ParagraphStyle("body", fontName="Body", fontSize=10.2, textColor=INK, leading=15.2, spaceAfter=6, alignment=TA_LEFT),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=10.2, textColor=INK, leading=14.8, leftIndent=10, bulletIndent=0, spaceAfter=3),
    "caption": ParagraphStyle("caption", fontName="Italic", fontSize=8.4, textColor=MUTED, leading=11.5, spaceBefore=3, spaceAfter=10),
    "panelhead": ParagraphStyle("panelhead", fontName="Bold", fontSize=8.5, textColor=TEAL, leading=11, spaceAfter=4),
    "panelitem": ParagraphStyle("panelitem", fontName="Body", fontSize=9.6, textColor=INK, leading=13.6, leftIndent=9, bulletIndent=0, spaceAfter=2),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=9.2, textColor=INK, leading=12.4),
    "cellbold": ParagraphStyle("cellbold", fontName="Bold", fontSize=9.2, textColor=INK, leading=12.4),
    "mono": ParagraphStyle("mono", fontName="Mono", fontSize=8.6, textColor=INK, leading=12.6),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullet(text):
    return Paragraph(text, S["bullet"], bulletText="•")


def figure(name, width_mm=168):
    path = FIG / name
    with PILImage.open(path) as im:
        w, h = im.size
    width = width_mm * mm
    return Image(str(path), width=width, height=width * h / w)


def callout(items, title):
    rows = [[P(title, "panelhead")]]
    for text in items:
        rows.append([Paragraph(text, S["panelitem"], bulletText="•")])
    table = Table(rows, colWidths=[W])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PANEL),
        ("LINEBEFORE", (0, 0), (0, -1), 3.5, TEAL),
        ("BOX", (0, 0), (-1, -1), 0.4, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def data_table(header, rows, widths):
    data = [[Paragraph(f"<b>{h}</b>", S["cell"]) for h in header]]
    for row in rows:
        data.append([Paragraph(str(c), S["cell"]) for c in row])
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PANEL]),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, TEAL),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    return table


class Doc(BaseDocTemplate):
    def __init__(self, target):
        super().__init__(str(target), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                         topMargin=16 * mm, bottomMargin=17 * mm, title="Freight Rate Prediction — Report",
                         author="Malik Atta Ur Rehman")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="main")
        self.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=self.decorate)])

    def decorate(self, canvas, doc):
        canvas.saveState()
        canvas.setFont("Body", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 10 * mm, "Freight Rate Prediction · Malik Atta Ur Rehman")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(18 * mm, 13.5 * mm, A4[0] - 18 * mm, 13.5 * mm)
        canvas.restoreState()


def build():
    oct_fold, sep_fold = M["folds"]["2025-10"], M["folds"]["2025-09"]
    dec = M["december_predictions"]
    story = []

    story += [
        P("MACHINE LEARNING ENGINEER ASSESSMENT · SPOTTER", "kicker"),
        P("Freight Rate Prediction", "title"),
        P("What the data showed, what was broken, and how the model predicted 12,000 loads "
          "and the December rate curve.", "subtitle"),
        P("Malik Atta Ur Rehman &nbsp;·&nbsp; 17 December 2026 &nbsp;·&nbsp; "
          "github.com/attaquarks/spotter-freight-rate-ml", "byline"),
        Spacer(1, 8),
        callout([
            "<b>Data.</b> 48,000 loads, Jan–Oct 2025. Price is distance × equipment × weight × season — multiplicative, not additive.",
            "<b>Dirty.</b> Five problems. The big one: 677 rows whose posted rate is 2–5× off the lane norm — kept out of training, still scored.",
            "<b>Model.</b> LightGBM on log(rate), tested on unseen months — never a random split.",
            f"<b>Result.</b> {oct_fold['clean_rows']['mape_pct']:.1f}% average error on the October holdout "
            f"(${oct_fold['clean_rows']['mae']:.0f} per load, R² {oct_fold['clean_rows']['r2']:.3f}). "
            f"December: ${min(dec):.0f}–${max(dec):.0f} per load.",
        ], "THE 30-SECOND VERSION"),
    ]

    story += [
        P("1 · What the data told me", "h1"),
        P("The training file has 48,000 loads from January to October 2025 and a target column, "
          "<b>posted_rate</b>, in dollars. Before modelling, two patterns stood out — and both shaped the "
          "whole approach.", "body"),
        P("Finding 1 — price grows in a straight line with distance. The rate per mile stays inside a narrow band, "
          "1.8 to 2.7 dollars, so the price is essentially distance multiplied by a per-mile rate that shifts with "
          "equipment, weight and season. That is why the model predicts the <b>log</b> of the rate: multiplication "
          "becomes addition, and errors become percentages.", "body"),
        P("Finding 2 — the per-mile rate is seasonal. It climbs from early spring to a June peak and eases back, "
          "which means any validation scheme must respect time.", "body"),
        figure("01_seasonality.png"),
        P("Figure 1 — Median rate per mile by month. The shaded band is the middle half of loads in each month. "
          "January starts at 2.03, June peaks at 2.25.", "caption"),
        figure("02_rate_vs_distance.png"),
        P("Figure 2 — Left: posted rate against distance, per equipment type. Right: the same loads as rate per "
          "mile, which collapses onto a flat band once hauls are longer than roughly 500 miles.", "caption"),
    ]

    story += [
        P("2 · Five problems in the raw data — and the exact fix for each", "h1"),
        P("Good data is boring; this data was not. Every issue below was handled with a rule you can check in the "
          "code, not a hunch.", "body"),
        figure("03_data_quality.png"),
        P("Figure 3 — How many rows each problem touched.", "caption"),
        data_table(
            ["Problem", "Rows", "What I did"],
            [
                ["Posted rate 2–5× off the lane norm (corrupted label)", "677",
                 "Excluded from training only — still scored as the grader will. Huber loss stops the rest from pulling the fit."],
                ["No market_index", "374", "Dropped the column. It is also missing from the December file, so it could not be used anyway."],
                ["No weight", "300", "Filled with the median and added a 'missing' flag."],
                ["Negative weight (sign flipped)", "292", "Took the absolute value — tonnage cannot be negative."],
                ["Cities in validation never seen in training", "8",
                 "Gave them their own category code; coordinates still describe where they are."],
                ["Same lane, different distance (357.5–383.2 mi)", "—",
                 "Added great-circle distance and a detour ratio so the model can tell real distance from recorded distance."],
            ],
            [56 * mm, 14 * mm, 98 * mm],
        ),
    ]

    story += [
        P("3 · How the model works", "h1"),
        figure("06_pipeline.png", width_mm=174),
        P("Figure 4 — The full pipeline, start to finish.", "caption"),
        bullet("<b>Why LightGBM?</b> Freight prices depend on interactions — a Reefer on a long haul is not just "
               "'a Dry Van plus a fixed amount'. Gradient-boosted trees learn those interactions from the data "
               "without hand-built combinations, and train in under a minute on a laptop CPU."),
        bullet("<b>Why log(rate)?</b> Pricing is multiplicative; a 2% error is equally bad on a $500 load and a "
               "$5,000 load. The log target makes the model minimise percentage error rather than dollar error."),
        bullet("<b>Why Huber loss?</b> After removing the 677 corrupted labels, a few extreme rows remain. Huber "
               "behaves like squared error for normal rows and like absolute error for outliers, so they cannot "
               "drag the predictions."),
        bullet("<b>Features.</b> Distance, great-circle distance, detour ratio, weight (+ missing flag), "
               "equipment, pickup and delivery coordinates and city codes, day of week, weekend, a linear time "
               "index and two yearly Fourier terms for seasonality."),
        bullet("<b>One deliberate omission.</b> market_index and quote_signal are present in train and validation "
               "but absent from the December file. Using them would require forecasting them first; dropping them "
               "cost only 0.07 percentage points of MAPE and keeps one model for both deliverables."),
    ]

    story += [
        P("4 · Proof that it generalises: rolling-month validation", "h1"),
        P("A random split would be misleading here. The target is seasonal, so a random split puts October rows "
          "in both training and test — the model would be tested on the month it already saw. Instead each test "
          "month is predicted strictly from earlier months.", "body"),
        figure("04_split.png"),
        P("Figure 5 — The two holdouts used to judge the model, and the Nov–Dec period predicted for submission.", "caption"),
        data_table(
            ["Holdout", "MAPE (clean rows)", "MAE (clean rows)", "R² (clean rows)", "MAPE (all rows)"],
            [
                ["October 2025 — trained on Jan–Sep", f"{oct_fold['clean_rows']['mape_pct']:.2f}%",
                 f"${oct_fold['clean_rows']['mae']:.1f}", f"{oct_fold['clean_rows']['r2']:.4f}",
                 f"{oct_fold['all_rows']['mape_pct']:.2f}%"],
                ["September 2025 — trained on Jan–Aug", f"{sep_fold['clean_rows']['mape_pct']:.2f}%",
                 f"${sep_fold['clean_rows']['mae']:.1f}", f"{sep_fold['clean_rows']['r2']:.4f}",
                 f"{sep_fold['all_rows']['mape_pct']:.2f}%"],
            ],
            [54 * mm, 30 * mm, 30 * mm, 28 * mm, 26 * mm],
        ),
        Spacer(1, 8),
        figure("05_holdout.png"),
        P("Figure 6 — October holdout: every clean row plotted predicted against actual, and the spread of "
          "percentage errors. The 'all rows' column above includes the corrupted labels: no model can match "
          "those, so they set the floor of any score.", "caption"),
    ]

    story += [
        P("5 · The December answer", "h1"),
        P("The assessment also asks for one fixed scenario: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb, "
          "one prediction for every day of December 2025 — 31 rows in total, where only the date changes. The "
          "file carries no coordinates, so the lane's coordinates were borrowed from the training data.", "body"),
        KeepTogether([figure("../../scorer_results/candidate_december.png"), P(
            "Figure 7 — The chart produced by the provided scorer from the 31 December predictions.", "caption")]),
        P(f"Predictions run from <b>${min(dec):.2f}</b> to <b>${max(dec):.2f}</b> — about "
          f"<b>${min(dec) / 360:.2f}–${max(dec) / 360:.2f} per mile</b> — with a weekly sawtooth and a gentle "
          "month-long drift. They come from the same model: with only the date varying, the curve is the "
          "seasonality it learned from January to October.", "body"),
    ]

    story += [
        P("6 · What this model cannot do", "h1"),
        bullet("<b>December is an extrapolation.</b> There is no labelled December data, so that curve is guessed "
               "from January–October seasonality and was not validated against truth."),
        bullet("<b>Thin lanes lean on geography.</b> For city pairs with very little history — including the 8 "
               "cities that never appear in training — the model depends only on distance and location."),
        bullet("<b>Corrupted labels cap any score.</b> About 1.4% of rows carry a wrong posted rate that no model "
               "can match, so the achievable score has a ceiling."),
    ]

    story += [
        PageBreak(),
        P("7 · Reproduce it", "h1"),
        P("Everything runs on a laptop CPU in about a minute; no GPU, Colab or Kaggle needed.", "body"),
        Spacer(1, 2),
        Table([[Paragraph(
            "python -m venv .venv &amp;&amp; . .venv/bin/activate<br/>"
            "python -m pip install -r requirements.txt<br/>"
            "python src/train_predict.py<br/>"
            "python score.py --predictions validation_predictions.csv \\<br/>"
            "&nbsp;&nbsp;--december-predictions data/december_chart_inputs.csv", S["mono"])]],
            colWidths=[W], style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), PANEL), ("BOX", (0, 0), (-1, -1), 0.4, RULE),
                ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8)])),
        Spacer(1, 8),
        P("What is in the repository", "h2"),
        data_table(
            ["Path", "What it is"],
            [
                ["src/train_predict.py", "The whole model: cleaning, features, holdout loop, final fit, both prediction files."],
                ["validation_predictions.csv", "The 12,000 required rows: load_id,predicted_rate."],
                ["data/december_chart_inputs.csv", "The 31-row December file with predicted_rate filled."],
                ["scorer_results/candidate_december.png", "The chart produced by the provided scorer."],
                ["reports/", "This report, its figures, metrics.json and the trained LightGBM model."],
            ],
            [64 * mm, 104 * mm],
        ),
    ]

    Doc(OUT).build(story)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
