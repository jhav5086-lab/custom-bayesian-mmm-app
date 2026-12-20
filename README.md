<div align="center">

# 📊 Custom Bayesian Marketing Mix Model (MMM) Engine

**A generalized Bayesian MMM pipeline that estimates channel ROI and generates PDF reports, with an optional profit view.**

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Try_it_now-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://custom-bayesian-mmm-app-pqgbeofwiuq7dbfwajjxn3.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyMC](https://img.shields.io/badge/Modeling-PyMC_/_NumPyro-blue?style=for-the-badge)](https://www.pymc.io/)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Current Limitations](#️-current-limitations)
- [The "Guardrail" Architecture](#️-the-guardrail-architecture)
- [Features](#-features)
- [Data Inputs](#-data-inputs)
- [Architecture](#️-architecture)
- [Quick Start](#-quick-start)
- [Configuration](#️-configuration)
- [Tech Stack](#-tech-stack)
- [License](#-license)

---

## 📌 Overview

Traditional MMM tools are often black boxes that output point estimates and confidently recommend scaling channels even when the data is confounded.

This application is a custom Bayesian MMM engine for data scientists and marketing analysts. It applies geometric adstock and Hill saturation to daily data and fits an AR(1) time-series model using MCMC. It reports channel ROAS, marginal ROAS and a PDF report, and explores platform-attributed revenue before modelling.

If you apply a gross margin and the forecast check doesn't fail, it adds profit figures, decision labels and budget scenarios.

---

## ⚠️ Current Limitations

- Needs daily data with no gaps and at least 450 days (two years is better).
- Needs a date column, a total revenue column and 2 to 6 modelled media channels.
- ROI figures are model estimates that have not been calibrated with geo-lift tests.
- Branded and non-branded search are not separated unless they are separate spend columns.
- Extra controls (competitor spend, price, stock) can be added as numeric columns, but organic-channel revenue and other outcome-type columns must not be used as controls, because they are part of what the model explains.
- Two or more years is the minimum. With one prior peak season (for example one Black Friday) in the training data, holiday effects are not learned reliably, and the holdout test will often fail.
- Total ROAS assumes a channel is switched off completely, which goes beyond the spend seen in the data. Marginal ROAS is better supported, so decisions use it.
- A channel whose spend is a commission on its own sales (affiliate) can be modelled by choice, but its ROI is then labelled non-causal and it is never scaled.
- The Google Meridian cross-check is a separate script and does not run in the app.

---

## 🛡️ The "Guardrail" Architecture

These checks reduce the risk of misleading ROI figures. They do not remove it.

1. **Affiliate handling:** channels that look commission-paid (such as affiliate) are left out by default, because their spend follows revenue.
2. **Uncertainty flags:** prior-driven or very wide estimates are flagged. With a margin applied, they are never labelled `Scale`.
3. **Out-of-sample validation:** the most recent months are held out (by default, from the start of the month five months before the end) and graded `PASS`, `MARGINAL` or `FAIL`. On `FAIL`, decision labels and budget pages are withheld.
4. **A PASS has to be earned:** it is capped at `MARGINAL` (shown as "directional") for draft (`dev`) runs, failed sampling checks, or a forecast that is no better than a model with no advertising at all.
5. **Diminishing returns by default:** the Hill slope is limited by `--hill-max` (default 1, concave only).
6. **Commission-type channels:** if you choose to model one, it is flagged as non-causal and cannot be scaled or given more budget.
7. **No fake optimisation:** if no channel's return is identified, the optimiser makes no move.
8. **Spend-regime check:** if average media spend in the holdout window is more than 1.5x (or less than 1/1.5 of) its training level, the report says so, because the forecast check is then partly testing extrapolation of the response curves, not just the baseline.

---

## ✨ Features

- Column mapping screen: the app guesses your columns, you confirm or correct them before running
- Downloadable sample file to try the app
- Platform attribution analysis: claimed revenue share, monthly ROAS, spend against revenue
- Channel ROAS and marginal ROAS with 90% intervals
- Response curves, carry-over (adstock) and revenue decomposition
- Optional profit view with break-even, decisions, scenarios and budget optimisation
- Downloadable PDF report and ROI CSV

---

## 📂 Data Inputs

Upload a CSV with one row per day.

| Column | Required | Example |
|---|---|---|
| Date | Yes | `date` |
| Total revenue | Yes | `Total_Revenue` |
| Media spend (one per channel) | Yes | `search_spend` |
| Platform revenue (one per channel) | No, needed for the attribution analysis | `search_revenue` |
| Promotion type | No | `promo` |
| Promotion description | No | `Descriptor` (combined with the promotion type into one control, so descriptions that repeat fewer than 8 days fall back to the type) |
| Holiday | No | `holiday` |
| Discount | No | `discount` |
| Extra controls (numeric, one column each) | No | `competitor_spend`, `price_index` |

---

## 🏗️ Architecture

```mermaid
graph TD
    A[Raw Daily Data] --> P[Platform Attribution EDA]
    A --> B[PyMC / NumPyro Engine]
    B --> C[ROAS and marginal ROAS]
    B --> H{Holdout check}
    C --> M{Margin applied?}
    H --> M
    M -->|No| R[Revenue view only]
    M -->|Yes, but FAIL| D[Diagnostic only]
    M -->|Yes, PASS or MARGINAL| F[Decisions and budget scenarios]
```

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `adapter.py` | Column mapping, data checks and the baseline controls (shared by the pipeline and `meridian_check.py`) |
| `eda.py` | Platform attribution analysis |
| `mmm_pipeline.py` | Model, validation and PDF report |
| `meridian_check.py` | Optional cross-check against Google Meridian |
| `tests/test_adapter.py` | Checks for column detection and data validation (`python -m pytest tests -q`) |

---

## 🚀 Quick Start

```bash
git clone https://github.com/jhav5086-lab/custom-bayesian-mmm-app.git
cd custom-bayesian-mmm-app
pip install -r requirements.txt
streamlit run app.py
```

Command line:

```bash
python -c "import json, pandas as pd; from adapter import guess_config; json.dump(guess_config(list(pd.read_csv('data.csv').columns)), open('config.json','w'), indent=2)"
python mmm_pipeline.py --csv data.csv --config config.json --mode full --out mmm_output
```

Check `config.json` before running. Add `--margin 0.50` (your real margin) for the profit view.

---

## ⚙️ Configuration

| Setting | Where | Notes |
|---|---|---|
| Gross margin | App checkbox or `--margin` | Optional, off by default |
| Sampling mode | App or `--mode` | `dev` for drafts, `full` for reports |
| Commission channels | App or `config.json` | Excluded by default |
| COVID or other shock date | App checkbox, or `shock_start` in `config.json` | Set it if your data includes a disruption such as March 2020 |
| Holdout length | App slider (Advanced) or `--holdout-months` | Try several values to test stability |
| Trend | `trend_mode` in `config.json`, or App (Advanced) | `sqrt` (default, damped) or `piecewise`; the trend is held flat in the holdout either way |
| Trend knots | `trend_knots` | 1 to 6 interior knots for `piecewise` (default 3) |
| Seasonality | `seasonality_harmonics` | 1 to 4 Fourier harmonics (default 2) |
| Seasonal prior | `season_prior_sd` | 0.05 to 1; lower shrinks the seasonal terms (default 1 = original prior) |
| Level shifts | `level_shifts` | List of `YYYY-MM-DD` dates of one-off changes (bidding switch, tracking change, relaunch) |
| Extra controls | `controls` in `config.json`, or App | Numeric columns added to the baseline, standardised on the fitting days |
| Hill slope limit | `--hill-max` | 1 = concave only (default). 2 allows S-shaped curves |

---

## 🧰 Tech Stack

Python, Streamlit, PyMC, NumPyro (JAX), ArviZ, pandas, NumPy, SciPy and Matplotlib.

---

## 📄 License

Proprietary. See [LICENSE](LICENSE).
