# 📊 Custom Bayesian Marketing Mix Model (MMM) Engine

A fully custom, end-to-end Bayesian Marketing Mix Model built from scratch in Python (PyMC/NumPyro). This engine ingests daily time-series data (revenue, media spend, promotions, organic traffic) and outputs channel-level ROI, marginal ROAS, budget optimization scenarios, and a fully automated PDF executive report.

## 🚀 Features
*   **Statistical Rigor:** Geometric adstock, Hill saturation, AR(1) errors, and Lognormal retransformation.
*   **Endogeneity Detection:** Automatically flags commission-based channels (like Affiliate) as non-causal.
*   **Identifiability Guardrails:** Prevents users from scaling channels that are "prior-driven" (where the data cannot distinguish the signal from noise).
*   **Automated Reporting:** Generates a 10-page PDF with response curves, budget frontiers, and holdout validation.
*   **Interactive Frontend:** Built with Streamlit for drag-and-drop dataset uploads.

## 🛠️ Tech Stack
*   **Language:** Python
*   **Modeling:** PyMC, NumPyro, JAX
*   **Data:** Pandas, NumPy, SciPy
*   **Frontend:** Streamlit
*   **Reporting:** Matplotlib, PdfPages

## 💻 How to Run Locally
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the app: `streamlit run app.py`

## 📂 Repo Structure
*   `app.py` - The Streamlit frontend.
*   `mmm_pipeline.py` - The core PyMC Bayesian engine and PDF generator.
*   `requirements.txt` - Python dependencies.