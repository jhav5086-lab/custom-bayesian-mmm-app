<div align="center">

# 📊 Custom Bayesian Marketing Mix Model (MMM) Engine

**A generalized Bayesian MMM pipeline that calculates channel ROI, simulates budget scenarios, and generates executive PDF reports.**

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Try_it_now-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://custom-bayesian-mmm-app-pqgbeofwiuq7dbfwajjxn3.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyMC](https://img.shields.io/badge/Modeling-PyMC_/_NumPyro-blue?style=for-the-badge)](https://www.pymc.io/)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Current Limitations](#-current-limitations)
- [The "Guardrail" Architecture](#️-the-guardrail-architecture)
- [Features](#-features)
- [Data Inputs](#-data-inputs)
- [Architecture](#️-architecture)
- [Quick Start](#-quick-start)
- [Configuration](#️-configuration)
- [Tech Stack](#-tech-stack)

---

## 📌 Overview

Traditional MMM tools are often black boxes that output point estimates and confidently recommend scaling channels even when the data is confounded. 

This application is a **fully custom, end-to-end Bayesian simulation engine** built for data scientists and marketing analysts. It ingests daily time-series data, applies geometric adstock and Hill saturation, fits an AR(1) time-series model using MCMC sampling, and outputs channel-level marginal ROAS, budget optimization scenarios, and a 10-page automated PDF report.

The engine features a generalized data adapter, meaning it can ingest arbitrary CSVs and dynamically map columns for media spend, revenue, promotions, and holidays.

---

## ⚠️ Current Limitations

- The engine requires daily-continuous data with at least 450 days (two years is better) to learn seasonality and adstock.
- Requires a Date column, a Total Revenue column, and between 2 and 6 media spend columns. 
- ROI figures are model estimates that have not been calibrated with real-world geo-lift tests.
- While it includes a cross-check script for Google Meridian, the Streamlit app only runs the custom PyMC engine to conserve memory on the free cloud tier.

---

## 🛡️ The "Guardrail" Architecture

This prototype includes checks for two common MMM problems, **endogeneity** and **collinearity**. They reduce the risk of hallucinated ROIs but do not remove it.

1. **Affiliate Handling:** Channels marked as "commission" (e.g., Affiliate) are treated as not causal by default, because their spend is a direct function of revenue.
2. **Uncertainty Flags:** Channels with very wide posterior intervals or prior-driven estimates are labelled `Inconclusive` or `Reduce (low confidence)`. The model will not recommend scaling a channel it cannot statistically identify.
3. **True Out-of-Sample Validation:** The pipeline trains on historical data and strictly evaluates on unseen future months (holding out the last 5 months), assigning a `PASS`, `MARGINAL`, or `FAIL` forecasting grade. If the model fails the holdout, the PDF report explicitly warns the user not to make budget decisions based on the results.

```mermaid
graph TD
    A[Raw Daily Data] --> B(PyMC/JAX Bayesian Engine)
    B --> C[Posterior Draws]
    C --> D[ROI / mROAS Calculations]
    D --> E{Identifiability Checks}
    E -->|Identified| F["Scale / Hold"]
    E -->|Prior-driven| G["Inconclusive"]
