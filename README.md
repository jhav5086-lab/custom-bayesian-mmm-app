<div align="center">

# 📊 Custom Bayesian Marketing Mix Model (MMM) Engine

**A prototype Bayesian MMM pipeline that calculates channel ROI, simulates budget scenarios, and generates executive PDF reports.**

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Try_it_now-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://custom-bayesian-mmm-app-pqgbeofwiuq7dbfwajjxn3.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyMC](https://img.shields.io/badge/Modeling-PyMC_/_NumPyro-blue?style=for-the-badge)](https://www.pymc.io/)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Current limitations](#️-current-limitations)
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

---

## ⚠️ Current limitations

- Works only with the expected column names, the channels SEA, SHO, DIS, SOC and AFF, and data covering the fixed 2019–2020 windows.
- ROI figures are model estimates that have not been calibrated with lift tests.
- Testing on simulated data with known ROI is not finished.

---

## 🛡️ The "Guardrail" Architecture

This prototype includes some checks for two common MMM problems, **endogeneity** and **collinearity**. They reduce the risk but do not remove it.

1. **Affiliate handling:** The channel named `AFF` is treated as not causal by default, because affiliate commissions depend on revenue. Other channels are not checked for this.
2. **Uncertainty flags:** Channels with very wide or prior-driven estimates are labelled low confidence or `Inconclusive`. This does not catch every confounded result.
3. **True Out-of-Sample Validation:** The pipeline trains on historical data and strictly evaluates on unseen future months, assigning a `PASS`, `MARGINAL`, or `FAIL` forecasting grade.

```mermaid
graph TD
    A[Raw Daily Data] --> B(PyMC/JAX Bayesian Engine)
    B --> C[Posterior Draws]
    C --> D[ROI / mROI Calculations]
    D --> E{Identifiability Checks}
    E -->|Identified| F["Scale / Hold"]
    E -->|Prior-driven| G["Inconclusive"]
