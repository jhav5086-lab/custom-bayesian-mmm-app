<div align="center">

# 📊 Custom Bayesian Marketing Mix Model (MMM) Engine

**A production-grade Bayesian MMM pipeline that calculates channel ROI, simulates budget scenarios, and generates executive PDF reports.**

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Try_it_now-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://custom-bayesian-mmm-app-pqgbeofwiuq7dbfwajjxn3.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyMC](https://img.shields.io/badge/Modeling-PyMC_/_NumPyro-blue?style=for-the-badge)](https://www.pymc.io/)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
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

## 🛡️ The "Guardrail" Architecture

This engine tackles the two biggest failure modes in Marketing Mix Modeling: **Endogeneity** and **Collinearity**.

1. **Endogeneity Detection:** The engine automatically detects when a channel's spend is a function of the target variable (e.g., affiliate commissions) and flags it as `Validate (not causal)`, preventing false-positive budget allocation.
2. **Identifiability Guardrails:** When data is perfectly collinear (e.g., media spend perfectly tracks the Christmas season), models will often hallucinate high ROIs. This engine checks the posterior intervals and automatically flags unreliable channels as `Inconclusive`, protecting the user from making bad decisions on noise.
3. **True Out-of-Sample Validation:** The pipeline trains on historical data and strictly evaluates on unseen future months, assigning a `PASS`, `MARGINAL`, or `FAIL` forecasting grade.

```mermaid
graph TD
    A[Raw Daily Data] --> B(PyMC/JAX Bayesian Engine)
    B --> C[Posterior Draws]
    C --> D[ROI / mROI Calculations]
    D --> E{Identifiability Checks}
    E -->|Identified| F["Scale / Hold"]
    E -->|Prior-driven| G["Inconclusive"]
