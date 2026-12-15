"""Exploratory charts for platform-attributed revenue (what the ad platforms claim)."""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from adapter import adapt, guess_config


def prepare(data_bytes, cfg=None):
    cfg = cfg or guess_config(list(pd.read_csv(io.BytesIO(data_bytes), nrows=5).columns))
    d = adapt(io.BytesIO(data_bytes), cfg).set_index("date")
    names = [c["name"] for c in cfg["channels"] if c.get("platform_revenue")]
    spend = d[[f"P_{n}_NetSpend" for n in names]].set_axis(names, axis=1)
    revenue = d[[f"P_{n}_Revenue" for n in names]].set_axis(names, axis=1)
    return names, spend, revenue, d["Total_Revenue"]


def summary_table(spend, revenue, total):
    return pd.DataFrame({
        "Spend": spend.sum(),
        "Platform revenue": revenue.sum(),
        "Platform ROAS": revenue.sum() / spend.sum().replace(0, np.nan),
        "Share of total revenue %": 100 * revenue.sum() / total.sum(),
        "Daily spend-revenue correlation": spend.corrwith(revenue),
        "Zero-spend days": (spend <= 0).sum(),
    }).round(2)


def full_periods(data, rule, days):
    """Sum by week or month, leaving out partial periods (they look like sudden drops)."""
    grouped = data.resample(rule)
    return grouped.sum()[grouped.size() >= (days if days else grouped.size().index.days_in_month)]


def tidy_dates(ax):
    """Few, readable date labels (the default ones overlap on long histories)."""
    loc = mdates.AutoDateLocator(minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def figures(names, spend, revenue, total):
    colors = plt.get_cmap("tab10").colors
    monthly_rev = full_periods(revenue, "MS", None)
    monthly_spend = full_periods(spend, "MS", None)
    out = []

    fig, ax = plt.subplots(figsize=(10, 4))
    other = (full_periods(total, "MS", None) - monthly_rev.sum(axis=1)).clip(lower=0)
    ax.stackplot(monthly_rev.index, *[monthly_rev[n] for n in names], other,
                 labels=names + ["Not attributed"], colors=list(colors[:len(names)]) + ["#cccccc"])
    ax.set_title("Monthly revenue: claimed by platforms vs the rest")
    ax.legend(ncol=4, fontsize=8, frameon=False)
    tidy_dates(ax)
    out.append(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    roas = monthly_rev / monthly_spend.replace(0, np.nan)
    for i, n in enumerate(names):
        ax.plot(roas.index, roas[n], marker="o", ms=3, label=n, color=colors[i])
    ax.set_title("Monthly platform-reported ROAS")
    ax.legend(ncol=4, fontsize=8, frameon=False)
    tidy_dates(ax)
    out.append(fig)

    rows = len(names)
    fig, axes = plt.subplots(rows, 2, figsize=(10, 2.6 * rows), squeeze=False,
                             gridspec_kw={"width_ratios": [2.2, 1]})
    weekly_spend, weekly_rev = full_periods(spend, "W", 7), full_periods(revenue, "W", 7)
    for i, n in enumerate(names):
        left, right = axes[i]
        left.plot(weekly_spend.index, weekly_spend[n], color="#444444", label="Spend")
        left.plot(weekly_rev.index, weekly_rev[n], color=colors[i], label="Platform revenue")
        left.set_title(f"{n}: weekly spend and platform revenue")
        left.legend(fontsize=7, frameon=False)
        tidy_dates(left)
        right.scatter(spend[n], revenue[n], s=6, alpha=0.4, color=colors[i])
        right.set_title(f"{n}: daily (r = {spend[n].corr(revenue[n]):.2f})")
        right.set_xlabel("spend")
        right.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        right.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    out.append(fig)
    return out


def render_eda(data_bytes, cfg=None):
    try:
        names, spend, revenue, total = prepare(data_bytes, cfg)
        if not names:
            st.info("No platform revenue columns found. Name them like `search_spend` and `search_revenue`.")
            return
        claimed = revenue.to_numpy().sum() / total.sum()
        a, b, c = st.columns(3)
        a.metric("Media spend", f"{spend.to_numpy().sum():,.0f}")
        b.metric("Revenue claimed by platforms", f"{claimed:.0%}")
        c.metric("Platform ROAS", f"{revenue.to_numpy().sum() / spend.to_numpy().sum():.2f}")
        st.dataframe(summary_table(spend, revenue, total), use_container_width=True)
        for fig in figures(names, spend, revenue, total):
            st.pyplot(fig)
            plt.close(fig)
        st.caption("Platform attribution shows what each platform claims, not what the ads caused. "
                   "Claims can overlap, and a high correlation can simply mean spend follows demand.")
    except Exception as e:      # EDA must never block the model run
        st.warning(f"Could not build the platform analysis: {e}")
