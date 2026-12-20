import io
import json
import os
import subprocess
import sys
import tempfile

import pandas as pd
import streamlit as st

from adapter import MAX_CHANNELS, adapt, guess_config, make_channel, sample_data
from eda import render_eda

# --- Page Configuration ---
st.set_page_config(page_title="Bayesian MMM Engine", page_icon="📊", layout="wide")

st.title("📊 Custom Bayesian MMM Engine")
st.markdown("Prototype: estimates channel ROI from daily data. Check the column mapping below before you run. "
            "Results are model estimates, not proof. Do not upload confidential data.")

NONE = "(none)"

# --- Sidebar ---
with st.sidebar:
    st.header("1. Data Upload")
    uploaded_file = st.file_uploader("Upload your raw data (CSV)", type=["csv"])
    st.download_button("Download a sample file", sample_data().to_csv(index=False), "sample_mmm_data.csv", "text/csv",
                       help="Made-up daily data in the expected layout. Use it to try the app.")

    st.header("2. Model Settings")
    use_margin = st.checkbox("Apply gross margin (profit view)", value=False,
                             help="Off: revenue returns only. On: break-even, profit, decisions and budget scenarios.")
    margin = st.slider("Gross Margin (%)", 10, 90, 50, 5) / 100 if use_margin else None
    mode = st.selectbox("Sampling Mode", ["dev", "full"], index=0,
                        help="Dev is a quick draft and can never earn a PASS. Use full for anything you will share.")

    st.header("3. Channel Treatment")
    aff_choice = st.radio("Commission-paid channels (e.g. affiliate, partner, referral)",
                          ["Exclude from the model (recommended)", "Model normally (only if spend does NOT follow its own revenue)"],
                          help="A channel whose spend is a commission on its own sales (affiliate programs are the "
                               "most common example) is excluded by default, because its spend is partly caused by "
                               "the outcome, not the other way round. Only choose 'Model normally' if you've checked "
                               "this channel's spend doesn't track its own revenue.")

    st.header("4. Advanced (optional)")
    with st.expander("Baseline and validation", expanded=False):
        st.caption("The defaults are a sensible starting point. Change them to test how stable your results are.")
        holdout_months = st.slider("Holdout length (months)", 3, 12, 5, 1,
                                   help="The most recent months are held back to test the forecast. Try a few values: "
                                        "a verdict that changes with the split should not be trusted on its own.")
        trend_label = st.selectbox("Trend", ["Damped (default)", "Piecewise (slope can change)"],
                                   help="Damped suits a steady business. Piecewise lets the slope bend at a few points, "
                                        "which helps when growth changed during the period. Either way the trend is held flat in the holdout.")
        harmonics = st.slider("Seasonality harmonics", 1, 4, 2, 1,
                              help="More harmonics fit a sharper yearly shape but need more years of history.")
        shrink = st.checkbox("Shrink seasonality (recommended with under 3 years of data)", value=False,
                             help="Uses a tighter prior on the seasonal terms so they cannot soak up promotion or media effects.")
        shifts_text = st.text_input("Level-shift dates (optional)", "",
                                    help="Dates of one-off changes that moved sales, such as a bidding switch, a tracking change or a site "
                                         "relaunch. YYYY-MM-DD, separated by commas.")

    st.divider()
    run_button = st.button("🚀 Run MMM Engine", type="primary", use_container_width=True)


# --- Column mapping (prefilled by a guess; the user confirms or corrects it) ---
def mapping_panel(columns):
    guess = guess_config(columns)
    pick = lambda label, current, help=None: st.selectbox(
        label, [NONE] + columns, index=(columns.index(current) + 1) if current in columns else 0, help=help)
    c1, c2, c3 = st.columns(3)
    with c1:
        date = pick("Date column", guess["date"])
        revenue = pick("Total revenue column", guess["revenue"], "Total revenue for the business each day, not one platform's revenue.")
        dayfirst = st.checkbox("Dates are day-first (DD/MM/YYYY)", value=False)
    with c2:
        promo = pick("Promotion type (optional)", guess["promo"])
        descriptor = pick("Promotion description (optional)", guess["descriptor"])
        holiday = pick("Holiday (optional)", guess["holiday"])
    with c3:
        discount = pick("Discount (optional)", guess["discount"])
        use_shock = st.checkbox("There was a one-off disruption (e.g. COVID)", value=False)
        shock = str(st.date_input("Disruption start date", value=None)) if use_shock else None
        if use_shock and shock == "None":
            shock = None
            st.caption("Pick the date the disruption began.")
    default_spend = [c["spend"] for c in guess["channels"]]
    spend_cols = st.multiselect(f"Media spend columns (one per channel, up to {MAX_CHANNELS} modelled)", columns, default=default_spend)
    default_comm = [c["spend"] for c in guess["channels"] if c["commission"] and c["spend"] in spend_cols]
    comm_cols = st.multiselect("Commission-paid among them (spend follows their own sales)", spend_cols, default=default_comm)
    taken = {date, revenue, promo, descriptor, holiday, discount, *spend_cols} - {NONE}
    controls = st.multiselect("Extra control columns (optional, numeric)", [c for c in columns if c not in taken],
                              help="Other daily drivers you know about, such as competitor spend, price or stock. "
                                   "They are standardised and added to the baseline. Do not use revenue-type columns "
                                   "(including organic channel revenue): they are part of what the model explains.")
    channels = []
    for col in spend_cols:
        ch = make_channel(col, columns)
        ch["commission"] = col in comm_cols and aff_choice.startswith("Exclude")
        ch["commission_like"] = ch["commission_like"] or col in comm_cols
        channels.append(ch)
    return {"date": None if date == NONE else date, "revenue": None if revenue == NONE else revenue,
            "promo": None if promo == NONE else promo, "descriptor": None if descriptor == NONE else descriptor,
            "holiday": None if holiday == NONE else holiday, "discount": None if discount == NONE else discount,
            "channels": channels, "controls": controls, "shock_start": shock, "dayfirst": dayfirst}


def advanced_settings():
    """Baseline options from the sidebar. Left at their defaults they reproduce the original model exactly."""
    out = {"trend_mode": "piecewise" if trend_label.startswith("Piecewise") else "sqrt",
           "seasonality_harmonics": harmonics,
           "season_prior_sd": 0.3 if shrink else 1.0}
    out["level_shifts"] = [x.strip() for x in shifts_text.split(",") if x.strip()]
    return out


cfg, data_ok = None, False
if uploaded_file is not None:
    data_bytes = uploaded_file.getvalue()
    try:
        columns = list(pd.read_csv(io.BytesIO(data_bytes), nrows=5).columns)
        with st.expander("🧭 Check your columns", expanded=True):
            cfg = mapping_panel(columns)
            cfg.update(advanced_settings())
            try:
                adapt(io.BytesIO(data_bytes), cfg)
                data_ok = True
                st.success("Columns look usable.")
            except Exception as e:
                st.error(f"Fix this before running: {e}")
    except Exception as e:
        st.error(f"Could not read the file as a CSV: {e}")

    if cfg is not None:
        with st.expander("🔎 Platform-attributed revenue: exploratory analysis", expanded=False):
            render_eda(data_bytes, cfg)


# --- Run the engine ---
def run_model(data_bytes, cfg, margin, mode, holdout_months=5):
    # A private temporary folder per run, so users never share files
    with tempfile.TemporaryDirectory() as work:
        input_path = os.path.join(work, "data.csv")
        config_path = os.path.join(work, "config.json")
        out_dir = os.path.join(work, "out")
        with open(input_path, "wb") as f:
            f.write(data_bytes)
        with open(config_path, "w") as f:
            json.dump(cfg, f)

        cmd = [sys.executable, "mmm_pipeline.py", "--csv", input_path, "--config", config_path,
               "--mode", mode, "--out", out_dir, "--holdout-months", str(holdout_months)]
        if margin is not None:
            cmd += ["--margin", str(margin)]
        process = subprocess.run(cmd, capture_output=True, text=True)
        if process.returncode != 0:
            lines = [ln for ln in process.stderr.strip().splitlines() if ln.strip()]
            return {"error": process.stderr[-4000:], "headline": lines[-1] if lines else "The model stopped without a message."}

        # Read everything into memory before the folder is deleted
        with open(os.path.join(out_dir, "MMM_report.pdf"), "rb") as f:
            pdf = f.read()
        with open(os.path.join(out_dir, "validation.json")) as f:
            val = json.load(f)
        return {"margin": margin, "mode": mode, "val": val, "roi": pd.read_csv(os.path.join(out_dir, "roi_posterior.csv")),
                "scen": pd.read_csv(os.path.join(out_dir, "scenarios.csv")), "pdf": pdf,
                "promo": pd.read_csv(os.path.join(out_dir, "promo_effects.csv")) if os.path.getsize(os.path.join(out_dir, "promo_effects.csv")) > 5 else pd.DataFrame()}


if run_button:
    st.session_state.pop("result", None)
    if uploaded_file is None:
        st.error("⚠️ Please upload a CSV file first.")
    elif not data_ok:
        st.error("⚠️ Fix the column problems above first.")
    else:
        st.info(f"⏳ Running in `{mode}` mode. This may take 5–15 minutes. Do not close this tab.")
        with st.spinner("Fitting Bayesian model (MCMC sampling)..."):
            st.session_state["result"] = run_model(data_bytes, cfg, margin, mode, holdout_months)

# Results are kept in the session, so clicking a download button does not erase them
result = st.session_state.get("result")
if result and "error" in result:
    st.error("❌ The model stopped: " + result["headline"])
    with st.expander("Show error logs"):
        st.code(result["error"])
elif result:
    roi_df, scen_df, val = result["roi"], result["scen"], result["val"]
    has_margin = result["margin"] is not None
    st.success("✅ Model finished.")
    failed = val["verdict"] == "FAIL"
    detail = (f"Forecast test on unseen months: average error {val['monthly_mape']:.0%}, "
              f"worst month {val['worst_month']:.0f}%. A model with no advertising at all scores "
              f"{val['no_media_daily_mape']:.1%} daily error against this model's {val['daily_mape']:.1%}.")
    caps = val.get("caps", [])
    if failed:
        roi_df = roi_df.assign(status="Diagnostic only")
        st.warning("**Not ready for budget decisions.** " + detail +
                   " ROI figures are shown for diagnosis only, and budget scenarios are hidden.")
    elif val["verdict"] == "MARGINAL":
        st.info("**Directional only.** " + detail + " Test any change on a small scale first.")
        for c in caps:
            st.caption("• Not a full pass because: " + c + ".")
    else:
        st.success("**Forecast test passed.** " + detail + " This does not prove each channel's ROI.")

    st.header("Executive Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Channel ROI")
        cols = ["channel", "ROAS_median", "ROAS_lo90", "ROAS_hi90", "mROAS_median"] + (["status"] if has_margin else [])
        display_df = roi_df[cols].copy()
        display_df.columns = ["Channel", "ROAS", "Low (90%)", "High (90%)", "Marginal ROAS"] + (["Decision"] if has_margin else [])
        st.dataframe(display_df.round(2), use_container_width=True, hide_index=True)
        note = ("ROAS is revenue per $ if the channel were switched off completely, which goes beyond the spend levels in your data. "
                "Marginal ROAS is the return on the next dollar and is better supported.")
        if has_margin:
            note += f" Decisions compare marginal ROAS with the break-even of {1 / result['margin']:.2f} at a {result['margin']:.0%} margin."
        st.caption(note)
    with col2:
        st.subheader("Budget Scenarios")
        show_scen = not failed and has_margin
        if not show_scen:
            st.write("Hidden because the forecast test failed." if failed else "Apply a gross margin to see profit scenarios.")
        else:
            display_scen = scen_df[["scenario", "d_profit_median", "P_profit_gt_0", "note"]].copy()
            display_scen.columns = ["Scenario", "Δ Profit", "P(Profit>0)", "Note"]
            st.dataframe(display_scen.round(2), use_container_width=True, hide_index=True)

    promo = result.get("promo")
    if promo is not None and len(promo):
        st.subheader("Promotion and holiday effects")
        st.caption("Revenue lift on those days compared with a plain day. A range that includes 0% is not a clear effect. "
                   "'Spend vs plain' well above 1 means media and promotions run together.")
        show = promo.assign(
            Lift=promo["lift_median"].map("{:+.0%}".format),
            Range=[f"{a:+.0%} to {b:+.0%}" for a, b in zip(promo["lift_lo90"], promo["lift_hi90"])],
            Revenue=promo["incr_revenue"].round(0).astype(int),
            Share=promo["share_of_revenue"].map("{:.1%}".format),
            Spend_vs_plain=promo["media_spend_vs_plain_days"].round(1))
        st.dataframe(show[["effect", "type", "days_in_window", "Lift", "Range", "Revenue", "Share", "Spend_vs_plain", "clear_effect"]]
                     .head(15).rename(columns={"effect": "Effect", "type": "Type", "days_in_window": "Days",
                                               "Spend_vs_plain": "Spend vs plain", "clear_effect": "Clear"}),
                     use_container_width=True, hide_index=True)

    st.header("Downloads")
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button("📄 Download PDF Report", result["pdf"], "MMM_Report.pdf",
                           "application/pdf", type="primary", use_container_width=True)
    with col_dl2:
        st.download_button("📊 Download ROI Data (CSV)", roi_df.to_csv(index=False), "roi_results.csv",
                           "text/csv", use_container_width=True)
