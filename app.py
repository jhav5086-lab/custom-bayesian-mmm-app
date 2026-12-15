import streamlit as st
import pandas as pd
import subprocess
import os
import sys
import tempfile
import json
from adapter import guess_config
from eda import render_eda

# --- Page Configuration ---
st.set_page_config(page_title="Bayesian MMM Engine", page_icon="📊", layout="wide")

st.title("📊 Custom Bayesian MMM Engine")
st.markdown("Prototype: estimates channel ROI and budget scenarios. It only reads files in the format described in the README, and results are model estimates, not proof. Do not upload confidential data.")

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("1. Data Upload")
    uploaded_file = st.file_uploader("Upload your raw data (CSV)", type=["csv"])
    
    st.header("2. Model Settings")
    use_margin = st.checkbox("Apply gross margin (profit view)", value=False,
                             help="Off: revenue returns only. On: break-even, profit, decisions and budget scenarios.")
    margin = st.slider("Gross Margin (%)", 10, 90, 50, 5) / 100 if use_margin else None
    mode = st.selectbox("Sampling Mode", ["dev", "full"], index=0, help="Dev is faster (fewer draws). Full is for production reports.")
    
    st.header("3. Channel Treatment")
    aff_choice = st.radio("Commission-paid channels (e.g. affiliate, partner, referral)",
                          ["Exclude from the model (recommended)", "Model normally (only if spend does NOT follow its own revenue)"],
                          help="A channel whose spend is a commission on its own sales (affiliate programs are the "
                               "most common example) is excluded by default, because its spend is partly caused by "
                               "the outcome, not the other way round. Only choose 'Model normally' if you've checked "
                               "this channel's spend doesn't track its own revenue.")
    
    st.divider()
    run_button = st.button("🚀 Run MMM Engine", type="primary", use_container_width=True)

# --- Platform-attributed EDA (before modelling) ---
if uploaded_file is not None:
    with st.expander("🔎 Platform-attributed revenue: exploratory analysis", expanded=True):
        render_eda(uploaded_file.getvalue())

# --- Main App Logic ---
def run_model(data_bytes):
    # A private temporary folder per run, so users never share files
    with tempfile.TemporaryDirectory() as work:
        input_path = os.path.join(work, "data.csv")
        config_path = os.path.join(work, "config.json")
        out_dir = os.path.join(work, "out")
        
        # 1. Save the CSV
        with open(input_path, "wb") as f:
            f.write(data_bytes)
            
        # 2. Automatically guess the column mapping using adapter.py
        df_raw = pd.read_csv(input_path)
        cfg = guess_config(list(df_raw.columns))
        
        # Apply the commission-channel choice to every channel the adapter already
        # auto-detected as commission-paid (by its own heuristic, not a name match
        # like "aff" -- that would miss any commission channel not literally named
        # that, which defeats the point of a general-purpose tool).
        for ch in cfg['channels']:
            if ch.get('commission'):
                ch['commission'] = (aff_choice == "Exclude from the model (recommended)")
                    
        with open(config_path, "w") as f:
            json.dump(cfg, f)
            
        # 3. Run the engine (Now includes --config!)
        cmd = [sys.executable, "mmm_pipeline.py", 
               "--csv", input_path, 
               "--config", config_path,
               "--mode", mode, 
               "--out", out_dir]
        if margin is not None:
            cmd += ["--margin", str(margin)]
        
        process = subprocess.run(cmd, capture_output=True, text=True)
        if process.returncode != 0:
            return {"error": process.stderr}
            
        # 4. Read everything into memory before the folder is deleted
        with open(os.path.join(out_dir, "MMM_report.pdf"), "rb") as f:
            pdf = f.read()
            
        with open(os.path.join(out_dir, "validation.json")) as f:
            val = json.load(f)

        return {"margin": margin, "val": val, "roi": pd.read_csv(os.path.join(out_dir, "roi_posterior.csv")),
                "scen": pd.read_csv(os.path.join(out_dir, "scenarios.csv")),
                "pdf": pdf}


if run_button:
    st.session_state.pop("result", None)
    if uploaded_file is None:
        st.error("⚠️ Please upload a CSV file first.")
    else:
        st.info(f"⏳ Running in `{mode}` mode. This may take 5–15 minutes. Do not close this tab.")
        with st.spinner("Fitting Bayesian model (MCMC sampling)..."):
            st.session_state["result"] = run_model(uploaded_file.getvalue())

# Results are kept in the session, so clicking a download button does not erase them
result = st.session_state.get("result")
if result and "error" in result:
    st.error("❌ The model encountered an error.")
    with st.expander("Show error logs"):
        st.code(result["error"])
elif result:
    roi_df, scen_df = result["roi"], result["scen"]
    st.success("✅ Model finished.")
    val = result["val"]
    failed = val["verdict"] == "FAIL"
    detail = (f"Forecast test on unseen months: average error {val['monthly_mape']:.0%}, "
              f"worst month {val['worst_month']:.0f}%.")
    if failed:
        roi_df = roi_df.assign(status="Diagnostic only")
        st.warning("**Not ready for budget decisions.** " + detail +
                   " ROI figures are shown for diagnosis only, and budget scenarios are hidden.")
    elif val["verdict"] == "MARGINAL":
        st.info("**Directional only.** " + detail + " Test any change on a small scale first.")
    else:
        st.success("**Forecast test passed.** " + detail + " This does not prove each channel's ROI.")
    st.header("Executive Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Channel ROI")
        display_df = roi_df[["channel", "ROAS_median", "ROAS_lo90", "ROAS_hi90", "mROAS_median", "status"]].copy()
        display_df.columns = ["Channel", "ROAS", "Low (90%)", "High (90%)", "Marginal ROAS", "Decision"]
        st.dataframe(display_df.round(2), use_container_width=True, hide_index=True)
    with col2:
        st.subheader("Budget Scenarios")
        show_scen = not failed and result["margin"] is not None
        if not show_scen:
            st.write("Hidden because the forecast test failed." if failed
                     else "Apply a gross margin to see profit scenarios.")
        if show_scen:
            display_scen = scen_df[["scenario", "d_profit_median", "P_profit_gt_0", "note"]].copy()
            display_scen.columns = ["Scenario", "Δ Profit", "P(Profit>0)", "Note"]
            st.dataframe(display_scen.round(2), use_container_width=True, hide_index=True)

    st.header("Downloads")
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button("📄 Download PDF Report", result["pdf"], "MMM_Report.pdf",
                           "application/pdf", type="primary", use_container_width=True)
    with col_dl2:
        st.download_button("📊 Download ROI Data (CSV)", roi_df.to_csv(index=False), "roi_results.csv",
                           "text/csv", use_container_width=True)
