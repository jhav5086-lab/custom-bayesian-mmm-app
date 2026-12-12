import streamlit as st
import pandas as pd
import subprocess
import os
import shutil

# --- Page Configuration ---
st.set_page_config(page_title="Bayesian MMM Engine", page_icon="📊", layout="wide")

st.title("📊 Custom Bayesian MMM Engine")
st.markdown("Upload your daily marketing data to calculate true channel ROI, marginal returns, and optimized budget scenarios.")

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("1. Data Upload")
    uploaded_file = st.file_uploader("Upload your raw data (CSV)", type=["csv"])
    
    st.header("2. Model Settings")
    margin = st.slider("Gross Margin (%)", min_value=10, max_value=90, value=50, step=5) / 100
    mode = st.selectbox("Sampling Mode", ["dev", "full"], index=0, help="Dev is faster (fewer draws). Full is for production reports.")
    include_aff = st.checkbox("Include AFF as Causal", value=False, help="Only check if AFF spend is truly causal, not a commission.")
    
    st.divider()
    run_button = st.button("🚀 Run MMM Engine", type="primary", use_container_width=True)

# --- Main App Logic ---
if run_button:
    if uploaded_file is None:
        st.error("⚠️ Please upload a CSV file first.")
    else:
        # 1. Save uploaded file to disk
        input_path = "uploaded_data.csv"
        with open(input_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # 2. Prepare output directory
        out_dir = "app_output"
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir) # Clean previous runs
            
        # 3. Build the command
        import sys
        cmd = [
            sys.executable, "mmm_pipeline.py",
            "--csv", input_path,
            "--mode", mode,
            "--margin", str(margin),
            "--out", out_dir
        ]
        
        if not include_aff:
            cmd.append("--no-aff")

        # 4. Run the backend
        st.info(f"⏳ Engine is running in `{mode}` mode. This may take 5–15 minutes. Do not close this tab.")
        
        with st.spinner("Fitting Bayesian model (MCMC sampling)..."):
            process = subprocess.run(cmd, capture_output=True, text=True)
            
        if process.returncode == 0:
            st.success("✅ Model finished successfully!")
            st.divider()
            
            # 5. Load and Display Results
            st.header("Executive Summary")
            col1, col2 = st.columns(2)
            
            # Load ROI Table
            roi_df = pd.read_csv(os.path.join(out_dir, "roi_posterior.csv"))
            with col1:
                st.subheader("Channel ROI")
                display_df = roi_df[["channel", "ROAS_median", "mROAS_median", "mProfit_median", "status"]].copy()
                display_df.columns = ["Channel", "ROAS", "Marginal ROAS", "Marginal Profit/$", "Decision"]
                st.dataframe(display_df.round(2), use_container_width=True, hide_index=True)
                
            # Load Scenarios Table
            with col2:
                st.subheader("Budget Scenarios")
                scen_df = pd.read_csv(os.path.join(out_dir, "scenarios.csv"))
                display_scen = scen_df[["scenario", "d_profit_median", "P_profit_gt_0", "note"]].copy()
                display_scen.columns = ["Scenario", "Δ Profit", "P(Profit>0)", "Note"]
                st.dataframe(display_scen.round(2), use_container_width=True, hide_index=True)

            # 6. Downloads
            st.divider()
            st.header("Downloads")
            col_dl1, col_dl2 = st.columns(2)
            
            with col_dl1:
                pdf_path = os.path.join(out_dir, "MMM_report.pdf")
                if os.path.exists(pdf_path):
                    with open(pdf_path, "rb") as pdf_file:
                        st.download_button(
                            label="📄 Download Full PDF Report",
                            data=pdf_file,
                            file_name="MMM_Report.pdf",
                            mime="application/pdf",
                            type="primary",
                            use_container_width=True
                        )
                        
            with col_dl2:
                st.download_button(
                    label="📊 Download ROI Data (CSV)",
                    data=roi_df.to_csv(index=False),
                    file_name="roi_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
        else:
            st.error("❌ The model encountered an error.")
            with st.expander("Show error logs"):
                st.code(process.stderr)
