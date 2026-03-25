from pathlib import Path
import sys

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data_loading import dataset_availability


st.set_page_config(page_title="Policy Explorer", layout="wide")

st.title("Policy Explorer")
st.caption("Adaptive inventory policy optimization for multi-warehouse supply chains")

st.markdown(
    """
    This is the initial demo scaffold. Once local parquet files are available, this app can evolve
    into the baseline-versus-adaptive comparison interface described in the proposal.
    """
)

availability = dataset_availability()

st.subheader("Local dataset status")
st.dataframe(availability, use_container_width=True, hide_index=True)

st.subheader("Planned panels")
col1, col2 = st.columns(2)
with col1:
    st.info("Warehouse-SKU selector")
    st.info("Baseline vs adaptive policy comparison")
with col2:
    st.info("Historical behavior panel")
    st.info("Outcome comparison and cost proxy")

st.subheader("Next implementation steps")
st.write(
    [
        "Load baseline policy and daily demand data.",
        "Compute demand features and lead-time-aware policy recommendations.",
        "Backtest the adaptive policy on a holdout period.",
        "Visualize stock, demand, stockouts, and recommendation rationale.",
    ]
)
