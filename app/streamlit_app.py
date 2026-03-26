import streamlit as st
import sys
from pathlib import Path
import pandas as pd

# Fix path to ensure src is findable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data_loading import load_parquet_dataset
from src.policy_baseline import extract_baseline_policy
from src.feature_engineering import compute_demand_features
from src.policy_adaptive import recommend_policy
from src.demo_helpers import selector_options, plot_policy_comparison

st.set_page_config(page_title="Policy Explorer", layout="wide")

@st.cache_data
def get_all_data():
    config = load_parquet_dataset("warehouse_product_config")
    demand = load_parquet_dataset("daily_demand")
    distances = load_parquet_dataset("warehouse_distances")
    products = load_parquet_dataset("products")
    return config, demand, distances, products

try:
    config_df, demand_df, distance_df, products_df = get_all_data()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

st.title("Policy Explorer")
st.caption("Adaptive inventory policy optimization for multi-warehouse supply chains")

# --- SIDEBAR & DATA SELECTION ---
st.sidebar.header("Stakeholder Filters")
warehouses, skus = selector_options(config_df)

selected_wh = st.sidebar.selectbox("Select Warehouse", warehouses)
selected_sku = st.sidebar.selectbox("Select SKU", skus)
service_level = st.sidebar.slider("Target Service Level", 0.80, 0.99, 0.95)

# --- CALCULATIONS ---
# 1. Baseline
baseline_df = extract_baseline_policy(config_df)
current_policy = baseline_df[
    (baseline_df["warehouse_id"] == selected_wh) & 
    (baseline_df["sku_id"] == selected_sku)
].iloc[0]

# 2. Adaptive Recommendation
pair_demand = demand_df[
    (demand_df["warehouse_id"] == selected_wh) & 
    (demand_df["sku_id"] == selected_sku)
]
demand_stats = compute_demand_features(pair_demand)
recommendation = recommend_policy(demand_stats, distance_df, service_level=service_level)
rec_row = recommendation.iloc[0]

# --- INTERACTIVE POLICY ANALYSIS ---
st.divider()
st.subheader(f"Analysis for {selected_wh} / {selected_sku}")

# 1. Key Metrics Row (Comparing real baseline vs real recommendation)
m1, m2, m3, m4 = st.columns(4)

# We use the current stockout rate from historical data as the baseline
hist_stockout = demand_stats["stockout_rate"].iloc[0] * 100

if demand_stats["avg_demand_qty"].iloc[0] == 0:
    st.warning(f"⚠️ No historical demand found for {selected_wh}/{selected_sku}. This may be a new or inactive assignment.")
else:
    m1.metric("Current Stockout Rate", f"{hist_stockout:.1f}%", help="Historical rate from baseline policy")
    m2.metric("Avg Daily Demand", f"{demand_stats['avg_demand_qty'].iloc[0]:.1f} units")
    m3.metric("Total Unmet Demand", f"{int(demand_stats['unmet_demand_qty'].iloc[0])} units")
    m4.metric("Demand Volatility (StdDev)", f"{demand_stats['demand_std_qty'].iloc[0]:.2f}")

# 2. Side-by-Side Comparison
col1, col2 = st.columns([1, 2])

with col1:
    st.write("**Policy Comparison**")
    
    # Safety Stock Chart
    fig_ss = plot_policy_comparison(
        current_policy["safety_stock_units"], 
        rec_row["recommended_safety_stock_units"], 
        "Safety Stock"
    )
    st.plotly_chart(fig_ss, use_container_width=True)
    
    # Reorder Point Chart
    fig_rop = plot_policy_comparison(
        current_policy["reorder_point_units"], 
        rec_row["recommended_reorder_point_units"], 
        "Reorder Point"
    )
    st.plotly_chart(fig_rop, use_container_width=True)

with col2:
    st.write("**Historical Demand View**")
    # Show the historical demand that drove this recommendation
    chart_data = pair_demand.set_index("date")["demand_qty"]
    st.line_chart(chart_data)
    
    st.info("""
    **Backtest Note:** The chart above shows historical demand. 
    To see the simulated inventory replay, ensure `backtest.py` simulation is integrated.
    """)