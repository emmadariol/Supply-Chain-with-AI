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
from src.metrics import (
    stockout_rate,
    total_unmet_demand,
    average_inventory,
    inventory_turnover,
    transparent_cost_proxy,
    calculate_service_level_gap,
    calculate_inventory_days_of_cover,
    calculate_policy_drift,
    get_drift_severity
)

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

# FIX: Only one slider definition to avoid Duplicate Widget ID error
service_level = st.sidebar.slider("Target Service Level", 0.80, 0.99, 0.95, key="sl_slider")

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

# Ensure recommend_policy is called with the slider value
recommendation = recommend_policy(demand_stats, distance_df, service_level=service_level)
rec_row = recommendation.iloc[0]

# --- INTERACTIVE POLICY ANALYSIS ---
st.divider()
st.subheader(f"Analysis for {selected_wh} / {selected_sku}")

# 1. Key Metrics Row
m1, m2, m3, m4 = st.columns(4)

avg_demand_val = demand_stats["avg_demand_qty"].iloc[0]

if avg_demand_val == 0:
    st.warning(f" No historical demand found for {selected_wh}/{selected_sku}. This may be a new or inactive assignment.")
else:
    hist_stockout = demand_stats["stockout_rate"].iloc[0] * 100
    m1.metric("Current Stockout Rate", f"{hist_stockout:.1f}%", help="Historical rate from baseline policy")
    m2.metric("Avg Daily Demand", f"{avg_demand_val:.1f} units")
    m3.metric("Total Unmet Demand", f"{int(demand_stats['unmet_demand_qty'].iloc[0])} units")
    m4.metric("Demand Volatility (StdDev)", f"{demand_stats['demand_std_qty'].iloc[0]:.2f}")

# 2. Side-by-Side Comparison Plots
col1, col2 = st.columns([1, 2])

with col1:
    st.write("**Policy Comparison**")
    fig_ss = plot_policy_comparison(
        current_policy["safety_stock_units"], 
        rec_row["recommended_safety_stock_units"], 
        "Safety Stock"
    )
    st.plotly_chart(fig_ss, use_container_width=True)
    
    fig_rop = plot_policy_comparison(
        current_policy["reorder_point_units"], 
        rec_row["recommended_reorder_point_units"], 
        "Reorder Point"
    )
    st.plotly_chart(fig_rop, use_container_width=True)

with col2:
    st.write("**Historical Demand View**")
    if not pair_demand.empty:
        chart_data = pair_demand.set_index("date")["demand_qty"]
        st.line_chart(chart_data)
    else:
        st.info("No demand time-series available for chart.")

# --- PERFORMANCE & DRIFT AUDIT ---
# Calculations for metrics
service_gap = calculate_service_level_gap(pair_demand, service_level)
days_cover = calculate_inventory_days_of_cover(avg_demand_val, rec_row["recommended_safety_stock_units"])
turnover = inventory_turnover(pair_demand)
rop_drift = calculate_policy_drift(current_policy["reorder_point_units"], rec_row["recommended_reorder_point_units"])
drift_status = get_drift_severity(rop_drift)

st.write("---")
st.title("Performance & Drift Audit")

# --- ROW 1: THE ACCURACY PILLAR ---
st.subheader(" System Validity & Precision")
col_acc1, col_acc2, col_acc3 = st.columns(3)

with col_acc1:
    st.metric(
        label="Service Level Accuracy", 
        value=f"{service_gap:+.1%}", 
        delta="Target Met" if abs(service_gap) < 0.05 else "Inaccurate",
        help="Difference between Target and Actual achieved. 0% is a perfect prediction."
    )

with col_acc2:
    st.metric(
        label="Inventory Days of Cover", 
        value=f"{days_cover:.1f} Days",
        help="Number of days the safety stock can cover demand."
    )

with col_acc3:
    st.metric(
        label="Inventory Turnover", 
        value=f"{turnover:.2f}x",
        help="Higher is more efficient."
    )

# --- ROW 2: THE DRIFT MONITOR ---
st.subheader(" Policy Drift Intelligence")
d_col1, d_col2 = st.columns([1, 2])

with d_col1:
    if drift_status == "Stable":
        st.success(f"Status: {drift_status}")
    elif drift_status == "Drifting":
        st.warning(f"Status: {drift_status}")
    else:
        st.error(f"Status: {drift_status}")
    
    st.metric("Structural Deviation", f"{rop_drift:+.1%}")

with d_col2:
    st.markdown("###  Recommended Action")
    
    # Define the change in units for clarity
    ss_change = rec_row["recommended_safety_stock_units"] - current_policy["safety_stock_units"]
    rop_change = rec_row["recommended_reorder_point_units"] - current_policy["reorder_point_units"]
    
    if rop_drift > 0.10:
        st.error(f"**ACTION: INCREASE STOCK LEVELS**")
        st.write(f" **Why?** Demand is outperforming your current settings.")
        st.write(f" **Adjustment:** Increase Reorder Point by **+{abs(rop_change):.0f} units**.")
        
    elif rop_drift < -0.10:
        st.warning(f"**ACTION: REDUCE STOCK LEVELS**")
        st.write(f" **Why?** You are holding 'Ghost Stock' for sales that aren't happening.")
        st.write(f" **Adjustment:** Lower Reorder Point by **-{abs(rop_change):.0f} units**.")
        st.write(f" **Benefit:** This will release tied-up capital and improve turnover.")
        
    else:
        st.success(f"**ACTION: MAINTAIN CURRENT POLICY**")
        st.write(" **Why?** Your current baseline is perfectly aligned with the market.")
# --- ROW 3: COST PROXY ---
with st.expander("View Financial Impact"):
    hold_cost = 0.01
    penalty_cost = 1.0
    total_cost = transparent_cost_proxy(pair_demand, hold_cost, penalty_cost)
    st.write(f"**Baseline Total Cost:** €{total_cost:,.2f}")
    st.caption(f"(Calculated with €{hold_cost} holding/unit/day and €{penalty_cost} stockout penalty)")


