from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import plotly.figure_factory as ff
from src.metrics import run_monte_carlo_simulation

# Note: Keeping simulate_inventory_path as it is used for the "Replay" charts
from src.backtest import simulate_inventory_path
from src.data_loading import load_parquet_dataset
from src.demo_helpers import plot_policy_comparison, selector_options
from src.metrics import CostProxyConfig
from src.policy_adaptive import (
    PolicySearchConfig,
    recommend_policy_by_cost_proxy,
)
from src.preprocessing import build_pair_level_panel, clean_daily_demand, normalize_policy_config

st.set_page_config(page_title="Policy Explorer", layout="wide")

def display_savings_dashboard(selected_row: pd.Series):
    """
    Displays the impact of switching from baseline to adaptive policy.
    """
    st.write("### Cost Proxy Summary")

    baseline_cost = selected_row["baseline_total_cost_proxy"]
    recommended_cost = selected_row["recommended_total_cost_proxy"]
    improvement = selected_row["expected_total_cost_proxy_improvement"]
    active_days = max(float(selected_row.get("active_days", 1.0) or 1.0), 1.0)

    improvement_pct = (improvement / baseline_cost) * 100 if baseline_cost > 0 else 0
    baseline_per_day = baseline_cost / active_days
    recommended_per_day = recommended_cost / active_days
    improvement_per_day = improvement / active_days

    st.caption(
        "These values are cost proxy points, not literal EUR. They are meant for policy comparison only."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        label="Baseline Cost Proxy",
        value=f"{baseline_cost:,.0f}",
    )

    col2.metric(
        label="Recommended Cost Proxy",
        value=f"{recommended_cost:,.0f}",
        delta=f"-{improvement_pct:.1f}%",
        delta_color="normal",
    )

    col3.metric(
        label="Improvement",
        value=f"{improvement:,.0f}",
        help="Reduction in combined service, holding, perishability, and redistribution proxy costs.",
    )
    col4.metric(
        label="Improvement / Active Day",
        value=f"{improvement_per_day:,.1f}",
        help="Proxy improvement normalized by the number of active days for this warehouse-SKU pair.",
    )

    if improvement > 0:
        st.success(
            f"Applying this policy for {selected_row['sku_id']} is expected to improve the cost proxy by "
            f"{improvement:,.0f} points, or about {improvement_per_day:,.1f} per active day."
        )
    else:
        st.info("The current baseline is already near-optimal for this specific pair.")

    st.write("### Production Posture")
    prod_cols = st.columns(3)
    prod_cols[0].metric(
        "Current Production / Day",
        f"{float(selected_row.get('avg_production_qty', selected_row.get('production_rate_per_day', 0.0)) or 0.0):.1f}",
    )
    prod_cols[1].metric(
        "Recommended Production / Day",
        f"{float(selected_row.get('recommended_production_rate_per_day', 0.0) or 0.0):.1f}",
    )
    prod_cols[2].metric(
        "Production Posture",
        str(selected_row.get("production_posture", "maintain_local_production")).replace("_", " ").title(),
    )
    st.caption(str(selected_row.get("production_posture_reason", "")))

def plot_cost_breakdown(
    baseline_row: pd.Series,
    recommendation_row: pd.Series,
) -> go.Figure:
    categories = ["Service", "Holding", "Perishability", "Redistribution"]
    baseline_values = [
        baseline_row["baseline_service_cost"],
        baseline_row["baseline_holding_cost"],
        baseline_row["baseline_perishability_risk_cost"],
        baseline_row["baseline_redistribution_cost"],
    ]
    recommended_values = [
        recommendation_row["recommended_service_cost"],
        recommendation_row["recommended_holding_cost"],
        recommendation_row["recommended_perishability_risk_cost"],
        recommendation_row["recommended_redistribution_cost"],
    ]

    fig = go.Figure(
        data=[
            go.Bar(name="Baseline", x=categories, y=baseline_values, marker_color="#EF553B"),
            go.Bar(name="Recommended", x=categories, y=recommended_values, marker_color="#00CC96"),
        ]
    )
    fig.update_layout(
        barmode="group",
        height=340,
        margin=dict(l=20, r=20, t=30, b=20),
        yaxis_title="Cost Proxy Points",
    )
    return fig

def plot_inventory_replay(sim_df: pd.DataFrame, pair_history: pd.DataFrame) -> go.Figure:
    plot_df = sim_df.merge(
        pair_history[["day_index", "date", "demand_qty"]],
        on="day_index",
        how="left",
    ).sort_values("day_index")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["sim_stock_qty"], name="Simulated stock", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["demand_qty"].fillna(0), name="Demand", line=dict(color="#7f7f7f", dash="dot"), opacity=0.6))
    
    stockout_days = plot_df.loc[plot_df["sim_stockout_flag"] == 1]
    if not stockout_days.empty:
        fig.add_trace(go.Scatter(x=stockout_days["date"], y=stockout_days["sim_stock_qty"], name="Stockout", mode="markers", marker=dict(color="red", size=8, symbol="x")))
    
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=30, b=20), hovermode="x unified", yaxis_title="Units")
    return fig


def plot_observed_inventory(pair_history: pd.DataFrame) -> go.Figure:
    plot_df = pair_history.sort_values("day_index")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["date"],
            y=plot_df["stock_qty"],
            name="Observed stock",
            line=dict(color="#1f77b4"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["date"],
            y=plot_df["demand_qty"].fillna(0),
            name="Demand",
            line=dict(color="#7f7f7f", dash="dot"),
            opacity=0.6,
        )
    )

    stockout_days = plot_df.loc[plot_df["stockout_flag"].fillna(False).astype(bool)]
    if not stockout_days.empty:
        fig.add_trace(
            go.Scatter(
                x=stockout_days["date"],
                y=stockout_days["stock_qty"],
                name="Observed stockout",
                mode="markers",
                marker=dict(color="red", size=8, symbol="x"),
            )
        )

    fig.update_layout(height=360, margin=dict(l=20, r=20, t=30, b=20), hovermode="x unified", yaxis_title="Units")
    return fig

@st.cache_data
def load_project_data() -> dict[str, pd.DataFrame]:
    warehouse_product_config = load_parquet_dataset("warehouse_product_config")
    daily_demand_raw = load_parquet_dataset("daily_demand")
    warehouse_distances = load_parquet_dataset("warehouse_distances")
    products = load_parquet_dataset("products")
    warehouses = load_parquet_dataset("warehouses")

    daily_demand_clean = clean_daily_demand(daily_demand_raw)
    warehouse_product_config_clean = normalize_policy_config(
        warehouse_product_config,
        horizon_end_day=int(daily_demand_raw["day_index"].max()),
    )
    pair_level_panel = build_pair_level_panel(
        daily_demand_clean=daily_demand_clean,
        config_df=warehouse_product_config_clean,
        products_df=products,
        warehouses_df=warehouses,
        warehouse_distances=warehouse_distances,
    )

    return {
        "warehouse_product_config": warehouse_product_config_clean,
        "daily_demand_raw": daily_demand_raw,
        "daily_demand_clean": daily_demand_clean,
        "warehouse_distances": warehouse_distances,
        "products": products,
        "warehouses": warehouses,
        "pair_level_panel": pair_level_panel,
    }

@st.cache_data
def compute_recommendations(
    pair_level_panel: pd.DataFrame,
    stockout_penalty_multiplier: float,
    holding_rate_per_day: float,
    perishability_base_weight: float,
    fixed_transfer_cost: float,
    variable_cost_per_ton_km: float,
    isolation_penalty_weight: float,
    forced_service_level: float = None,  # Add this new parameter
) -> pd.DataFrame:
    cost_config = CostProxyConfig(
        stockout_penalty_multiplier=stockout_penalty_multiplier,
        holding_rate_per_day=holding_rate_per_day,
        perishability_base_weight=perishability_base_weight,
        fixed_transfer_cost=fixed_transfer_cost,
        variable_cost_per_ton_km=variable_cost_per_ton_km,
        isolation_penalty_weight=isolation_penalty_weight,
    )
    
    # If a service level is forced by the operator, we limit the search to that value
    search_config = PolicySearchConfig(
        service_levels=(forced_service_level,) if forced_service_level else (0.90, 0.95, 0.975, 0.99)
    )

    return recommend_policy_by_cost_proxy(
        pair_level_panel=pair_level_panel,
        search_config=search_config,
        cost_config=cost_config,
    )


def build_policy_frame(pair_row: pd.Series, reorder_point_column: str, safety_stock_column: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "warehouse_id": pair_row["warehouse_id"],
        "sku_id": pair_row["sku_id"],
        "initial_stock_units": pair_row["initial_stock_units"],
        "lead_time_days": pair_row["inbound_lead_time_days_median"],
        "reorder_point_units": pair_row[reorder_point_column],
        "safety_stock_units": pair_row[safety_stock_column],
    }])

# --- APP EXECUTION ---
try:
    project_data = load_project_data()
except Exception as exc:
    st.error(f"Error loading project data: {exc}")
    st.stop()

pair_level_panel = project_data["pair_level_panel"]
daily_demand_clean = project_data["daily_demand_clean"]
warehouse_distances = project_data["warehouse_distances"]

st.title("Policy Explorer")
st.caption("Hybrid inventory policy optimization with service, holding, perishability, and redistribution costs")

# Sidebar

st.sidebar.header("Operator Control")
target_service_level = st.sidebar.slider(
    "Target Service Level", 
    min_value=0.90, 
    max_value=0.999, 
    value=0.98, 
    step=0.005,
    help="Higher service levels reduce stockouts but increase holding costs."
)

st.sidebar.header("Policy Objective")
stockout_penalty_multiplier = st.sidebar.slider(
    "Stockout penalty multiplier",
    min_value=1.0,
    max_value=200.0,
    value=10.0,
    step=5.0,
    help="Relative weight of unmet demand in the cost proxy. This is not a literal euro penalty.",
)
holding_rate_per_day = st.sidebar.slider("Holding rate per day", 0.0005, 0.01, 0.002, 0.0005, format="%.4f")
perishability_base_weight = st.sidebar.slider("Perishability base weight", 5.0, 60.0, 30.0, 1.0)
fixed_transfer_cost = st.sidebar.slider("Fixed transfer cost", 0.0, 10.0, 2.0, 0.5)
variable_cost_per_ton_km = st.sidebar.slider("Variable cost per ton-km", 0.0, 1.0, 0.2, 0.05)
isolation_penalty_weight = st.sidebar.slider("Isolation penalty weight", 0.0, 2.0, 0.5, 0.1)

# Logic
recommendations = compute_recommendations(
    pair_level_panel=pair_level_panel,
    stockout_penalty_multiplier=stockout_penalty_multiplier,
    holding_rate_per_day=holding_rate_per_day,
    perishability_base_weight=perishability_base_weight,
    fixed_transfer_cost=fixed_transfer_cost,
    variable_cost_per_ton_km=variable_cost_per_ton_km,
    isolation_penalty_weight=isolation_penalty_weight,
    forced_service_level=target_service_level
)

analysis_panel = pair_level_panel.merge(recommendations, on=["warehouse_id", "sku_id"], how="left")

st.sidebar.header("Warehouse / SKU")
warehouses, skus = selector_options(analysis_panel)
selected_wh = st.sidebar.selectbox("Select warehouse", warehouses)
selected_sku = st.sidebar.selectbox("Select SKU", skus)

# --- DEFINING SELECTED_ROW ---
selected_row = analysis_panel.loc[
    (analysis_panel["warehouse_id"] == selected_wh) & (analysis_panel["sku_id"] == selected_sku)
].iloc[0]

# --- CALLING DASHBOARD (Now defined and correctly placed) ---
st.subheader(f"Analysis for {selected_wh} / {selected_sku}")
display_savings_dashboard(selected_row)

# The rest of the original visualization logic
pair_history = daily_demand_clean.loc[
    (daily_demand_clean["warehouse_id"] == selected_wh) & (daily_demand_clean["sku_id"] == selected_sku)
].copy()

recommended_policy = build_policy_frame(selected_row, "recommended_reorder_point_units", "recommended_safety_stock_units")

recommended_sim = simulate_inventory_path(pair_history, recommended_policy)

# Contextual metrics
context_cols = st.columns(4)
context_cols[0].metric("Average daily demand", f"{selected_row['avg_demand_qty']:.2f}")
context_cols[1].metric("Demand volatility", f"{selected_row['demand_std_qty']:.2f}")
context_cols[2].metric("Lead time (median days)", f"{selected_row['inbound_lead_time_days_median']:.1f}")
context_cols[3].metric("Median inbound distance", f"{selected_row['inbound_distance_km_median']:.1f} km")

st.write("### Policy comparison")
policy_cols = st.columns(2)
with policy_cols[0]:
    st.plotly_chart(plot_policy_comparison(selected_row["safety_stock_units"], selected_row["recommended_safety_stock_units"], "Safety stock target"), width="stretch")
with policy_cols[1]:
    st.plotly_chart(plot_policy_comparison(selected_row["reorder_point_units"], selected_row["recommended_reorder_point_units"], "Reorder trigger"), width="stretch")

st.write("### Cost breakdown")
st.plotly_chart(plot_cost_breakdown(selected_row, selected_row), width="stretch")

st.write("### Inventory replay")
sim_cols = st.columns(2)
with sim_cols[0]:
    st.caption("Observed historical stock")
    st.plotly_chart(plot_observed_inventory(pair_history), width="stretch", key="baseline_chart")
with sim_cols[1]:
    st.caption("Recommended policy replay")
    st.plotly_chart(plot_inventory_replay(recommended_sim, pair_history), width="stretch", key="recommended_chart")



st.write("### Monte Carlo Risk Simulation")
st.caption("Approximate short-horizon stress test based on daily demand draws and trigger-to-target policy logic.")

monte_carlo_horizon_days = st.slider(
    "Monte Carlo horizon (days)",
    min_value=7,
    max_value=30,
    value=14,
    step=1,
)

if st.button("Run Monte Carlo Analysis"):
    # Run simulation for the recommended policy
    prob, paths = run_monte_carlo_simulation(
        avg_demand=selected_row["avg_demand_qty"],
        std_dev=selected_row["demand_std_qty"],
        r_point=selected_row["recommended_reorder_point_units"],
        s_stock=selected_row["recommended_safety_stock_units"],
        lead_time_days=selected_row["inbound_lead_time_days_median"],
        horizon_days=monte_carlo_horizon_days,
    )
    
    m_col1, m_col2 = st.columns([1, 2])
    
    with m_col1:
        st.metric("Simulated Stockout Risk", f"{prob:.2%}")
        if prob > 0.05:
            st.warning("Risk is above 5%. Consider increasing Service Level.")
        else:
            st.success("Policy is robust against simulated volatility.")
            
    with m_col2:
        fig = ff.create_distplot([paths], ["Ending Inventory"], show_hist=True, show_rug=False)
        fig.add_vline(
            x=0.0,
            line_dash="dash",
            line_color="red",
            annotation_text="Zero stock",
        )
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, width="stretch")
