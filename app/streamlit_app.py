from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.backtest import simulate_inventory_path
from src.data_loading import load_parquet_dataset
from src.demo_helpers import plot_policy_comparison, selector_options
from src.metrics import CostProxyConfig
from src.policy_adaptive import PolicySearchConfig, recommend_policy_by_cost_proxy
from src.preprocessing import build_pair_level_panel, clean_daily_demand, normalize_policy_config


st.set_page_config(page_title="Policy Explorer", layout="wide")


def plot_cost_breakdown(
    baseline_row: pd.Series,
    recommendation_row: pd.Series,
) -> go.Figure:
    categories = [
        "Service",
        "Holding",
        "Perishability",
        "Redistribution",
    ]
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
        yaxis_title="Cost Proxy",
    )
    return fig


def plot_inventory_replay(sim_df: pd.DataFrame, pair_history: pd.DataFrame) -> go.Figure:
    plot_df = sim_df.merge(
        pair_history[["day_index", "date", "demand_qty"]],
        on="day_index",
        how="left",
    ).sort_values("day_index")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["date"],
            y=plot_df["sim_stock_qty"],
            name="Simulated stock",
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
    stockout_days = plot_df.loc[plot_df["sim_stockout_flag"] == 1]
    if not stockout_days.empty:
        fig.add_trace(
            go.Scatter(
                x=stockout_days["date"],
                y=stockout_days["sim_stock_qty"],
                name="Stockout",
                mode="markers",
                marker=dict(color="red", size=8, symbol="x"),
            )
        )
    fig.update_layout(
        height=360,
        margin=dict(l=20, r=20, t=30, b=20),
        hovermode="x unified",
        yaxis_title="Units",
    )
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
) -> pd.DataFrame:
    cost_config = CostProxyConfig(
        stockout_penalty_multiplier=stockout_penalty_multiplier,
        holding_rate_per_day=holding_rate_per_day,
        perishability_base_weight=perishability_base_weight,
        fixed_transfer_cost=fixed_transfer_cost,
        variable_cost_per_ton_km=variable_cost_per_ton_km,
        isolation_penalty_weight=isolation_penalty_weight,
    )
    search_config = PolicySearchConfig()
    recommendations = recommend_policy_by_cost_proxy(
        pair_level_panel=pair_level_panel,
        search_config=search_config,
        cost_config=cost_config,
    )
    return recommendations


def build_policy_frame(
    pair_row: pd.Series,
    reorder_point_column: str,
    safety_stock_column: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "warehouse_id": pair_row["warehouse_id"],
                "sku_id": pair_row["sku_id"],
                "initial_stock_units": pair_row["initial_stock_units"],
                "lead_time_days": pair_row["inbound_lead_time_days_median"],
                "reorder_point_units": pair_row[reorder_point_column],
                "safety_stock_units": pair_row[safety_stock_column],
            }
        ]
    )


try:
    project_data = load_project_data()
except Exception as exc:
    st.error(f"Error loading project data: {exc}")
    st.stop()

pair_level_panel = project_data["pair_level_panel"]
daily_demand_clean = project_data["daily_demand_clean"]

st.title("Policy Explorer")
st.caption("Hybrid inventory policy optimization with service, holding, perishability, and redistribution costs")

st.sidebar.header("Policy Objective")
stockout_penalty_multiplier = st.sidebar.slider("Stockout penalty multiplier", 1.0, 10.0, 5.0, 0.5)
holding_rate_per_day = st.sidebar.slider("Holding rate per day", 0.0005, 0.01, 0.002, 0.0005, format="%.4f")
perishability_base_weight = st.sidebar.slider("Perishability base weight", 5.0, 60.0, 30.0, 1.0)
fixed_transfer_cost = st.sidebar.slider("Fixed transfer cost", 0.0, 10.0, 2.0, 0.5)
variable_cost_per_ton_km = st.sidebar.slider("Variable cost per ton-km", 0.0, 1.0, 0.2, 0.05)
isolation_penalty_weight = st.sidebar.slider("Isolation penalty weight", 0.0, 2.0, 0.5, 0.1)

recommendations = compute_recommendations(
    pair_level_panel=pair_level_panel,
    stockout_penalty_multiplier=stockout_penalty_multiplier,
    holding_rate_per_day=holding_rate_per_day,
    perishability_base_weight=perishability_base_weight,
    fixed_transfer_cost=fixed_transfer_cost,
    variable_cost_per_ton_km=variable_cost_per_ton_km,
    isolation_penalty_weight=isolation_penalty_weight,
)

analysis_panel = pair_level_panel.merge(recommendations, on=["warehouse_id", "sku_id"], how="left")

st.sidebar.header("Warehouse / SKU")
warehouses, skus = selector_options(analysis_panel)
selected_wh = st.sidebar.selectbox("Select warehouse", warehouses)
selected_sku = st.sidebar.selectbox("Select SKU", skus)

selected_row = analysis_panel.loc[
    (analysis_panel["warehouse_id"] == selected_wh) & (analysis_panel["sku_id"] == selected_sku)
].iloc[0]

pair_history = daily_demand_clean.loc[
    (daily_demand_clean["warehouse_id"] == selected_wh) & (daily_demand_clean["sku_id"] == selected_sku)
].copy()

baseline_policy = build_policy_frame(
    pair_row=selected_row,
    reorder_point_column="reorder_point_units",
    safety_stock_column="safety_stock_units",
)
recommended_policy = build_policy_frame(
    pair_row=selected_row,
    reorder_point_column="recommended_reorder_point_units",
    safety_stock_column="recommended_safety_stock_units",
)

baseline_sim = simulate_inventory_path(pair_history, baseline_policy)
recommended_sim = simulate_inventory_path(pair_history, recommended_policy)

st.subheader(f"Analysis for {selected_wh} / {selected_sku}")

top_metrics = st.columns(4)
top_metrics[0].metric(
    "Expected cost improvement",
    f"{selected_row['expected_total_cost_proxy_improvement']:.2f}",
    delta=f"{selected_row['expected_total_cost_proxy_improvement']:.2f}",
)
top_metrics[1].metric(
    "Baseline total cost proxy",
    f"{selected_row['baseline_total_cost_proxy']:.2f}",
)
top_metrics[2].metric(
    "Recommended total cost proxy",
    f"{selected_row['recommended_total_cost_proxy']:.2f}",
)
top_metrics[3].metric(
    "Isolation factor",
    f"{selected_row['baseline_warehouse_isolation_factor']:.2f}",
    help="Higher means stockouts are more penalized because the warehouse is harder to replenish.",
)

context_cols = st.columns(4)
context_cols[0].metric("Average daily demand", f"{selected_row['avg_demand_qty']:.2f}")
context_cols[1].metric("Demand volatility", f"{selected_row['demand_std_qty']:.2f}")
context_cols[2].metric("Lead time (median days)", f"{selected_row['inbound_lead_time_days_median']:.1f}")
context_cols[3].metric("Median inbound distance", f"{selected_row['inbound_distance_km_median']:.1f} km")

st.write("### Policy comparison")
policy_cols = st.columns(2)
with policy_cols[0]:
    st.plotly_chart(
        plot_policy_comparison(
            selected_row["safety_stock_units"],
            selected_row["recommended_safety_stock_units"],
            "Safety stock target",
        ),
        use_container_width=True,
    )
with policy_cols[1]:
    st.plotly_chart(
        plot_policy_comparison(
            selected_row["reorder_point_units"],
            selected_row["recommended_reorder_point_units"],
            "Reorder trigger",
        ),
        use_container_width=True,
    )

st.write("### Cost breakdown")
st.plotly_chart(plot_cost_breakdown(selected_row, selected_row), use_container_width=True)

breakdown_table = pd.DataFrame(
    [
        {
            "component": "Service",
            "baseline": selected_row["baseline_service_cost"],
            "recommended": selected_row["recommended_service_cost"],
        },
        {
            "component": "Holding",
            "baseline": selected_row["baseline_holding_cost"],
            "recommended": selected_row["recommended_holding_cost"],
        },
        {
            "component": "Perishability",
            "baseline": selected_row["baseline_perishability_risk_cost"],
            "recommended": selected_row["recommended_perishability_risk_cost"],
        },
        {
            "component": "Redistribution",
            "baseline": selected_row["baseline_redistribution_cost"],
            "recommended": selected_row["recommended_redistribution_cost"],
        },
    ]
)
st.dataframe(breakdown_table, hide_index=True, use_container_width=True)

st.write("### Inventory replay")
sim_cols = st.columns(2)
with sim_cols[0]:
    st.caption("Baseline policy replay")
    st.plotly_chart(plot_inventory_replay(baseline_sim, pair_history), use_container_width=True)
with sim_cols[1]:
    st.caption("Recommended policy replay")
    st.plotly_chart(plot_inventory_replay(recommended_sim, pair_history), use_container_width=True)

summary_cols = st.columns(3)
summary_cols[0].metric(
    "Historical stockout rate",
    f"{selected_row['stockout_rate']:.2%}",
)
summary_cols[1].metric(
    "Total unmet demand",
    f"{selected_row['total_unmet_demand_qty']:.0f}",
)
summary_cols[2].metric(
    "Fill-rate proxy",
    f"{selected_row['fill_rate_proxy']:.2%}" if pd.notna(selected_row["fill_rate_proxy"]) else "n/a",
)

with st.expander("Selected pair details"):
    st.dataframe(selected_row.to_frame().reset_index().rename(columns={"index": "field", 0: "value"}), hide_index=True)

with st.expander("Top recommended improvements"):
    top_improvements = analysis_panel.sort_values(
        "expected_total_cost_proxy_improvement", ascending=False
    )[
        [
            "warehouse_id",
            "sku_id",
            "expected_total_cost_proxy_improvement",
            "baseline_total_cost_proxy",
            "recommended_total_cost_proxy",
            "stockout_rate",
            "total_unmet_demand_qty",
        ]
    ].head(20)
    st.dataframe(top_improvements, hide_index=True, use_container_width=True)
