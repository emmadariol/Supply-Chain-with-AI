from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import random
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.figure_factory as ff
import streamlit as st

# --- GLOBAL SETTINGS ---
random.seed(42)
np.random.seed(42)


# --- SYSTEM PATH SETUP ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
OUTPUT_OPTIMIZATION_DIR = PROJECT_ROOT / "outputs" / "optimization"
SAVED_DAILY_DEMAND_PATH = OUTPUT_TABLE_DIR / "daily_demand_clean.parquet"
SAVED_PAIR_PANEL_PATH = OUTPUT_TABLE_DIR / "pair_level_panel.parquet"
SAVED_DEPLOYED_RECS_PATH = OUTPUT_TABLE_DIR / "integrated_milp_deployed_recommendations.parquet"
SAVED_BACKTEST_COMPARISON_PATH = OUTPUT_TABLE_DIR / "integrated_milp_backtest_comparison.parquet"
SAVED_SELECTED_CONFIG_PATH = OUTPUT_TABLE_DIR / "integrated_milp_selected_config.json"
NEW_SOURCING_RECOMMENDATION_PATH = OUTPUT_OPTIMIZATION_DIR / "new_sourcing_recommendation.csv"
PREPROCESSING_SCOPE_PATH = OUTPUT_TABLE_DIR / "preprocessing_scope.json"
ADVANCED_MODE_HISTORY_DAYS = 30
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

DEFAULT_PRECOMPUTED_MILP_CONFIG = {
    "policy_mode": "integrated_milp_precomputed",
    "target_service_level": 0.98,
    "stockout_penalty_multiplier": 10.0,
    "holding_rate_per_day": 0.002,
    "fixed_transfer_cost": 2.0,
    "variable_cost_per_ton_km": 0.2,
    "minimum_transfer_qty": 1.0,
    "isolation_penalty_weight": 0.5,
    "lead_time_normalizer_days": 3.0,
    "distance_normalizer_km": 400.0,
    "milp_horizon_days": 28,
    "milp_time_limit_seconds": 20.0,
    "milp_relative_gap": 0.01,
    "random_seed": 42,
}

# --- PROJECT IMPORTS ---
from src.metrics import (
    CostProxyConfig,
    run_inventory_monte_carlo,
)
from src.backtest import (
    apply_replay_acceptance_filter,
    build_policy_frame_from_panel,
    compare_policy_backtests,
    compare_policy_to_baseline_summary,
    simulate_inventory_path,
    summarize_policy_simulation,
)
from src.data_loading import load_parquet_dataset
from src.demo_helpers import plot_policy_comparison, selector_options
from src.policy_adaptive import IntegratedMILPConfig, recommend_policy_by_integrated_milp
from src.preprocessing import build_pair_level_panel, clean_daily_demand, normalize_policy_config

# --- PAGE CONFIG ---
st.set_page_config(page_title="Policy Explorer", layout="wide")

# --- DATA UTILITIES (The "Tidy" Logic) ---

def _row_scalar(row: pd.Series, key: str, default=np.nan):
    """Return a scalar value from a row even when duplicate labels yield a Series."""
    value = row.get(key, default)
    if value is default:
        for alt_key in (f"{key}_x", f"{key}_y", f"{key}_baseline_src", f"{key}_rec_src"):
            if alt_key in row.index:
                value = row.get(alt_key, default)
                break
    if isinstance(value, pd.Series):
        if value.empty: return default
        non_null = value.dropna()
        return non_null.iloc[0] if not non_null.empty else value.iloc[0]
    return value


def _row_float(row: pd.Series, key: str, default: float = 0.0) -> float:
    """Safely coerce a row field to float, even with duplicate-label Series values."""
    value = _row_scalar(row, key, default)
    coerced = pd.to_numeric(pd.Series([value]), errors="coerce").fillna(default).iloc[0]
    return float(coerced)

# --- DATA CACHING ---

@st.cache_data
def load_project_data(prefer_saved_artifacts: bool = True):
    distances = load_parquet_dataset("warehouse_distances")
    warehouses_df = load_parquet_dataset("warehouses")

    if prefer_saved_artifacts and SAVED_DAILY_DEMAND_PATH.exists() and SAVED_PAIR_PANEL_PATH.exists():
        clean_demand = pd.read_parquet(SAVED_DAILY_DEMAND_PATH)
        panel = pd.read_parquet(SAVED_PAIR_PANEL_PATH)
        config = pd.DataFrame()
    else:
        raw_demand = load_parquet_dataset("daily_demand")
        clean_demand = clean_daily_demand(raw_demand)
        config_raw = load_parquet_dataset("warehouse_product_config")
        config = normalize_policy_config(config_raw, horizon_end_day=int(raw_demand["day_index"].max()))
        panel = build_pair_level_panel(
            daily_demand_clean=clean_demand,
            config_df=config,
            products_df=load_parquet_dataset("products"),
            warehouses_df=warehouses_df,
            warehouse_distances=distances,
        )

    return {
        "panel": panel, 
        "demand": clean_demand, 
        "distances": distances,
        "raw_config": config,
        "warehouses": warehouses_df
    }


@st.cache_data
def recent_demand_window(demand: pd.DataFrame, history_days: int) -> pd.DataFrame:
    if demand.empty:
        return demand.copy()
    history_days = max(int(history_days), 1)
    day_index = pd.to_numeric(demand["day_index"], errors="coerce")
    if day_index.dropna().empty:
        return demand.copy()
    max_day = int(day_index.dropna().max())
    min_day = max_day - history_days + 1
    return demand.loc[day_index >= min_day].copy()


@st.cache_data
def load_saved_deployed_recommendations() -> pd.DataFrame:
    return pd.read_parquet(SAVED_DEPLOYED_RECS_PATH)


@st.cache_data
def load_saved_selected_policy_config() -> dict[str, float]:
    config = DEFAULT_PRECOMPUTED_MILP_CONFIG.copy()
    if SAVED_SELECTED_CONFIG_PATH.exists():
        loaded = json.loads(SAVED_SELECTED_CONFIG_PATH.read_text())
        if isinstance(loaded, dict):
            config.update(loaded)
    return config


@st.cache_data
def load_artifact_version_info() -> pd.DataFrame:
    artifact_specs = [
        ("daily_demand_clean", SAVED_DAILY_DEMAND_PATH),
        ("pair_level_panel", SAVED_PAIR_PANEL_PATH),
        ("deployed_recommendations", SAVED_DEPLOYED_RECS_PATH),
        ("backtest_comparison", SAVED_BACKTEST_COMPARISON_PATH),
        ("selected_config", SAVED_SELECTED_CONFIG_PATH),
        ("preprocessing_scope", PREPROCESSING_SCOPE_PATH),
    ]
    rows: list[dict[str, object]] = []
    for artifact_name, path in artifact_specs:
        exists = path.exists()
        mtime = (
            pd.Timestamp(path.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M:%S")
            if exists
            else "missing"
        )
        rows.append(
            {
                "artifact": artifact_name,
                "path": str(path.name),
                "exists": bool(exists),
                "modified_at": mtime,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data
def load_sourcing_recommendations() -> pd.DataFrame:
    return pd.read_csv(NEW_SOURCING_RECOMMENDATION_PATH)


@st.cache_data
def compute_baseline_summary(
    panel: pd.DataFrame,
    demand: pd.DataFrame,
    n_jobs: int = 1,
) -> pd.DataFrame:
    baseline_policy = build_policy_frame_from_panel(
        panel,
        reorder_point_col="reorder_point_units",
        safety_stock_col="safety_stock_units",
    )
    baseline_sim = simulate_inventory_path(
        demand,
        baseline_policy,
        n_jobs=n_jobs,
    )
    return summarize_policy_simulation(baseline_sim, demand).rename(
        columns={
            "simulated_stockout_days": "baseline_stockout_days",
            "simulated_unmet_qty": "baseline_unmet_qty",
            "simulated_avg_inventory": "baseline_avg_inventory",
            "simulated_total_import_arrivals": "baseline_total_import_arrivals",
            "simulated_total_replenishment_arrivals": "baseline_total_replenishment_arrivals",
            "simulated_fill_rate": "baseline_fill_rate",
        }
    )


@st.cache_data
def compute_advanced_deployed_recommendations(
    panel: pd.DataFrame,
    demand: pd.DataFrame,
    distances: pd.DataFrame,
    baseline_summary: pd.DataFrame,
    target_service_level: float | None,
    stockout_penalty: float,
    holding_rate: float,
    fixed_transfer_cost: float,
    variable_cost_per_ton_km: float,
    minimum_transfer_qty: float,
    isolation_penalty_weight: float,
    lead_time_normalizer_days: float,
    distance_normalizer_km: float,
    milp_horizon_days: int,
    milp_time_limit_seconds: float,
    n_jobs: int = 1,
) -> pd.DataFrame:
    cost_config = CostProxyConfig(
        stockout_penalty_multiplier=float(stockout_penalty),
        holding_rate_per_day=float(holding_rate),
        fixed_transfer_cost=float(fixed_transfer_cost),
        variable_cost_per_ton_km=float(variable_cost_per_ton_km),
        minimum_transfer_qty=float(minimum_transfer_qty),
        isolation_penalty_weight=float(isolation_penalty_weight),
        lead_time_normalizer_days=float(lead_time_normalizer_days),
        distance_normalizer_km=float(distance_normalizer_km),
    )
    milp_config = IntegratedMILPConfig(
        horizon_days=int(milp_horizon_days),
        time_limit_seconds=float(milp_time_limit_seconds),
    )

    recommendations = recommend_policy_by_integrated_milp(
        pair_level_panel=panel,
        daily_demand=demand,
        warehouse_distances=distances,
        cost_config=cost_config,
        milp_config=milp_config,
        target_service_level=target_service_level,
        n_jobs=n_jobs,
    )

    recommended_panel = panel.merge(recommendations, on=["warehouse_id", "sku_id"], how="left")
    recommended_policy = build_policy_frame_from_panel(
        recommended_panel,
        reorder_point_col="recommended_reorder_point_units",
        safety_stock_col="recommended_safety_stock_units",
        production_rate_col="recommended_production_rate_per_day",
    )

    _, comparison = compare_policy_to_baseline_summary(
        daily_demand=demand,
        baseline_summary=baseline_summary,
        recommended_policy=recommended_policy,
        n_jobs=n_jobs,
    )
    return apply_replay_acceptance_filter(
        pair_level_panel=panel,
        recommendations=recommendations,
        comparison=comparison,
    )


@st.cache_data
def recompute_single_sku_deployed_recommendations(
    panel: pd.DataFrame,
    demand: pd.DataFrame,
    distances: pd.DataFrame,
    sku_id: str,
    target_service_level: float | None,
    stockout_penalty: float,
    holding_rate: float,
    fixed_transfer_cost: float,
    variable_cost_per_ton_km: float,
    minimum_transfer_qty: float,
    isolation_penalty_weight: float,
    lead_time_normalizer_days: float,
    distance_normalizer_km: float,
    milp_horizon_days: int,
    milp_time_limit_seconds: float,
) -> pd.DataFrame:
    """Fast-mode rescue path: recompute one SKU with current code to avoid stale artifacts."""
    sku_panel = panel.loc[panel["sku_id"] == sku_id].copy()
    sku_demand = demand.loc[demand["sku_id"] == sku_id].copy()
    if sku_panel.empty or sku_demand.empty:
        return pd.DataFrame()

    cost_config = CostProxyConfig(
        stockout_penalty_multiplier=float(stockout_penalty),
        holding_rate_per_day=float(holding_rate),
        fixed_transfer_cost=float(fixed_transfer_cost),
        variable_cost_per_ton_km=float(variable_cost_per_ton_km),
        minimum_transfer_qty=float(minimum_transfer_qty),
        isolation_penalty_weight=float(isolation_penalty_weight),
        lead_time_normalizer_days=float(lead_time_normalizer_days),
        distance_normalizer_km=float(distance_normalizer_km),
    )
    milp_config = IntegratedMILPConfig(
        horizon_days=int(milp_horizon_days),
        time_limit_seconds=float(milp_time_limit_seconds),
    )

    recommendations = recommend_policy_by_integrated_milp(
        pair_level_panel=sku_panel,
        daily_demand=sku_demand,
        warehouse_distances=distances,
        cost_config=cost_config,
        milp_config=milp_config,
        target_service_level=target_service_level,
        n_jobs=1,
    )
    if recommendations.empty:
        return recommendations

    recommended_panel = sku_panel.merge(recommendations, on=["warehouse_id", "sku_id"], how="left")
    baseline_policy = build_policy_frame_from_panel(
        sku_panel,
        reorder_point_col="reorder_point_units",
        safety_stock_col="safety_stock_units",
    )
    recommended_policy = build_policy_frame_from_panel(
        recommended_panel,
        reorder_point_col="recommended_reorder_point_units",
        safety_stock_col="recommended_safety_stock_units",
        production_rate_col="recommended_production_rate_per_day",
    )
    _, _, comparison = compare_policy_backtests(
        daily_demand=sku_demand,
        baseline_policy=baseline_policy,
        recommended_policy=recommended_policy,
        n_jobs=1,
    )
    return apply_replay_acceptance_filter(
        pair_level_panel=sku_panel,
        recommendations=recommendations,
        comparison=comparison,
    )

# --- VISUALIZATION HELPERS ---

def plot_cost_breakdown(
    row: pd.Series,
    baseline_override: dict[str, float] | None = None,
    recommended_override: dict[str, float] | None = None,
) -> go.Figure:
    """Compares baseline vs recommended cost components."""
    categories = ["Service", "Holding", "Redistribution"]
    baseline_service = _row_float(row, "baseline_service_cost", 0.0)
    baseline_holding = _row_float(row, "baseline_holding_cost", 0.0)
    baseline_redistribution = _row_float(row, "baseline_redistribution_cost", 0.0)
    recommended_service = _row_float(row, "recommended_service_cost", 0.0)
    recommended_holding = _row_float(row, "recommended_holding_cost", 0.0)
    recommended_redistribution = _row_float(row, "recommended_redistribution_cost", 0.0)
    if baseline_override is not None:
        baseline_service = float(baseline_override.get("service", baseline_service))
        baseline_holding = float(baseline_override.get("holding", baseline_holding))
        baseline_redistribution = float(baseline_override.get("redistribution", baseline_redistribution))
    if recommended_override is not None:
        recommended_service = float(recommended_override.get("service", recommended_service))
        recommended_holding = float(recommended_override.get("holding", recommended_holding))
        recommended_redistribution = float(recommended_override.get("redistribution", recommended_redistribution))
    baseline = [
        baseline_service,
        baseline_holding,
        baseline_redistribution,
    ]
    recommended = [
        recommended_service,
        recommended_holding,
        recommended_redistribution,
    ]

    fig = go.Figure(data=[
        go.Bar(name="Baseline", x=categories, y=baseline, marker_color="#EF553B"),
        go.Bar(name="Recommended", x=categories, y=recommended, marker_color="#00CC96")
    ])
    fig.update_layout(barmode="group", height=350, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Estimated Cost (€)")
    return fig

def plot_inventory_replay(
    sim_df: pd.DataFrame,
    pair_history: pd.DataFrame,
    r_point: float,
    s_stock: float,
    title: str,
) -> go.Figure:
    """Replay chart: historical demand + simulated inventory under displayed policy."""
    history_cols = ["day_index", "date", "demand_qty"]
    plot_df = sim_df.merge(pair_history[history_cols], on="day_index", how="left")
    fig = go.Figure()
    
    # Demand as light bars
    fig.add_trace(go.Bar(x=plot_df["date"], y=plot_df["demand_qty"], name="Daily Demand", marker_color="rgba(180, 180, 180, 0.3)"))

    # Simulated inventory under selected policy
    fig.add_trace(
        go.Scatter(
            x=plot_df["date"],
            y=plot_df["sim_stock_qty"],
            name="Simulated Inventory (Policy)",
            line=dict(color="#1f77b4", width=2.5),
        )
    )

    stockout_points = plot_df.loc[pd.to_numeric(plot_df["sim_stockout_flag"], errors="coerce").fillna(0).gt(0)].copy()
    if not stockout_points.empty:
        fig.add_trace(
            go.Scatter(
                x=stockout_points["date"],
                y=stockout_points["sim_stock_qty"],
                name="Replay Stockout",
                mode="markers",
                showlegend=False,
                marker=dict(color="#D62728", size=9, symbol="x"),
                hovertemplate="Date=%{x}<br>Inventory=%{y}<extra>Replay Stockout</extra>",
            )
        )
    
    # Horizontal Policy Lines (The requested "bars")
    fig.add_hline(y=r_point, line_dash="dash", line_color="#FF7F0E", annotation_text=f"ROP: {r_point:.0f}")
    fig.add_hline(y=s_stock, line_dash="dot", line_color="#D62728", annotation_text=f"SS: {s_stock:.0f}")

    fig.update_layout(title=title, height=400, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified", legend=dict(orientation="h", y=1.1))
    return fig


def plot_actual_history(
    pair_history: pd.DataFrame,
    title: str,
) -> go.Figure:
    """Historical chart from dataset only: demand + actual inventory (+ stockout markers)."""
    plot_df = pair_history.sort_values("day_index").copy()
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=plot_df["date"],
            y=plot_df["demand_qty"],
            name="Daily Demand (History)",
            marker_color="rgba(180, 180, 180, 0.3)",
        )
    )

    stock_col = "stock_qty_plot" if "stock_qty_plot" in plot_df.columns else "stock_qty"
    if stock_col in plot_df.columns:
        fig.add_trace(
            go.Scatter(
                x=plot_df["date"],
                y=plot_df[stock_col],
                name="Actual Inventory (History)",
                line=dict(color="#1f77b4", width=2.5),
            )
        )

    if stock_col in plot_df.columns:
        stockout_mask = pd.Series(False, index=plot_df.index)
        if "stockout_flag" in plot_df.columns:
            stockout_mask = stockout_mask | plot_df["stockout_flag"].fillna(False).astype(bool)
        if "unmet_demand_qty" in plot_df.columns:
            stockout_mask = stockout_mask | pd.to_numeric(
                plot_df["unmet_demand_qty"], errors="coerce"
            ).fillna(0.0).gt(0.0)
        stockout_mask = stockout_mask | (
            pd.to_numeric(plot_df["demand_qty"], errors="coerce").fillna(0.0).gt(0.0)
            & pd.to_numeric(plot_df[stock_col], errors="coerce").fillna(0.0).le(0.0)
        )
        stockouts = plot_df.loc[stockout_mask].copy()
        if not stockouts.empty:
            fig.add_trace(
                go.Scatter(
                    x=stockouts["date"],
                    y=stockouts[stock_col],
                    name="Actual Stockout (History)",
                    mode="markers",
                    showlegend=False,
                    marker=dict(color="#D62728", size=9, symbol="x"),
                )
            )

    fig.update_layout(
        title=title,
        height=400,
        margin=dict(l=10, r=10, t=50, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.1),
    )
    return fig


def _latest_observed_inventory(pair_history: pd.DataFrame, fallback: float) -> float:
    for stock_col in ["stock_qty_plot", "stock_qty"]:
        if stock_col in pair_history.columns:
            stock_series = pd.to_numeric(pair_history[stock_col], errors="coerce").dropna()
            if not stock_series.empty:
                return max(float(stock_series.iloc[-1]), 0.0)
    return max(float(fallback), 0.0)


def _build_future_axis(pair_history: pd.DataFrame, horizon_days: int) -> tuple[list[object], str]:
    if "date" in pair_history.columns:
        history_dates = pd.to_datetime(pair_history["date"], errors="coerce").dropna()
        if not history_dates.empty:
            future_dates = pd.date_range(
                start=history_dates.iloc[-1] + pd.Timedelta(days=1),
                periods=horizon_days,
                freq="D",
            )
            return future_dates.to_pydatetime().tolist(), "Future Date"
    return list(range(1, horizon_days + 1)), "Days Ahead"


@st.cache_data(show_spinner=False)
def compute_monte_carlo_forecast(
    *,
    demand_history: tuple[float, ...],
    avg_demand: float,
    std_dev: float,
    reorder_point_units: float,
    safety_stock_units: float,
    lead_time_days: float,
    horizon_days: int,
    iterations: int,
    random_seed: int,
    sampling_method: str,
    block_size: int,
    starting_inventory: float,
    production_rate_per_day: float,
    demand_multiplier: float,
) -> dict[str, object]:
    history = np.asarray(demand_history, dtype=float) * max(float(demand_multiplier), 0.0)
    return run_inventory_monte_carlo(
        avg_demand=avg_demand * max(float(demand_multiplier), 0.0),
        std_dev=std_dev * max(float(demand_multiplier), 0.0),
        r_point=reorder_point_units,
        s_stock=safety_stock_units,
        lead_time_days=lead_time_days,
        horizon_days=horizon_days,
        iterations=iterations,
        random_seed=random_seed,
        demand_history=history,
        sampling_method=sampling_method,
        block_size=block_size,
        starting_inventory=starting_inventory,
        production_rate_per_day=production_rate_per_day,
    )


def plot_monte_carlo_inventory_forecast(
    daily_summary: pd.DataFrame,
    x_axis: list[object],
    *,
    reorder_point_units: float,
    title: str,
) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=daily_summary["inventory_p90"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=daily_summary["inventory_p10"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(0, 204, 150, 0.20)",
            name="80% interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=daily_summary["inventory_p50"],
            mode="lines",
            line=dict(color="#00CC96", width=3),
            name="Median inventory",
        )
    )

    fig.add_hline(
        y=reorder_point_units,
        line_dash="dash",
        line_color="#FF7F0E",
        annotation_text=f"ROP {reorder_point_units:.0f}",
    )
    fig.update_layout(
        title=title,
        height=380,
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis_title="Inventory Units",
        hovermode="x unified",
        legend=dict(orientation="h", y=1.12),
    )
    return fig

def display_savings_dashboard(
    selected_row: pd.Series,
    *,
    deployed_cost_override: float | None = None,
    deployed_cost_label: str = "Deployed Estimated Cost (€)",
):
    """Summarizes the main before/after impact."""
    st.subheader("1. Overall Impact")
    
    b_cost = _row_float(selected_row, "baseline_total_cost_proxy", 0.0)
    deployed_cost = (
        float(deployed_cost_override)
        if deployed_cost_override is not None
        else _row_float(selected_row, "recommended_total_cost_proxy", 0.0)
    )
    cost_delta_pct = ((deployed_cost - b_cost) / b_cost) * 100 if b_cost > 0 else 0.0

    c1, c2 = st.columns(2)
    c1.metric(
        "Baseline Estimated Cost (€)",
        f"€{b_cost:,.0f}",
        help="Model objective cost proxy used by the optimization layer (not replay-realized cost).",
    )
    c2.metric(
        deployed_cost_label,
        f"€{deployed_cost:,.0f}",
        delta=f"{cost_delta_pct:+.1f}%",
        delta_color="inverse",
        help="Model objective cost proxy used by optimization (based on MILP horizon), not the replay trajectory.",
    )
    st.caption("These are optimization-objective proxy costs, not replay-realized P&L.")

def display_suggested_policy(selected_row: pd.Series, warehouses_df: pd.DataFrame | None = None):
    """Summarizes the policy the operator should use."""
    st.subheader("2. Recommended Operating Policy")
    
    r_rop = _row_float(selected_row, "recommended_reorder_point_units", 0.0)
    r_ss = _row_float(selected_row, "recommended_safety_stock_units", 0.0)
    r_prod = _row_float(selected_row, "recommended_production_rate_per_day", 0.0)
    current_prod = _row_float(selected_row, "avg_production_qty", 0.0)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Reorder Point (ROP)", f"{r_rop:.0f}")
    p2.metric("Safety Stock (SS)", f"{r_ss:.0f}")
    with p3:
        st.metric("Current Production Rate", f"{current_prod:.1f}")
        st.caption("units/day (actual)", help="Your current average daily production")
    with p4:
        st.metric("Suggested Production Rate", f"{r_prod:.1f}")
        st.caption("units/day (recommended)", help="What the model recommends")
    
    st.caption("These are the main settings the operator should use for this warehouse-SKU pair.")

def summarize_simulation_kpis(sim_df, pair_history):
    merged = sim_df.merge(pair_history[["day_index", "demand_qty"]], on="day_index", how="left")
    total_d = float(merged["demand_qty"].fillna(0).sum())
    total_u = float(merged["sim_unmet_qty"].fillna(0).sum())
    return {
        "stockout_days": float(merged["sim_stockout_flag"].fillna(0).sum()),
        "total_unmet_qty": total_u,
        "avg_inventory": float(merged["sim_stock_qty"].fillna(0).mean()),
        "fill_rate": 1.0 - (total_u / total_d) if total_d > 0 else 1.0
    }


def compute_replay_cost_components(
    sim_df: pd.DataFrame,
    *,
    unit_cost_eur: float,
    unit_weight_kg: float,
    stockout_penalty_multiplier: float,
    holding_rate_per_day: float,
    fixed_transfer_cost: float,
    variable_cost_per_ton_km: float,
    distance_km: float,
    isolation_factor: float,
) -> dict[str, float]:
    """Replay-based service/holding/redistribution cost components for one pair."""
    unmet_qty = float(pd.to_numeric(sim_df.get("sim_unmet_qty", 0.0), errors="coerce").fillna(0.0).sum())
    service_cost = (
        unmet_qty
        * max(float(unit_cost_eur), 0.0)
        * max(float(stockout_penalty_multiplier), 0.0)
        * max(float(isolation_factor), 1.0)
    )

    stock_units_days = float(pd.to_numeric(sim_df.get("sim_stock_qty", 0.0), errors="coerce").fillna(0.0).sum())
    holding_cost = (
        stock_units_days
        * max(float(unit_cost_eur), 0.0)
        * max(float(holding_rate_per_day), 0.0)
    )

    outbound = pd.to_numeric(sim_df.get("sim_shipped_to_network_qty", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    policy_inbound = pd.to_numeric(
        sim_df.get("sim_policy_import_arrivals_qty", 0.0),
        errors="coerce",
    ).fillna(0.0).clip(lower=0.0)
    observed_inbound = pd.to_numeric(
        sim_df.get("sim_observed_received_qty", 0.0),
        errors="coerce",
    ).fillna(0.0).clip(lower=0.0)
    inbound = policy_inbound + observed_inbound
    transfer_units = float(outbound.sum() + inbound.sum())
    transfer_events = float(outbound.gt(0.0).sum() + inbound.gt(0.0).sum())
    variable_cost = (
        transfer_units
        * max(float(unit_weight_kg), 0.0)
        / 1000.0
        * max(float(distance_km), 0.0)
        * max(float(variable_cost_per_ton_km), 0.0)
    )
    redistribution_cost = transfer_events * max(float(fixed_transfer_cost), 0.0) + variable_cost

    return {
        "service": float(service_cost),
        "holding": float(holding_cost),
        "redistribution": float(redistribution_cost),
        "total": float(service_cost + holding_cost + redistribution_cost),
    }


def build_policy_frame(
    row,
    rop_key,
    ss_key,
    prod=None,
):
    """Standardized policy frame for simulation engine."""
    policy_row = {
        "warehouse_id": _row_scalar(row, "warehouse_id"),
        "sku_id": _row_scalar(row, "sku_id"),
        "initial_stock_units": _row_scalar(row, "initial_stock_units"),
        "lead_time_days": _row_scalar(row, "inbound_lead_time_days_median"),
        "reorder_point_units": _row_scalar(row, rop_key),
        "safety_stock_units": _row_scalar(row, ss_key),
        "recommended_production_rate_per_day": (
            np.nan if prod is None else float(prod)
        ),
    }
    return pd.DataFrame([policy_row])

# --- APP EXECUTION ---

try:
    selected_policy_config = load_saved_selected_policy_config()
    data = load_project_data(prefer_saved_artifacts=True)
except Exception as e:
    st.error(f"Data Load Error: {e}")
    st.stop()

#
# Keep Streamlit app single-process: ProcessPool workers on macOS spawn child
# interpreters that import this script outside Streamlit runtime, triggering
# "missing ScriptRunContext" warnings/noise.
# Parallel CPU replay remains available in notebooks/CLI pipelines.
default_replay_n_jobs = 1
replay_n_jobs = default_replay_n_jobs
advanced_mode_demand = recent_demand_window(data["demand"], ADVANCED_MODE_HISTORY_DAYS)
active_demand = data["demand"]

# --- SIDEBAR: OPERATOR CONTROLS ---
st.sidebar.title("Operator Controls")
run_mode = st.sidebar.radio(
    "Execution Mode",
    options=["Fast mode (precomputed)", "Advanced mode (live)"],
    index=0,
)

default_target_sl = float(selected_policy_config.get("target_service_level", 0.98))
default_stockout_p = float(selected_policy_config.get("stockout_penalty_multiplier", 10.0))
default_hold_rate = float(selected_policy_config.get("holding_rate_per_day", 0.002))
default_fixed_transfer_cost = float(selected_policy_config.get("fixed_transfer_cost", 2.0))
default_variable_cost_km = float(selected_policy_config.get("variable_cost_per_ton_km", 0.2))
default_minimum_transfer_qty = float(selected_policy_config.get("minimum_transfer_qty", 1.0))
default_isolation_penalty = float(selected_policy_config.get("isolation_penalty_weight", 0.5))
default_lead_time_normalizer_days = float(selected_policy_config.get("lead_time_normalizer_days", 3.0))
default_distance_normalizer_km = float(selected_policy_config.get("distance_normalizer_km", 400.0))
default_milp_horizon_days = int(selected_policy_config.get("milp_horizon_days", 28))
default_milp_time_limit = float(selected_policy_config.get("milp_time_limit_seconds", 20.0))

target_sl = default_target_sl
stockout_p = default_stockout_p
hold_rate = default_hold_rate
fixed_transfer_cost = default_fixed_transfer_cost
variable_cost_km = default_variable_cost_km
minimum_transfer_qty = default_minimum_transfer_qty
isolation_penalty = default_isolation_penalty
lead_time_normalizer_days = default_lead_time_normalizer_days
distance_normalizer_km = default_distance_normalizer_km
milp_horizon_days = default_milp_horizon_days
milp_time_limit = default_milp_time_limit
target_service_level_for_solver: float | None = default_target_sl

st.sidebar.markdown("---")
if run_mode == "Fast mode (precomputed)":
    if not SAVED_DEPLOYED_RECS_PATH.exists():
        st.error(
            f"Fast mode requires precomputed file not found: {SAVED_DEPLOYED_RECS_PATH}"
        )
        st.stop()

    deployed_recs = load_saved_deployed_recommendations()
    st.sidebar.subheader("Precomputed Parameters")
    st.sidebar.caption("Policy engine: Integrated MILP")
    st.sidebar.caption(f"Service-level constraint: {'on' if target_service_level_for_solver is not None else 'off'}")
    st.sidebar.caption(f"Target service level: {target_sl:.3f}")
    st.sidebar.caption(f"Stockout penalty: {stockout_p:.1f}")
    st.sidebar.caption(f"Holding rate/day: {hold_rate:.4f}")
    st.sidebar.caption(f"Fixed transfer cost: {fixed_transfer_cost:.1f}")
    st.sidebar.caption(f"Variable cost per ton-km: {variable_cost_km:.2f}")
    st.sidebar.caption(f"Minimum transfer qty: {minimum_transfer_qty:.1f}")
    st.sidebar.caption(f"Isolation penalty: {isolation_penalty:.2f}")
    st.sidebar.caption(f"Lead-time normalizer days: {lead_time_normalizer_days:.1f}")
    st.sidebar.caption(f"Distance normalizer km: {distance_normalizer_km:.1f}")
    st.sidebar.caption(f"MILP horizon days: {milp_horizon_days}")
    st.sidebar.caption(f"MILP time limit (sec): {milp_time_limit:.1f}")
else:
    st.sidebar.subheader("Advanced Parameters")
    st.sidebar.caption(
        f"Advanced mode runs live optimization and replay on the most recent {ADVANCED_MODE_HISTORY_DAYS} days."
    )
    enforce_service_constraint = st.sidebar.toggle(
        "Enforce service-level constraint",
        value=True,
        key="adv_enforce_service_constraint",
        help="When enabled, the MILP enforces fill-rate target with a strict constraint (with internal relaxed fallback).",
    )
    target_sl = st.sidebar.slider(
        "Target service level",
        min_value=0.90,
        max_value=0.999,
        step=0.005,
        value=default_target_sl,
        key="adv_target_service_level",
        disabled=not enforce_service_constraint,
    )
    stockout_p = st.sidebar.slider(
        "Stockout penalty",
        min_value=1.0,
        max_value=200.0,
        step=1.0,
        value=default_stockout_p,
        key="adv_stockout_penalty",
    )
    hold_rate = st.sidebar.slider(
        "Holding rate/day",
        min_value=0.0005,
        max_value=0.02,
        step=0.0005,
        value=default_hold_rate,
        key="adv_holding_rate",
    )
    fixed_transfer_cost = st.sidebar.slider(
        "Fixed transfer cost",
        min_value=0.0,
        max_value=20.0,
        step=0.5,
        value=default_fixed_transfer_cost,
        key="adv_fixed_transfer_cost",
    )
    variable_cost_km = st.sidebar.slider(
        "Variable cost per ton-km",
        min_value=0.0,
        max_value=2.0,
        step=0.05,
        value=default_variable_cost_km,
        key="adv_variable_cost_km",
    )
    minimum_transfer_qty = st.sidebar.slider(
        "Minimum transfer qty",
        min_value=0.1,
        max_value=20.0,
        step=0.1,
        value=default_minimum_transfer_qty,
        key="adv_minimum_transfer_qty",
    )
    isolation_penalty = st.sidebar.slider(
        "Isolation penalty",
        min_value=0.0,
        max_value=3.0,
        step=0.1,
        value=default_isolation_penalty,
        key="adv_isolation_penalty",
    )
    lead_time_normalizer_days = st.sidebar.slider(
        "Lead-time normalizer days",
        min_value=0.5,
        max_value=21.0,
        step=0.5,
        value=default_lead_time_normalizer_days,
        key="adv_lead_time_normalizer_days",
    )
    distance_normalizer_km = st.sidebar.slider(
        "Distance normalizer km",
        min_value=10.0,
        max_value=3000.0,
        step=10.0,
        value=default_distance_normalizer_km,
        key="adv_distance_normalizer_km",
    )
    milp_horizon_days = st.sidebar.slider(
        "MILP horizon days",
        min_value=7,
        max_value=120,
        step=1,
        value=default_milp_horizon_days,
        key="adv_milp_horizon_days",
    )
    milp_time_limit = st.sidebar.slider(
        "MILP time limit (sec)",
        min_value=5.0,
        max_value=120.0,
        step=1.0,
        value=default_milp_time_limit,
        key="adv_milp_time_limit",
    )
    replay_n_jobs = default_replay_n_jobs

    target_service_level_for_solver = target_sl if enforce_service_constraint else None
    run_advanced = st.sidebar.button(
        "Run Advanced Optimization",
        type="primary",
        use_container_width=True,
    )

    baseline_summary = compute_baseline_summary(
        panel=data["panel"],
        demand=advanced_mode_demand,
        n_jobs=replay_n_jobs,
    )

    signature = (
        target_service_level_for_solver,
        round(float(stockout_p), 6),
        round(float(hold_rate), 8),
        round(float(fixed_transfer_cost), 6),
        round(float(variable_cost_km), 6),
        round(float(minimum_transfer_qty), 6),
        round(float(isolation_penalty), 6),
        round(float(lead_time_normalizer_days), 6),
        round(float(distance_normalizer_km), 6),
        int(milp_horizon_days),
        round(float(milp_time_limit), 6),
        int(replay_n_jobs),
    )
    has_cached_advanced = "advanced_deployed_recs" in st.session_state
    cached_signature = st.session_state.get("advanced_signature")
    signature_changed = cached_signature != signature
    precomputed_available = SAVED_DEPLOYED_RECS_PATH.exists()

    if run_advanced or (not has_cached_advanced and not precomputed_available):
        with st.spinner("Running integrated MILP + replay validation..."):
            deployed_recs = compute_advanced_deployed_recommendations(
                panel=data["panel"],
                demand=advanced_mode_demand,
                distances=data["distances"],
                baseline_summary=baseline_summary,
                target_service_level=target_service_level_for_solver,
                stockout_penalty=stockout_p,
                holding_rate=hold_rate,
                fixed_transfer_cost=fixed_transfer_cost,
                variable_cost_per_ton_km=variable_cost_km,
                minimum_transfer_qty=minimum_transfer_qty,
                isolation_penalty_weight=isolation_penalty,
                lead_time_normalizer_days=lead_time_normalizer_days,
                distance_normalizer_km=distance_normalizer_km,
                milp_horizon_days=milp_horizon_days,
                milp_time_limit_seconds=milp_time_limit,
                n_jobs=replay_n_jobs,
            )
        st.session_state["advanced_deployed_recs"] = deployed_recs
        st.session_state["advanced_signature"] = signature
    elif has_cached_advanced:
        deployed_recs = st.session_state["advanced_deployed_recs"]
        if signature_changed:
            st.sidebar.warning("Parameters changed. Click 'Run Advanced Optimization' to recompute.")
    else:
        deployed_recs = load_saved_deployed_recommendations()
        st.sidebar.info("Showing fast precomputed results. Click 'Run Advanced Optimization' to apply current sliders.")
    active_demand = advanced_mode_demand

full_panel = data["panel"].merge(
    deployed_recs,
    on=["warehouse_id", "sku_id"],
    how="inner",
    suffixes=("", "_rec"),
)
if full_panel.empty:
    st.error("No recommendation pairs found after merging selected mode output with policy inputs.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.subheader("Pair Selection")
warehouses, _ = selector_options(full_panel)
sel_wh = st.sidebar.selectbox("Warehouse", warehouses)
sku_options = sorted(
    full_panel.loc[full_panel["warehouse_id"] == sel_wh, "sku_id"].dropna().unique().tolist()
)
sel_sku = st.sidebar.selectbox("SKU", sku_options)

selected_row = full_panel.loc[
    (full_panel["warehouse_id"] == sel_wh) & (full_panel["sku_id"] == sel_sku)
].iloc[0].copy()

pair_history = active_demand.loc[
    (active_demand["warehouse_id"] == sel_wh) & (active_demand["sku_id"] == sel_sku)
].copy()
if pair_history.empty:
    st.warning("No historical records available for this warehouse-SKU pair.")
    st.stop()

pair_history = pair_history.sort_values("day_index").copy()

rec_pol_df = build_policy_frame(
    selected_row,
    "recommended_reorder_point_units",
    "recommended_safety_stock_units",
    prod=_row_float(selected_row, "recommended_production_rate_per_day", np.nan),
)
base_pol_df = build_policy_frame(
    selected_row,
    "reorder_point_units",
    "safety_stock_units",
)

rec_sim = simulate_inventory_path(
    pair_history,
    rec_pol_df,
)
base_sim = simulate_inventory_path(
    pair_history,
    base_pol_df,
)
rk = summarize_simulation_kpis(rec_sim, pair_history)
bk = summarize_simulation_kpis(base_sim, pair_history)
active_row = selected_row.copy()
keep_baseline_policy = str(_row_scalar(active_row, "deployment_status", "accepted")) == "baseline_retained"
deployed_sim = base_sim if keep_baseline_policy else rec_sim
deployed_k = bk if keep_baseline_policy else rk
deployed_rop = (
    _row_float(active_row, "reorder_point_units", 0.0)
    if keep_baseline_policy
    else _row_float(active_row, "recommended_reorder_point_units", 0.0)
)
deployed_ss = (
    _row_float(active_row, "safety_stock_units", 0.0)
    if keep_baseline_policy
    else _row_float(active_row, "recommended_safety_stock_units", 0.0)
)
deployed_prod_rate = (
    _row_float(active_row, "avg_production_qty", 0.0)
    if keep_baseline_policy
    else _row_float(
        active_row,
        "recommended_production_rate_per_day",
        _row_float(active_row, "avg_production_qty", 0.0),
    )
)
deployed_policy_label = "Baseline retained policy" if keep_baseline_policy else "Recommended deployed policy"
deployed_proxy_cost = (
    _row_float(active_row, "baseline_total_cost_proxy", 0.0)
    if keep_baseline_policy
    else _row_float(active_row, "recommended_total_cost_proxy", 0.0)
)
delta_stockout_days = deployed_k["stockout_days"] - bk["stockout_days"]
delta_unmet_qty = deployed_k["total_unmet_qty"] - bk["total_unmet_qty"]
delta_fill_rate = deployed_k["fill_rate"] - bk["fill_rate"]
delta_avg_stock = deployed_k["avg_inventory"] - bk["avg_inventory"]
unit_cost = _row_float(active_row, "unit_cost_eur", 0.0)
unit_weight_kg = _row_float(active_row, "unit_weight_kg", 0.0)
baseline_distance_km = _row_float(active_row, "inbound_distance_km_median", 0.0)
baseline_isolation = max(_row_float(active_row, "baseline_warehouse_isolation_factor", 1.0), 1.0)
deployed_isolation = max(_row_float(active_row, "recommended_warehouse_isolation_factor", baseline_isolation), 1.0)
baseline_replay_costs = compute_replay_cost_components(
    base_sim,
    unit_cost_eur=unit_cost,
    unit_weight_kg=unit_weight_kg,
    stockout_penalty_multiplier=float(stockout_p),
    holding_rate_per_day=float(hold_rate),
    fixed_transfer_cost=float(fixed_transfer_cost),
    variable_cost_per_ton_km=float(variable_cost_km),
    distance_km=baseline_distance_km,
    isolation_factor=baseline_isolation,
)
deployed_replay_costs = compute_replay_cost_components(
    deployed_sim,
    unit_cost_eur=unit_cost,
    unit_weight_kg=unit_weight_kg,
    stockout_penalty_multiplier=float(stockout_p),
    holding_rate_per_day=float(hold_rate),
    fixed_transfer_cost=float(fixed_transfer_cost),
    variable_cost_per_ton_km=float(variable_cost_km),
    distance_km=baseline_distance_km,
    isolation_factor=deployed_isolation,
)

# --- MAIN DASHBOARD LAYOUT ---

st.title("Inventory Policy Explorer")
st.subheader(f"{sel_wh} / {sel_sku}")
st.caption(
    f"Baseline = current policy in the dataset. Deployed = the recommended policy after replay validation. "
    f"This pair has {int(_row_float(active_row, 'active_days', 0.0))} active historical days."
)
if keep_baseline_policy:
    st.warning("Deployed policy fallback active: baseline retained because recommended replay underperformed service metrics.")

# SECTION 1: IMPACT & COSTS
display_savings_dashboard(
    active_row,
    deployed_cost_override=deployed_proxy_cost,
    deployed_cost_label=f"{deployed_policy_label} Cost (€)",
)
st.plotly_chart(
    plot_cost_breakdown(
        active_row,
        baseline_override=baseline_replay_costs,
        recommended_override=deployed_replay_costs,
    ),
    width="stretch",
)
st.caption("All cost components in this chart are replay-based (service, holding, redistribution).")

st.divider()

# SECTION 2: POLICY COMPARISON
display_suggested_policy(active_row, data["warehouses"])
col_p1, col_p2 = st.columns(2)
with col_p1:
    st.plotly_chart(
        plot_policy_comparison(
            _row_float(active_row, "safety_stock_units", 0.0),
            _row_float(active_row, "recommended_safety_stock_units", 0.0),
            "Safety Stock (SS) Target",
        ),
        width="stretch",
    )
with col_p2:
    st.plotly_chart(
        plot_policy_comparison(
            _row_float(active_row, "reorder_point_units", 0.0),
            _row_float(active_row, "recommended_reorder_point_units", 0.0),
            "Reorder Point (ROP) Trigger",
        ),
        width="stretch",
    )

st.divider()

# SECTION 3: REPLAY PROOF
st.subheader("3. Backtest Check")
st.caption("Left: real demand + real inventory history. Right: same historical demand replayed through policy logic, with simulated inventory.")

# Metrics Grid
m_col = st.columns(4)
m_col[0].metric(
    "Replay Stockouts",
    f"{deployed_k['stockout_days']:.0f} days",
    delta=f"{deployed_k['stockout_days']-bk['stockout_days']:.0f}",
    delta_color="inverse",
    help="Number of historical days in the replay where demand was positive and simulated inventory was exhausted.",
)
m_col[1].metric(
    "Replay Unmet Qty",
    f"{deployed_k['total_unmet_qty']:.1f}",
    delta=f"{deployed_k['total_unmet_qty']-bk['total_unmet_qty']:.1f}",
    delta_color="inverse",
    help="Total quantity of demand that the replayed policy could not serve over the historical horizon.",
)
m_col[2].metric(
    "Replay Avg Stock",
    f"{deployed_k['avg_inventory']:.1f}",
    delta=f"{deployed_k['avg_inventory']-bk['avg_inventory']:.1f}",
    delta_color="off",
    help="Average simulated on-hand inventory across the historical replay horizon.",
)
m_col[3].metric(
    "Replay Fill Rate",
    f"{deployed_k['fill_rate']:.2%}",
    delta=f"{deployed_k['fill_rate']-bk['fill_rate']:.2%}",
    help="Share of historical demand served by the replayed policy. Higher is better.",
)

# Automatic policy quality diagnosis with tuning guidance
too_lean = keep_baseline_policy

if too_lean:
    st.error(
        "Recommended policy appears too lean for this pair: service degraded versus baseline."
    )
    if run_mode == "Advanced mode (live)":
        st.caption("Tune advanced sliders and rerun optimization to improve service for this pair.")
    else:
        st.caption(
            "Fast mode is precomputed. Switch to Advanced mode to tune parameters and recompute."
        )
elif (delta_fill_rate >= 0 and delta_stockout_days <= 0 and delta_unmet_qty <= 0 and delta_avg_stock < 0):
    st.success(
        "Recommended policy is efficient for this pair: service is maintained/improved with lower average stock."
    )

# Replay Plots
sim_c1, sim_c2 = st.columns(2)
with sim_c1:
    st.plotly_chart(
        plot_actual_history(
            pair_history,
            "Actual Historical Performance",
        ),
        width="stretch",
    )
with sim_c2:
    st.plotly_chart(
        plot_inventory_replay(
            deployed_sim,
            pair_history,
            deployed_rop,
            deployed_ss,
            f"{deployed_policy_label} Replay",
        ),
        width="stretch",
    )

st.divider()

# SECTION 4: SOURCING RECOMMENDATIONS
st.subheader("4. Sourcing Recommendation by Warehouse-Product")
st.caption("Using the warehouse and SKU selected in the left sidebar, this section shows the sourcing recommendation exactly as stored in the optimization CSV.")

if not NEW_SOURCING_RECOMMENDATION_PATH.exists():
    st.warning(f"Sourcing recommendation file not found: {NEW_SOURCING_RECOMMENDATION_PATH}")
else:
    sourcing_df = load_sourcing_recommendations()
    required_cols = {"warehouse_id", "sku_id", "sourcing_recommendation"}
    if not required_cols.issubset(set(sourcing_df.columns)):
        st.error(
            "Sourcing recommendation file is missing required columns: "
            f"{', '.join(sorted(required_cols))}"
        )
    else:
        selected_sourcing_rows = sourcing_df.loc[
            (sourcing_df["warehouse_id"].astype(str) == str(sel_wh))
            & (sourcing_df["sku_id"].astype(str) == str(sel_sku))
        ].copy()

        if selected_sourcing_rows.empty:
            st.warning(
                f"No sourcing recommendation found for the selected pair: {sel_wh} / {sel_sku}."
            )
        else:
            recommendation_text = str(selected_sourcing_rows.iloc[0]["sourcing_recommendation"])
            st.success(f"Recommended sourcing strategy: {recommendation_text}")

st.divider()

# SECTION 5: MONTE CARLO RISK & SCENARIO ANALYSIS
st.subheader("5. Quantifying Uncertainty: Stress Test & Confidence Intervals")
st.caption(
    "Monte Carlo forecast of future inventory uncertainty for the displayed deployed policy."
)

mc_history = pd.to_numeric(pair_history["demand_qty"], errors="coerce").dropna().clip(lower=0.0)
mc_history_values = mc_history.to_numpy(dtype=float)
mc_history_days = int(mc_history.size)
mc_history_mean = float(mc_history.mean()) if mc_history_days > 0 else _row_float(active_row, "avg_demand_qty", 0.0)
mc_history_std = float(mc_history.std(ddof=0)) if mc_history_days > 1 else 0.0
mc_start_inventory = _latest_observed_inventory(pair_history, deployed_ss)
selected_sampling_method = "bootstrap" if mc_history_days > 0 else "normal"
resolved_sampling_label = (
    f"Historical bootstrap over {mc_history_days} days"
    if selected_sampling_method == "bootstrap"
    else "Normal approximation"
)

mc_c1, mc_c2 = st.columns([1, 3])

with mc_c1:
    st.markdown("**Inputs**")
    mc_days = st.slider("Forecast Horizon (Days)", 7, 30, 21)
    demand_shock = st.slider(
        "Demand Shock Scenario (%)",
        -30,
        50,
        0,
        step=5,
        help="Increase or decrease the sampled demand before simulating future stock.",
    ) / 100.0

    st.caption(
        f"Start stock: {mc_start_inventory:.1f} units\n\n"
        f"Lead time: {_row_float(active_row, 'inbound_lead_time_days_median', 1.0):.1f} days"
    )

mc_result = compute_monte_carlo_forecast(
    demand_history=tuple(float(v) for v in mc_history_values.tolist()),
    avg_demand=mc_history_mean,
    std_dev=mc_history_std,
    reorder_point_units=deployed_rop,
    safety_stock_units=deployed_ss,
    lead_time_days=_row_float(active_row, "inbound_lead_time_days_median", 1.0),
    horizon_days=mc_days,
    iterations=1000,
    random_seed=42,
    sampling_method=selected_sampling_method,
    block_size=1,
    starting_inventory=mc_start_inventory,
    production_rate_per_day=deployed_prod_rate,
    demand_multiplier=(1.0 + demand_shock),
)

mc_summary = mc_result["daily_summary"]
mc_x_axis, mc_x_title = _build_future_axis(pair_history, mc_days)

with mc_c2:
    metric_cols = st.columns(3)
    metric_cols[0].metric(
        "Horizon Stockout Risk",
        f"{mc_result['stockout_probability']:.1%}",
        delta=f"Shock {demand_shock * 100:+.0f}%",
        delta_color="off",
        help="Probability that at least one stockout occurs anywhere in the simulated forecast horizon.",
    )
    metric_cols[1].metric(
        "Expected Fill Rate",
        f"{mc_result['fill_rate_mean']:.1%}",
        help="Average simulated share of future demand served across all Monte Carlo paths.",
    )
    metric_cols[2].metric(
        "Expected Unmet Qty",
        f"{mc_result['expected_unmet_qty']:.1f}",
        help="Average total unmet demand over the forecast horizon.",
    )

    st.caption(f"Demand model: {resolved_sampling_label}.")

    if mc_result["stockout_probability"] >= 0.25:
        st.error("High risk: the deployed policy frequently runs out of stock under simulated demand paths.")
    elif mc_result["stockout_probability"] >= 0.10:
        st.warning("Moderate risk: stockouts are plausible in this horizon. Review the safety stock and lead-time exposure.")
    else:
        st.success("Contained risk: the deployed policy absorbs most sampled demand paths in this horizon.")

    inventory_fig = plot_monte_carlo_inventory_forecast(
        mc_summary,
        mc_x_axis,
        reorder_point_units=deployed_rop,
        title="Projected Inventory Uncertainty",
    )
    inventory_fig.update_xaxes(title_text=mc_x_title)
    st.plotly_chart(inventory_fig, width="stretch")
    st.caption("Green band = 80% interval. Green line = median projected inventory.")

st.divider()

artifact_version_info = load_artifact_version_info()
canonical_artifacts = artifact_version_info.loc[
    artifact_version_info["artifact"].isin(
        ["deployed_recommendations", "backtest_comparison", "selected_config"]
    )
    & artifact_version_info["exists"]
].copy()
artifact_alignment = "aligned"
if not canonical_artifacts.empty and canonical_artifacts["modified_at"].nunique() > 1:
    artifact_alignment = "mismatch"

with st.expander("Artifact Version", expanded=False):
    st.caption(
        f"Canonical artifact status: {artifact_alignment}. "
        "Use this block to verify that saved recommendations, replay output, and selected config were generated together."
    )
    st.dataframe(artifact_version_info, width="stretch", hide_index=True)
