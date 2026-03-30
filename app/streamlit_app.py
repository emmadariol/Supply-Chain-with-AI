from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.figure_factory as ff
import streamlit as st

# --- SYSTEM PATH SETUP ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
SAVED_DAILY_DEMAND_PATH = OUTPUT_TABLE_DIR / "daily_demand_clean.parquet"
SAVED_PAIR_PANEL_PATH = OUTPUT_TABLE_DIR / "pair_level_panel.parquet"
SAVED_DEPLOYED_RECS_PATH = OUTPUT_TABLE_DIR / "integrated_milp_deployed_recommendations.parquet"
SAVED_SELECTED_CONFIG_PATH = OUTPUT_TABLE_DIR / "integrated_milp_selected_config.json"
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
    "enforce_route_fixed_costs": True,
}

# --- PROJECT IMPORTS ---
from src.metrics import CostProxyConfig, run_monte_carlo_simulation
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

def _is_likely_cumulative(series: pd.Series) -> bool:
    """Heuristic to detect if a series is cumulative (e.g., ERP meter readings)."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 5: return False
    diffs = s.diff().dropna()
    return float((diffs >= 0).mean()) >= 0.97 and float(s.iloc[-1] - s.iloc[0]) > 0

def _to_daily_increments(series: pd.Series) -> pd.Series:
    """Convert cumulative counters to daily delta values."""
    s = pd.to_numeric(series, errors="coerce")
    inc = s.diff()
    if len(inc) > 0:
        inc.iloc[0] = s.iloc[0] if pd.notna(s.iloc[0]) else 0.0
    return inc.fillna(0.0).clip(lower=0.0)

def _prepare_pair_history_for_plot(pair_history: pd.DataFrame, initial_stock_units: float) -> tuple[pd.DataFrame, list[str]]:
    """Clean history and reconstruct inventory if cumulative data is detected."""
    plot_df = pair_history.sort_values("day_index").copy()
    cumulative_cols: list[str] = []
    stock_is_cumulative = "stock_qty" in plot_df.columns and _is_likely_cumulative(plot_df["stock_qty"])

    for col in ["production_qty", "received_qty", "shipped_to_network_qty"]:
        should_convert_flow = (
            col in plot_df.columns
            and (_is_likely_cumulative(plot_df[col]) or stock_is_cumulative)
        )
        if should_convert_flow:
            cumulative_cols.append(col)
            plot_df[col] = _to_daily_increments(plot_df[col])

    if stock_is_cumulative:
        cumulative_cols.append("stock_qty")
        reconstructed = []
        curr = max(float(initial_stock_units), 0.0)
        for _, row in plot_df.iterrows():
            prod = float(row.get("production_qty", 0.0) or 0.0)
            recv = float(row.get("received_qty", 0.0) or 0.0)
            ship = float(row.get("shipped_to_network_qty", 0.0) or 0.0)
            demand = max(float(row.get("demand_qty", 0.0) or 0.0), 0.0)
            unmet = max(float(row.get("unmet_demand_qty", 0.0) or 0.0), 0.0)
            sales = max(demand - unmet, 0.0)
            curr = max(curr + prod + recv - ship - sales, 0.0)
            reconstructed.append(curr)
        plot_df["stock_qty_plot"] = reconstructed
    else:
        plot_df["stock_qty_plot"] = plot_df["stock_qty"]
    return plot_df, cumulative_cols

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
def compute_baseline_summary(
    panel: pd.DataFrame,
    demand: pd.DataFrame,
    n_jobs: int = 1,
    conserve_network_flows: bool = True,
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
        conserve_network_flows=conserve_network_flows,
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
    milp_relative_gap: float,
    enforce_route_fixed_costs: bool,
    n_jobs: int = 1,
    conserve_network_flows: bool = True,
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
        mip_relative_gap=float(milp_relative_gap),
        enforce_route_fixed_costs=bool(enforce_route_fixed_costs),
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
        conserve_network_flows=conserve_network_flows,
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
    milp_relative_gap: float,
    enforce_route_fixed_costs: bool,
    conserve_network_flows: bool = True,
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
        mip_relative_gap=float(milp_relative_gap),
        enforce_route_fixed_costs=bool(enforce_route_fixed_costs),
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
        conserve_network_flows=conserve_network_flows,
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

def display_savings_dashboard(selected_row: pd.Series):
    """Summarizes the main before/after impact."""
    st.subheader("1. Overall Impact")
    
    b_cost = _row_float(selected_row, "baseline_total_cost_proxy", 0.0)
    r_cost = _row_float(selected_row, "recommended_total_cost_proxy", 0.0)
    cost_delta_pct = ((r_cost - b_cost) / b_cost) * 100 if b_cost > 0 else 0.0

    c1, c2 = st.columns(2)
    c1.metric(
        "Baseline Estimated Cost (€)",
        f"€{b_cost:,.0f}",
        help="Model objective cost proxy used by the optimization layer (not replay-realized cost).",
    )
    c2.metric(
        "Deployed Estimated Cost (€)",
        f"€{r_cost:,.0f}",
        delta=f"{cost_delta_pct:+.1f}%",
        delta_color="inverse",
        help="Model objective cost proxy used by optimization (based on MILP horizon), not the replay trajectory.",
    )
    st.caption("These are optimization-objective proxy costs, not replay-realized P&L.")

    with st.expander("More detail"):
        f1, f2, f3 = st.columns(3)
        f1.metric("Suggested Import / Day", f"{_row_float(selected_row, 'recommended_import_qty_per_day', 0.0):.1f}")
        f2.metric("Suggested Export / Day", f"{_row_float(selected_row, 'recommended_export_qty_per_day', 0.0):.1f}")
        f3.metric("Posture", str(selected_row.get("production_posture", "N/A")).replace("_", " ").title())
        st.caption("Import/export values are advisory only and are not enforced in replay or deployed policy.")

def display_suggested_policy(selected_row: pd.Series, warehouses_df: pd.DataFrame | None = None):
    """Summarizes the policy the operator should use."""
    st.subheader("2. Recommended Operating Policy")
    
    r_rop = _row_float(selected_row, "recommended_reorder_point_units", 0.0)
    r_ss = _row_float(selected_row, "recommended_safety_stock_units", 0.0)
    r_prod = _row_float(selected_row, "recommended_production_rate_per_day", 0.0)
    r_import = _row_float(selected_row, "recommended_import_qty_per_day", 0.0)
    r_export = _row_float(selected_row, "recommended_export_qty_per_day", 0.0)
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
    
    # Production posture section
    production_posture = str(selected_row.get("production_posture", "")).lower()
    production_reason = str(selected_row.get("production_posture_reason", ""))
    st.info(
        f"**Production Strategy:** {str(selected_row.get('production_posture', 'Unknown')).replace('_', ' ').title()}\n\n"
        f"{production_reason}"
    )
    
    st.caption("Reorder point, safety stock, and production are enforced. Import/export guidance below is advisory only.")

    # Display daily import need and import source
    if r_import > 0 or "import" in production_posture or "no_local_production" in production_posture:
        import_info = f"**Suggested Daily Import Need:** {r_import:.1f} units/day"
        source_wh = _row_scalar(selected_row, "recommended_import_source_warehouse")
        lead_time = _row_float(selected_row, "source_lead_time_days", np.nan)
        distance = _row_float(selected_row, "source_distance_km", np.nan)
        
        if pd.notna(source_wh) and warehouses_df is not None and not warehouses_df.empty:
            source_wh_info = warehouses_df.loc[warehouses_df["warehouse_id"] == source_wh]
            if not source_wh_info.empty:
                wh_name = source_wh_info.iloc[0].get("name", str(source_wh))
                wh_city = source_wh_info.iloc[0].get("city", "")
                location_str = f"{wh_name} ({wh_city})" if wh_city else wh_name
                
                import_info += f"\n\n **Primary Import Source:** {location_str}"
                if not pd.isna(lead_time):
                    import_info += f" | Lead Time: {lead_time:.1f} days"
                if not pd.isna(distance):
                    import_info += f" | Distance: {distance:.0f} km"
        
        st.info(import_info)
    
    if r_export > 0:
        st.success(f"Suggested export capacity: {r_export:.1f} units/day to support network demands.")
    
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
    inbound = pd.to_numeric(sim_df.get("sim_policy_import_arrivals_qty", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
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
    import_qty=None,
    export_qty=None,
    import_lead_time=None,
    include_advisory_network_controls: bool = False,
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
    if include_advisory_network_controls:
        policy_row["recommended_import_qty_per_day"] = (
            np.nan if import_qty is None else float(import_qty)
        )
        policy_row["recommended_export_qty_per_day"] = (
            np.nan if export_qty is None else float(export_qty)
        )
        policy_row["policy_import_lead_time_days"] = (
            np.nan if import_lead_time is None else float(import_lead_time)
        )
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
default_conserve_network_flows = True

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
default_milp_gap = float(selected_policy_config.get("milp_relative_gap", 0.01))
default_enforce_route_fixed_costs = bool(selected_policy_config.get("enforce_route_fixed_costs", True))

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
milp_gap = default_milp_gap
enforce_route_fixed_costs = default_enforce_route_fixed_costs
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
    st.sidebar.caption(f"MILP relative gap: {milp_gap:.3f}")
    st.sidebar.caption(f"Enforce fixed route costs: {'on' if enforce_route_fixed_costs else 'off'}")
else:
    st.sidebar.subheader("Advanced Parameters")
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
    milp_gap = st.sidebar.slider(
        "MILP relative gap",
        min_value=0.0,
        max_value=0.2,
        step=0.005,
        value=default_milp_gap,
        key="adv_milp_gap",
    )
    replay_n_jobs = default_replay_n_jobs
    enforce_route_fixed_costs = st.sidebar.toggle(
        "Enforce fixed route costs",
        value=default_enforce_route_fixed_costs,
        key="adv_enforce_route_fixed_costs",
    )

    target_service_level_for_solver = target_sl if enforce_service_constraint else None
    run_advanced = st.sidebar.button(
        "Run Advanced Optimization",
        type="primary",
        use_container_width=True,
    )

    baseline_summary = compute_baseline_summary(
        panel=data["panel"],
        demand=data["demand"],
        n_jobs=replay_n_jobs,
        conserve_network_flows=default_conserve_network_flows,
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
        round(float(milp_gap), 6),
        bool(enforce_route_fixed_costs),
        int(replay_n_jobs),
        bool(default_conserve_network_flows),
    )
    has_cached_advanced = "advanced_deployed_recs" in st.session_state
    cached_signature = st.session_state.get("advanced_signature")
    signature_changed = cached_signature != signature
    precomputed_available = SAVED_DEPLOYED_RECS_PATH.exists()

    if run_advanced or (not has_cached_advanced and not precomputed_available):
        with st.spinner("Running integrated MILP + replay validation..."):
            deployed_recs = compute_advanced_deployed_recommendations(
                panel=data["panel"],
                demand=data["demand"],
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
                milp_relative_gap=milp_gap,
                enforce_route_fixed_costs=enforce_route_fixed_costs,
                n_jobs=replay_n_jobs,
                conserve_network_flows=default_conserve_network_flows,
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

stale_artifact_marker = "Applied minimum local production floor for active-demand pair."
selected_reason = str(_row_scalar(selected_row, "production_posture_reason", ""))
if run_mode == "Fast mode (precomputed)" and stale_artifact_marker in selected_reason:
    with st.spinner("Refreshing selected SKU recommendation with current policy engine..."):
        refreshed_sku = recompute_single_sku_deployed_recommendations(
            panel=data["panel"],
            demand=data["demand"],
            distances=data["distances"],
            sku_id=str(sel_sku),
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
            milp_relative_gap=milp_gap,
            enforce_route_fixed_costs=enforce_route_fixed_costs,
            conserve_network_flows=default_conserve_network_flows,
        )
    refreshed_row = refreshed_sku.loc[
        (refreshed_sku["warehouse_id"] == sel_wh) & (refreshed_sku["sku_id"] == sel_sku)
    ]
    if not refreshed_row.empty:
        refreshed_series = refreshed_row.iloc[0]
        for col, value in refreshed_series.items():
            selected_row[col] = value
        st.info("Selected pair was recomputed live because fast-mode artifact was generated with an older production-floor rule.")

pair_history = data["demand"].loc[
    (data["demand"]["warehouse_id"] == sel_wh) & (data["demand"]["sku_id"] == sel_sku)
].copy()
if pair_history.empty:
    st.warning("No historical records available for this warehouse-SKU pair.")
    st.stop()

pair_history, _ = _prepare_pair_history_for_plot(
    pair_history,
    float(_row_scalar(selected_row, "initial_stock_units", 0.0)),
)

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
    conserve_network_flows=default_conserve_network_flows,
)
base_sim = simulate_inventory_path(
    pair_history,
    base_pol_df,
    conserve_network_flows=default_conserve_network_flows,
)
rk = summarize_simulation_kpis(rec_sim, pair_history)
bk = summarize_simulation_kpis(base_sim, pair_history)
active_row = selected_row.copy()
keep_baseline_policy = str(_row_scalar(active_row, "deployment_status", "accepted")) == "baseline_retained"
deployed_sim = base_sim if keep_baseline_policy else rec_sim
deployed_k = bk if keep_baseline_policy else rk
delta_stockout_days = deployed_k["stockout_days"] - bk["stockout_days"]
delta_unmet_qty = deployed_k["total_unmet_qty"] - bk["total_unmet_qty"]
delta_fill_rate = deployed_k["fill_rate"] - bk["fill_rate"]
delta_avg_stock = deployed_k["avg_inventory"] - bk["avg_inventory"]
unit_cost = _row_float(active_row, "unit_cost_eur", 0.0)
unit_weight_kg = _row_float(active_row, "unit_weight_kg", 0.0)
baseline_distance_km = _row_float(active_row, "inbound_distance_km_median", 0.0)
recommended_distance_km = _row_float(active_row, "source_distance_km", np.nan)
if np.isnan(recommended_distance_km):
    recommended_distance_km = baseline_distance_km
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
    distance_km=recommended_distance_km,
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
display_savings_dashboard(active_row)
baseline_proxy_cost = _row_float(active_row, "baseline_total_cost_proxy", 0.0)
deployed_proxy_cost = _row_float(active_row, "recommended_total_cost_proxy", 0.0)
inventory_expansion = (
    (deployed_k["avg_inventory"] / bk["avg_inventory"])
    if bk["avg_inventory"] > 1e-9
    else (float("inf") if deployed_k["avg_inventory"] > 0 else 1.0)
)
if (
    deployed_proxy_cost < baseline_proxy_cost * 0.8
    and inventory_expansion >= 2.0
):
    st.warning(
        "Proxy cost and replay trajectory are diverging for this pair: replay inventory is much higher while "
        "the optimization proxy is lower. Prioritize replay metrics here and re-run notebook artifacts with the latest code."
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
st.info("Left chart shows actual historical data from dataset. Right chart shows replay simulation under the displayed deployed policy.")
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
            _row_float(active_row, "recommended_reorder_point_units", 0.0),
            _row_float(active_row, "recommended_safety_stock_units", 0.0),
            "Deployed Policy Replay (Simulated)",
        ),
        width="stretch",
    )

st.divider()

# SECTION 4: MONTE CARLO RISK & SCENARIO ANALYSIS
st.subheader("4. Quantifying Uncertainty: Stress Test & Confidence Intervals")
st.caption("Monte Carlo simulation over 1000 paths to quantify stockout risk and visualize inventory confidence intervals.")

mc_c1, mc_c2 = st.columns([1, 3])

with mc_c1:
    mc_days = st.slider("Forecast Horizon (Days)", 7, 30, 14)
    # Scenario analysis slider: -30% to +50% demand shock
    demand_shock = st.slider("Demand Shock Scenario (%)", -30, 50, 0, step=5, help="Simulate a sudden increase/decrease in average demand.") / 100.0
    
    run_mc = st.button("Run Risk Assessment", type="primary", use_container_width=True)

if run_mc:
    # Shock the demand parameters for scenario analysis
    base_demand = _row_float(active_row, "avg_demand_qty", 0.0)
    scenario_demand = base_demand * (1.0 + demand_shock)
    scenario_std = _row_float(active_row, "demand_std_qty", 0.0) * (1.0 + demand_shock)

    prob, paths = run_monte_carlo_simulation(
        scenario_demand,
        scenario_std,
        _row_float(active_row, "recommended_reorder_point_units", 0.0),
        _row_float(active_row, "recommended_safety_stock_units", 0.0),
        _row_float(active_row, "inbound_lead_time_days_median", 1.0),
        mc_days,
    )
    
    with mc_c1:
        st.metric("Probability of Stockout", f"{prob:.2%}", delta=f"Demand Shock: {demand_shock*100:+.0f}%", delta_color="off")
        if prob > 0.05:
            st.warning("High risk detected. Consider increasing Safety Stock.")
        else:
            st.success("Risk within acceptable bounds.")
            
    with mc_c2:
        # Confidence Intervals (10th, 50th, 90th percentile)
        paths_array = np.array(paths)
        p10 = np.percentile(paths_array, 10, axis=0)
        p50 = np.percentile(paths_array, 50, axis=0) # Median
        p90 = np.percentile(paths_array, 90, axis=0)
        days_x = list(range(1, mc_days + 1))

        fig_mc = go.Figure()
        

        # Upper bound P90 
        fig_mc.add_trace(go.Scatter(
            x=days_x, y=p90, mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'
        ))
        # Lower bound P10 with fill to P90
        fig_mc.add_trace(go.Scatter(
            x=days_x, y=p10, mode='lines', line=dict(width=0),
            fill='tonexty', fillcolor='rgba(0, 204, 150, 0.2)', 
            name='80% Confidence Interval (P10-P90)'
        ))
        # Median trajectory P50
        fig_mc.add_trace(go.Scatter(
            x=days_x, y=p50, mode='lines', line=dict(color='#00CC96', width=3), 
            name='Median Projected Inventory'
        ))

        fig_mc.add_hline(y=0, line_dash="dash", line_color="#D62728", annotation_text="Stockout Line")
        fig_mc.update_layout(
            height=350, margin=dict(l=10, r=10, t=30, b=10),
            xaxis_title="Days into Future",
            yaxis_title="Simulated Inventory Level",
            hovermode="x unified",
            legend=dict(orientation="h", y=1.15)
        )
        st.plotly_chart(fig_mc, width="stretch")