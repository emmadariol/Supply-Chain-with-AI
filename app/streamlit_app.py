from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.figure_factory as ff
import streamlit as st

# --- SYSTEM PATH SETUP ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# --- PROJECT IMPORTS ---
from src.metrics import run_monte_carlo_simulation, CostProxyConfig
from src.backtest import simulate_inventory_path
from src.data_loading import load_parquet_dataset
from src.demo_helpers import plot_policy_comparison, selector_options
from src.policy_adaptive import PolicySearchConfig, recommend_policy_by_cost_proxy
from src.preprocessing import build_pair_level_panel, clean_daily_demand, normalize_policy_config

# --- PAGE CONFIG ---
st.set_page_config(page_title="Policy Explorer", layout="wide")

# --- DATA UTILITIES (The "Tidy" Logic) ---

def _row_scalar(row: pd.Series, key: str, default=np.nan):
    """Return a scalar value from a row even when duplicate labels yield a Series."""
    value = row.get(key, default)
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

    for col in ["production_qty", "received_qty", "shipped_to_network_qty"]:
        if col in plot_df.columns and _is_likely_cumulative(plot_df[col]):
            cumulative_cols.append(col)
            plot_df[col] = _to_daily_increments(plot_df[col])

    if "stock_qty" in plot_df.columns and _is_likely_cumulative(plot_df["stock_qty"]):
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
def load_project_data():
    raw_demand = load_parquet_dataset("daily_demand")
    clean_demand = clean_daily_demand(raw_demand)
    config_raw = load_parquet_dataset("warehouse_product_config")
    config = normalize_policy_config(config_raw, horizon_end_day=int(raw_demand["day_index"].max()))
    
    distances = load_parquet_dataset("warehouse_distances")
    warehouses_df = load_parquet_dataset("warehouses")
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
def compute_recommendations(
    panel: pd.DataFrame,
    distances: pd.DataFrame,
    target_service_level: float,
    stockout_penalty: float,
    holding_rate: float,
    perishability_weight: float,
    fixed_transfer_cost: float,
    variable_cost_per_ton_km: float,
    isolation_penalty_weight: float,
) -> pd.DataFrame:
    return recommend_policy_by_cost_proxy(
        panel,
        PolicySearchConfig(service_levels=(target_service_level,)),
        CostProxyConfig(
            stockout_penalty,
            holding_rate,
            perishability_weight,
            fixed_transfer_cost,
            variable_cost_per_ton_km,
            isolation_penalty_weight,
        ),
        distances,
    )

# --- VISUALIZATION HELPERS ---

def plot_cost_breakdown(row: pd.Series) -> go.Figure:
    """Compares baseline vs recommended cost components."""
    categories = ["Service", "Holding", "Perishability", "Redistribution"]
    baseline = [row["baseline_service_cost"], row["baseline_holding_cost"], 
                row["baseline_perishability_risk_cost"], row["baseline_redistribution_cost"]]
    recommended = [row["recommended_service_cost"], row["recommended_holding_cost"], 
                   row["recommended_perishability_risk_cost"], row["recommended_redistribution_cost"]]

    fig = go.Figure(data=[
        go.Bar(name="Baseline", x=categories, y=baseline, marker_color="#EF553B"),
        go.Bar(name="Recommended", x=categories, y=recommended, marker_color="#00CC96")
    ])
    fig.update_layout(barmode="group", height=350, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Cost Proxy Points")
    return fig

def plot_inventory_replay(
    sim_df: pd.DataFrame,
    pair_history: pd.DataFrame,
    r_point: float,
    s_stock: float,
    title: str,
) -> go.Figure:
    """Tidied replay with background demand bars and horizontal policy lines (The Bars)."""
    plot_df = sim_df.merge(pair_history[["day_index", "date", "demand_qty"]], on="day_index", how="left")
    fig = go.Figure()
    
    # Demand as light bars
    fig.add_trace(go.Bar(x=plot_df["date"], y=plot_df["demand_qty"], name="Daily Demand", marker_color="rgba(180, 180, 180, 0.3)"))
    
    # Inventory line
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["sim_stock_qty"], name="Inventory", line=dict(color="#1f77b4", width=2.5)))
    
    # Horizontal Policy Lines (The requested "bars")
    fig.add_hline(y=r_point, line_dash="dash", line_color="#FF7F0E", annotation_text=f"ROP: {r_point:.0f}")
    fig.add_hline(y=s_stock, line_dash="dot", line_color="#D62728", annotation_text=f"SS: {s_stock:.0f}")

    fig.update_layout(title=title, height=400, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified", legend=dict(orientation="h", y=1.1))
    return fig

def display_savings_dashboard(selected_row: pd.Series):
    """Summarizes the 'Why' - Financial and posture outcomes."""
    st.subheader("I. Strategic Impact & Costs")
    
    b_cost = _row_float(selected_row, "baseline_total_cost_proxy", 0.0)
    r_cost = _row_float(selected_row, "recommended_total_cost_proxy", 0.0)
    imp = _row_float(selected_row, "expected_total_cost_proxy_improvement", 0.0)
    days = max(_row_float(selected_row, "active_days", 1.0), 1.0)
    imp_pct = (imp / b_cost) * 100 if b_cost > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline Proxy", f"{b_cost:,.0f}")
    c2.metric("Recommended Proxy", f"{r_cost:,.0f}", delta=f"-{imp_pct:.1f}%", delta_color="normal")
    c3.metric("Total Improvement", f"{imp:,.0f}")
    c4.metric("Imp / Active Day", f"{imp/days:,.1f}")

    with st.expander("Detailed Redistribution Metrics"):
        f1, f2, f3 = st.columns(3)
        f1.metric("Import / Day", f"{_row_float(selected_row, 'recommended_import_qty_per_day', 0.0):.1f}")
        f2.metric("Export / Day", f"{_row_float(selected_row, 'recommended_export_qty_per_day', 0.0):.1f}")
        f3.metric("Posture", str(selected_row.get("production_posture", "N/A")).replace("_", " ").title())

def display_suggested_policy(selected_row: pd.Series, warehouses_df: pd.DataFrame | None = None):
    """Summarizes the 'What' - The actual inventory parameters, including import suggestions."""
    st.subheader("II. Recommended Inventory Policy")
    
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
    
    # Display daily import need and import source
    if r_import > 0 or "import" in production_posture or "no_local_production" in production_posture:
        import_info = f"**Daily Import Need:** {r_import:.1f} units/day"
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
        st.success(f"✓ This warehouse can export {r_export:.1f} units/day to support network demands.")
    
    st.caption("Use these policy parameters as the primary operational settings for this pair.")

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

def build_policy_frame(row, rop_key, ss_key, prod=None):
    """Standardized policy frame for simulation engine."""
    return pd.DataFrame([{
        "warehouse_id": _row_scalar(row, "warehouse_id"),
        "sku_id": _row_scalar(row, "sku_id"),
        "initial_stock_units": _row_scalar(row, "initial_stock_units"),
        "lead_time_days": _row_scalar(row, "inbound_lead_time_days_median"),
        "reorder_point_units": _row_scalar(row, rop_key),
        "safety_stock_units": _row_scalar(row, ss_key),
        "recommended_production_rate_per_day": prod if prod is not None else float(_row_scalar(row, "recommended_production_rate_per_day", 0.0)),
        "recommended_import_qty_per_day": float(_row_scalar(row, "recommended_import_qty_per_day", 0.0)),
        "recommended_export_qty_per_day": float(_row_scalar(row, "recommended_export_qty_per_day", 0.0)),
    }])

# --- APP EXECUTION ---

try:
    data = load_project_data()
except Exception as e:
    st.error(f"Data Load Error: {e}")
    st.stop()

# --- SIDEBAR: OPERATOR CONTROLS ---
st.sidebar.title("Operator Controls")

# Apply deferred tuning updates before widgets are instantiated.
pending_tuning = st.session_state.pop("pending_tuning", None)
if isinstance(pending_tuning, dict):
    if "target_sl" in pending_tuning:
        st.session_state["target_sl"] = float(pending_tuning["target_sl"])
    if "stockout_p" in pending_tuning:
        st.session_state["stockout_p"] = float(pending_tuning["stockout_p"])

if "target_sl" not in st.session_state:
    st.session_state["target_sl"] = 0.98
if "stockout_p" not in st.session_state:
    st.session_state["stockout_p"] = 10.0

target_sl = st.sidebar.slider(
    "Target Service Level",
    min_value=0.90,
    max_value=0.999,
    value=float(st.session_state["target_sl"]),
    step=0.005,
    key="target_sl",
)
st.sidebar.markdown("---")
st.sidebar.subheader("Cost Proxy Weights")
stockout_p = st.sidebar.slider(
    "Stockout Penalty",
    min_value=1.0,
    max_value=200.0,
    value=float(st.session_state["stockout_p"]),
    step=5.0,
    key="stockout_p",
)
hold_rate = st.sidebar.slider("Holding Rate", 0.0005, 0.01, 0.002, 0.0005)
perish_wt = st.sidebar.slider("Perishability Weight", 5.0, 60.0, 30.0, 1.0)
fixed_transfer_cost = st.sidebar.slider("Fixed Transfer Cost", 0.0, 10.0, 2.0, 0.5)
variable_cost_km = st.sidebar.slider("Variable Cost per Ton-Km", 0.0, 1.0, 0.2, 0.05)
isolation_penalty = st.sidebar.slider("Isolation Penalty", 0.0, 2.0, 0.5, 0.1)

# Execute Recs
recs = compute_recommendations(
    panel=data["panel"],
    distances=data["distances"],
    target_service_level=target_sl,
    stockout_penalty=stockout_p,
    holding_rate=hold_rate,
    perishability_weight=perish_wt,
    fixed_transfer_cost=fixed_transfer_cost,
    variable_cost_per_ton_km=variable_cost_km,
    isolation_penalty_weight=isolation_penalty,
)
full_panel = data["panel"].merge(recs, on=["warehouse_id", "sku_id"], how="left")

# Select SKU
warehouses, skus = selector_options(full_panel)
sel_wh = st.sidebar.selectbox("Warehouse", warehouses)
sel_sku = st.sidebar.selectbox("SKU", skus)

selected_row = full_panel.loc[(full_panel["warehouse_id"] == sel_wh) & (full_panel["sku_id"] == sel_sku)].iloc[0]

# Pre-compute replay diagnostics to decide whether recommended policy should be deployed.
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

rec_pol_df = build_policy_frame(selected_row, "recommended_reorder_point_units", "recommended_safety_stock_units")
base_pol_df = build_policy_frame(selected_row, "reorder_point_units", "safety_stock_units", prod=None)

rec_sim = simulate_inventory_path(pair_history, rec_pol_df)
base_sim = simulate_inventory_path(pair_history, base_pol_df)

rk = summarize_simulation_kpis(rec_sim, pair_history)
bk = summarize_simulation_kpis(base_sim, pair_history)

delta_stockout_days = rk["stockout_days"] - bk["stockout_days"]
delta_unmet_qty = rk["total_unmet_qty"] - bk["total_unmet_qty"]
delta_fill_rate = rk["fill_rate"] - bk["fill_rate"]
delta_avg_stock = rk["avg_inventory"] - bk["avg_inventory"]

keep_baseline_policy = (
    (delta_stockout_days > 0)
    or (delta_unmet_qty > 0)
    or (delta_fill_rate < -0.005)
)

active_row = selected_row.copy()
if keep_baseline_policy:
    active_row["recommended_reorder_point_units"] = _row_float(selected_row, "reorder_point_units", 0.0)
    active_row["recommended_safety_stock_units"] = _row_float(selected_row, "safety_stock_units", 0.0)
    active_row["recommended_production_rate_per_day"] = _row_float(selected_row, "avg_production_qty", 0.0)
    active_row["recommended_import_qty_per_day"] = 0.0
    active_row["recommended_export_qty_per_day"] = 0.0
    active_row["uncovered_import_need_qty_per_day"] = 0.0
    active_row["production_reduction_recommendation_qty_per_day"] = 0.0
    active_row["recommended_service_cost"] = _row_float(selected_row, "baseline_service_cost", 0.0)
    active_row["recommended_holding_cost"] = _row_float(selected_row, "baseline_holding_cost", 0.0)
    active_row["recommended_perishability_risk_cost"] = _row_float(selected_row, "baseline_perishability_risk_cost", 0.0)
    active_row["recommended_redistribution_cost"] = _row_float(selected_row, "baseline_redistribution_cost", 0.0)
    active_row["recommended_total_cost_proxy"] = _row_float(selected_row, "baseline_total_cost_proxy", 0.0)
    active_row["expected_total_cost_proxy_improvement"] = 0.0
    active_row["recommended_implied_service_level"] = _row_float(selected_row, "baseline_implied_service_level", 1.0)
    active_row["production_posture"] = "baseline_retained"
    active_row["production_posture_reason"] = (
        "Candidate recommendation underperformed baseline in replay service metrics, "
        "so baseline policy is retained as deployed policy."
    )

deployed_sim = base_sim if keep_baseline_policy else rec_sim
deployed_k = bk if keep_baseline_policy else rk

# --- MAIN DASHBOARD LAYOUT ---

st.title(f"Policy Explorer: {sel_wh} / {sel_sku}")
st.caption(f"Optimizing inventory strategy across {int(_row_float(active_row, 'active_days', 0.0))} active days of historical demand.")
if keep_baseline_policy:
    st.warning("Deployed policy fallback active: baseline retained because recommended replay underperformed service metrics.")

# SECTION 1: IMPACT & COSTS
display_savings_dashboard(active_row)
st.plotly_chart(plot_cost_breakdown(active_row), use_container_width=True)

st.divider()

# SECTION 2: POLICY COMPARISON
display_suggested_policy(active_row, data["warehouses"])
col_p1, col_p2 = st.columns(2)
with col_p1:
    st.plotly_chart(plot_policy_comparison(active_row["safety_stock_units"], active_row["recommended_safety_stock_units"], "Safety Stock (SS) Target"), use_container_width=True)
with col_p2:
    st.plotly_chart(plot_policy_comparison(active_row["reorder_point_units"], active_row["recommended_reorder_point_units"], "Reorder Point (ROP) Trigger"), use_container_width=True)

st.divider()

# SECTION 3: REPLAY PROOF
st.subheader("III. Historical Backtest (Replay)")
st.info("Visualizing how the recommended policy would have handled actual historical demand spikes.")

# Metrics Grid
m_col = st.columns(4)
m_col[0].metric("Replay Stockouts", f"{deployed_k['stockout_days']:.0f} days", delta=f"{deployed_k['stockout_days']-bk['stockout_days']:.0f}", delta_color="inverse")
m_col[1].metric("Replay Unmet Qty", f"{deployed_k['total_unmet_qty']:.1f}", delta=f"{deployed_k['total_unmet_qty']-bk['total_unmet_qty']:.1f}", delta_color="inverse")
m_col[2].metric("Replay Avg Stock", f"{deployed_k['avg_inventory']:.1f}", delta=f"{deployed_k['avg_inventory']-bk['avg_inventory']:.1f}", delta_color="off")
m_col[3].metric("Replay Fill Rate", f"{deployed_k['fill_rate']:.2%}", delta=f"{deployed_k['fill_rate']-bk['fill_rate']:.2%}")

# Automatic policy quality diagnosis with tuning guidance
too_lean = keep_baseline_policy

if too_lean:
    suggested_stockout_penalty = min(stockout_p * 1.5, 200.0)
    suggested_stockout_penalty = round(suggested_stockout_penalty / 5.0) * 5.0
    suggested_target_sl = min(target_sl + 0.01, 0.999)
    suggested_target_sl = round(suggested_target_sl / 0.005) * 0.005
    st.error(
        "Recommended policy appears too lean for this pair: service degraded versus baseline."
    )
    st.caption(
        "Suggested tuning: "
        f"increase Stockout Penalty from {stockout_p:.1f} to about {suggested_stockout_penalty:.1f}, "
        f"and increase Target Service Level from {target_sl:.3f} to about {suggested_target_sl:.3f}."
    )
    if st.button("Apply Suggested Tuning", key="apply_suggested_tuning"):
        st.session_state["pending_tuning"] = {
            "stockout_p": float(max(1.0, min(200.0, suggested_stockout_penalty))),
            "target_sl": float(max(0.90, min(0.999, suggested_target_sl))),
        }
        st.rerun()
elif (delta_fill_rate >= 0 and delta_stockout_days <= 0 and delta_unmet_qty <= 0 and delta_avg_stock < 0):
    st.success(
        "Recommended policy is efficient for this pair: service is maintained/improved with lower average stock."
    )

# Replay Plots
sim_c1, sim_c2 = st.columns(2)
with sim_c1:
    st.plotly_chart(
        plot_inventory_replay(
            base_sim,
            pair_history,
            _row_float(selected_row, "reorder_point_units", 0.0),
            _row_float(selected_row, "safety_stock_units", 0.0),
            "Baseline Policy Performance",
        ),
        use_container_width=True,
    )
with sim_c2:
    st.plotly_chart(
        plot_inventory_replay(
            deployed_sim,
            pair_history,
            _row_float(active_row, "recommended_reorder_point_units", 0.0),
            _row_float(active_row, "recommended_safety_stock_units", 0.0),
            "Deployed Policy Performance",
        ),
        use_container_width=True,
    )

st.divider()

# SECTION 4: MONTE CARLO RISK
st.subheader("IV. Monte Carlo Stress Test")
st.caption("Randomized demand simulation to assess the probability of stockouts over a short horizon.")

mc_days = st.slider("Forecast Horizon (Days)", 7, 30, 14)
if st.button("Run Risk Assessment"):
    prob, paths = run_monte_carlo_simulation(
        _row_float(active_row, "avg_demand_qty", 0.0),
        _row_float(active_row, "demand_std_qty", 0.0),
        _row_float(active_row, "recommended_reorder_point_units", 0.0),
        _row_float(active_row, "recommended_safety_stock_units", 0.0),
        _row_float(active_row, "inbound_lead_time_days_median", 1.0),
        mc_days,
    )
    
    mc_1, mc_2 = st.columns([1, 2])
    with mc_1:
        st.metric("Probability of Stockout", f"{prob:.2%}")
        if prob > 0.05:
            st.warning("High risk detected. Consider increasing Safety Stock.")
        else:
            st.success("Risk within acceptable bounds.")
    with mc_2:
        fig_mc = ff.create_distplot([paths], ["Final Inventory Levels"], show_hist=True, show_rug=False)
        fig_mc.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="Stockout Line")
        fig_mc.update_layout(height=350, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_mc, use_container_width=True)