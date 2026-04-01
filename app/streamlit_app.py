from __future__ import annotations

import json
import random
import sys
from html import escape
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# --- SYSTEM PATH SETUP ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# --- PROJECT IMPORTS ---
from src.metrics import ( # noqa: E402
    run_inventory_monte_carlo
)

from src.backtest import ( # noqa: E402
    build_policy_frame_from_panel,
    simulate_inventory_path,
)
from src.data_loading import load_parquet_dataset # noqa: E402
from src.demo_helpers import plot_policy_comparison, selector_options # noqa: E402
from src.preprocessing import build_pair_level_panel, clean_daily_demand, normalize_policy_config # noqa: E402

# --- GLOBAL SETTINGS ---
random.seed(42)
np.random.seed(42)


OUTPUT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
OUTPUT_OPTIMIZATION_DIR = PROJECT_ROOT / "outputs" / "optimization"
SAVED_DAILY_DEMAND_PATH = OUTPUT_TABLE_DIR / "daily_demand_clean.parquet"
SAVED_PAIR_PANEL_PATH = OUTPUT_TABLE_DIR / "pair_level_panel.parquet"
SAVED_RAW_RECS_PATH = OUTPUT_TABLE_DIR / "integrated_milp_recommendations.parquet"
SAVED_DEPLOYED_RECS_PATH = OUTPUT_TABLE_DIR / "integrated_milp_deployed_recommendations.parquet"
SAVED_BACKTEST_COMPARISON_PATH = OUTPUT_TABLE_DIR / "integrated_milp_backtest_comparison.parquet"
SAVED_WAREHOUSE_SUMMARY_PATH = OUTPUT_TABLE_DIR / "integrated_milp_warehouse_summary.parquet"
SAVED_WAREHOUSE_TOP_PAIRS_PATH = OUTPUT_TABLE_DIR / "integrated_milp_warehouse_top_pairs.parquet"
SAVED_SELECTED_CONFIG_PATH = OUTPUT_TABLE_DIR / "integrated_milp_selected_config.json"
NEW_SOURCING_RECOMMENDATION_PATH = OUTPUT_OPTIMIZATION_DIR / "new_sourcing_recommendation.csv"
PREPROCESSING_SCOPE_PATH = OUTPUT_TABLE_DIR / "preprocessing_scope.json"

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
}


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
        if value.empty: 
            return default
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
def load_saved_raw_recommendations() -> pd.DataFrame:
    return pd.read_parquet(SAVED_RAW_RECS_PATH)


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
        ("raw_recommendations", SAVED_RAW_RECS_PATH),
        ("deployed_recommendations", SAVED_DEPLOYED_RECS_PATH),
        ("backtest_comparison", SAVED_BACKTEST_COMPARISON_PATH),
        ("warehouse_summary", SAVED_WAREHOUSE_SUMMARY_PATH),
        ("warehouse_top_pairs", SAVED_WAREHOUSE_TOP_PAIRS_PATH),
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
def load_saved_warehouse_summary() -> pd.DataFrame:
    return pd.read_parquet(SAVED_WAREHOUSE_SUMMARY_PATH)


@st.cache_data
def load_saved_warehouse_top_pairs() -> pd.DataFrame:
    return pd.read_parquet(SAVED_WAREHOUSE_TOP_PAIRS_PATH)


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


def plot_cost_component_comparison(
    baseline_components: dict[str, float],
    deployed_components: dict[str, float],
    *,
    title: str,
    deployed_label: str = "Deployed",
) -> go.Figure:
    """Compare warehouse-level baseline vs deployed cost components."""
    categories = ["Service", "Holding", "Redistribution"]
    baseline = [
        float(baseline_components.get("service", 0.0)),
        float(baseline_components.get("holding", 0.0)),
        float(baseline_components.get("redistribution", 0.0)),
    ]
    deployed = [
        float(deployed_components.get("service", 0.0)),
        float(deployed_components.get("holding", 0.0)),
        float(deployed_components.get("redistribution", 0.0)),
    ]
    fig = go.Figure(
        data=[
            go.Bar(name="Baseline", x=categories, y=baseline, marker_color="#EF553B"),
            go.Bar(name=deployed_label, x=categories, y=deployed, marker_color="#00CC96"),
        ]
    )
    fig.update_layout(
        title=title,
        barmode="group",
        height=330,
        margin=dict(l=10, r=10, t=40, b=10),
        yaxis_title="Cost (€)",
    )
    return fig


@st.cache_data
def build_warehouse_network_map_html(
    warehouses_df: pd.DataFrame,
    distances_df: pd.DataFrame,
) -> str:
    """Build a warehouse network map HTML fragment for Streamlit embedding."""
    warehouses = warehouses_df.copy()
    warehouses["lat"] = pd.to_numeric(warehouses.get("lat"), errors="coerce")
    warehouses["lon"] = pd.to_numeric(warehouses.get("lon"), errors="coerce")
    warehouses = warehouses.loc[warehouses["lat"].notna() & warehouses["lon"].notna()].copy()

    if warehouses.empty:
        return ""

    lat_min = float(warehouses["lat"].min())
    lat_max = float(warehouses["lat"].max())
    lon_min = float(warehouses["lon"].min())
    lon_max = float(warehouses["lon"].max())
    lat_pad = max((lat_max - lat_min) * 0.18, 0.4)
    lon_pad = max((lon_max - lon_min) * 0.14, 0.5)
    center_lat = float(warehouses["lat"].mean())
    center_lon = float(warehouses["lon"].mean())
    warehouse_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=6,
        tiles="CartoDB positron",
        zoom_control=False,
        scrollWheelZoom=False,
    )
    warehouse_map.fit_bounds(
        [
            [lat_min - lat_pad, lon_min - lon_pad],
            [lat_max + lat_pad, lon_max + lon_pad],
        ]
    )

    size_color = {
        "S": "#8FBDEB",
        "M": "#B99BE6",
        "L": "#E89CB5",
    }
    size_defaults = {
        "S": 46,
        "M": 52,
        "L": 58,
    }
    size_metric = pd.to_numeric(warehouses.get("floor_area_m2"), errors="coerce")
    if size_metric.isna().all():
        size_metric = pd.to_numeric(warehouses.get("max_storage_units"), errors="coerce")
    metric_min = float(size_metric.min()) if size_metric.notna().any() else np.nan
    metric_max = float(size_metric.max()) if size_metric.notna().any() else np.nan
    warehouse_coords = warehouses.set_index("warehouse_id")[["lat", "lon"]].to_dict("index")

    drawn_pairs: set[tuple[str, str]] = set()
    for _, row in distances_df.iterrows():
        w_from = str(row.get("from_warehouse_id", ""))
        w_to = str(row.get("to_warehouse_id", ""))
        pair_key = tuple(sorted((w_from, w_to)))
        if not w_from or not w_to or w_from == w_to or pair_key in drawn_pairs:
            continue
        if w_from not in warehouse_coords or w_to not in warehouse_coords:
            continue
        drawn_pairs.add(pair_key)

        tooltip_text = (
            f"{w_from} ↔ {w_to} | "
            f"{float(row.get('distance_km', 0.0)):.1f} km | "
            f"Lead time: {int(float(row.get('lead_time_days', 0.0)))} days"
        )
        folium.PolyLine(
            locations=[
                [warehouse_coords[w_from]["lat"], warehouse_coords[w_from]["lon"]],
                [warehouse_coords[w_to]["lat"], warehouse_coords[w_to]["lon"]],
            ],
            color="#B6BFCC",
            weight=3,
            opacity=0.48,
            tooltip=tooltip_text,
        ).add_to(warehouse_map)

    for _, row in warehouses.iterrows():
        warehouse_id = str(row.get("warehouse_id", ""))
        size_class = str(row.get("size_class", ""))
        marker_color = size_color.get(size_class, "#1f77b4")
        marker_size_metric = pd.to_numeric(pd.Series([row.get("floor_area_m2")]), errors="coerce").iloc[0]
        if pd.isna(marker_size_metric):
            marker_size_metric = pd.to_numeric(pd.Series([row.get("max_storage_units")]), errors="coerce").iloc[0]
        if pd.notna(marker_size_metric) and np.isfinite(metric_min) and np.isfinite(metric_max):
            if metric_max > metric_min:
                scale = (float(marker_size_metric) - metric_min) / (metric_max - metric_min)
            else:
                scale = 0.5
            marker_size = int(round(42 + scale * 20))
        else:
            marker_size = size_defaults.get(size_class, 50)
        font_size = max(int(marker_size * 0.33), 14)
        icon_anchor = marker_size // 2

        icon_html = f"""
        <div style="
            width: {marker_size}px;
            height: {marker_size}px;
            border-radius: 50%;
            background: {marker_color};
            box-shadow: 0 8px 20px rgba(148, 163, 184, 0.32);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #ffffff;
            font-size: {font_size}px;
            font-weight: 800;
            font-family: Arial, sans-serif;
            line-height: 1;
        ">{escape(warehouse_id)}</div>
        """
        folium.Marker(
            location=[float(row["lat"]), float(row["lon"])],
            tooltip=f"{warehouse_id} | Size {size_class}",
            popup=(
                f"{escape(warehouse_id)} - {escape(str(row.get('city', 'Unknown city')))} "
                f"({escape(str(row.get('region', 'Unknown region')))})<br>"
                f"Size: {escape(size_class)}"
            ),
            icon=folium.DivIcon(
                html=icon_html,
                icon_size=(marker_size, marker_size),
                icon_anchor=(icon_anchor, icon_anchor),
            ),
        ).add_to(warehouse_map)

    return warehouse_map.get_root().render()


def display_home_page(
    *,
    accepted_pairs: int,
    retained_pairs: int,
    baseline_replay_total: float | None,
    deployed_replay_total: float | None,
    warehouses_df: pd.DataFrame,
    distances_df: pd.DataFrame,
) -> None:
    """Render the landing page."""
    st.title("Inventory Policy Explorer")
    st.markdown(
        (
            "<div style='font-size:1.35rem;font-style:italic;color:#4b5563;"
            "margin-top:-0.35rem;margin-bottom:0.5rem;'>"
            "Right Stock, Right Time, Better Production."
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        (
            "<div style='font-size:1.05rem;font-weight:700;letter-spacing:0.04em;"
            "text-transform:uppercase;color:#111827;margin-bottom:1.5rem;'>"
            "Mixed Integer Linear Programming Policy Suggester"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    map_html = build_warehouse_network_map_html(warehouses_df, distances_df)
    stats_c1, stats_c2 = st.columns(2)
    stats_c1.markdown(
        (
            "<div style='padding:0.5rem 0 1rem 0;'>"
            "<div style='font-size:0.95rem;font-weight:700;color:#6d28d9;'>"
            "Baseline Retained"
            "</div>"
            f"<div style='font-size:4rem;font-weight:800;line-height:1;color:#111827;'>{retained_pairs}</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    stats_c2.markdown(
        (
            "<div style='padding:0.5rem 0 1rem 0;'>"
            "<div style='font-size:0.95rem;font-weight:700;color:#15803d;'>"
            "Policy Accepted"
            "</div>"
            f"<div style='font-size:4rem;font-weight:800;line-height:1;color:#111827;'>{accepted_pairs}</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    if baseline_replay_total is not None and deployed_replay_total is not None:
        replay_delta_pct = (
            ((float(deployed_replay_total) - float(baseline_replay_total)) / float(baseline_replay_total)) * 100
            if float(baseline_replay_total) > 0
            else 0.0
        )
        replay_c1, replay_c2 = st.columns(2)
        replay_c1.metric("Baseline Replay Cost (€)", f"€{float(baseline_replay_total):,.0f}")
        replay_c2.metric(
            "Deployed Replay Cost (€)",
            f"€{float(deployed_replay_total):,.0f}",
            delta=f"{replay_delta_pct:+.1f}%",
            delta_color="inverse",
        )
    if map_html:
        components.html(map_html, height=560)
    else:
        st.warning("Warehouse coordinates are missing, so the network map cannot be displayed.")


def display_warehouse_summary(warehouse_id: str, warehouse_summary: dict[str, object]) -> None:
    """Render the warehouse-level summary dashboard."""
    st.subheader(f"Warehouse {warehouse_id} Summary")

    summary_c1, summary_c2, summary_c3, summary_c4 = st.columns(4)
    summary_c1.markdown(
        (
            "<div style='padding:0.4rem 0;'>"
            "<div style='font-size:0.95rem;color:#5b6470;'>"
            "<span style='color:#7C3AED;font-weight:800;'>Baseline Retained</span>"
            "</div>"
            f"<div style='font-size:2rem;font-weight:800;color:#7C3AED;'>{warehouse_summary['retained_pairs']}</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    summary_c2.markdown(
        (
            "<div style='padding:0.4rem 0;'>"
            "<div style='font-size:0.95rem;color:#5b6470;'>"
            "<span style='color:#15803D;font-weight:800;'>Policy Accepted</span>"
            "</div>"
            f"<div style='font-size:2rem;font-weight:800;color:#15803D;'>{warehouse_summary['accepted_pairs']}</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    summary_c3.metric("Acceptance Rate", f"{warehouse_summary['acceptance_rate']:.1%}")
    summary_c4.metric("Active Pairs", f"{warehouse_summary['active_pairs']}")

    baseline_replay_total = float(warehouse_summary["baseline_replay_total"])
    deployed_replay_total = float(warehouse_summary["deployed_replay_total"])
    baseline_proxy_total = float(warehouse_summary["baseline_proxy_total"])
    deployed_proxy_total = float(warehouse_summary["deployed_proxy_total"])
    replay_delta_pct = (
        ((deployed_replay_total - baseline_replay_total) / baseline_replay_total) * 100
        if baseline_replay_total > 0
        else 0.0
    )
    proxy_delta_pct = (
        ((deployed_proxy_total - baseline_proxy_total) / baseline_proxy_total) * 100
        if baseline_proxy_total > 0
        else 0.0
    )

    warehouse_cost_c1, warehouse_cost_c2, warehouse_cost_c3, warehouse_cost_c4 = st.columns(4)
    warehouse_cost_c1.metric("Baseline Replay Cost (€)", f"€{baseline_replay_total:,.0f}")
    warehouse_cost_c2.metric(
        "Deployed Replay Cost (€)",
        f"€{deployed_replay_total:,.0f}",
        delta=f"{replay_delta_pct:+.1f}%",
        delta_color="inverse",
    )
    warehouse_cost_c3.metric("Baseline Proxy Cost (€)", f"€{baseline_proxy_total:,.0f}")
    warehouse_cost_c4.metric(
        "Deployed Proxy Cost (€)",
        f"€{deployed_proxy_total:,.0f}",
        delta=f"{proxy_delta_pct:+.1f}%",
        delta_color="inverse",
    )

    warehouse_chart_c1, warehouse_chart_c2 = st.columns(2)
    with warehouse_chart_c1:
        st.plotly_chart(
            plot_cost_component_comparison(
                warehouse_summary["baseline_replay_components"],
                warehouse_summary["deployed_replay_components"],
                title="Warehouse Replay Cost Breakdown",
            ),
            width="stretch",
        )
    with warehouse_chart_c2:
        st.plotly_chart(
            plot_cost_component_comparison(
                warehouse_summary["baseline_proxy_components"],
                warehouse_summary["deployed_proxy_components"],
                title="Warehouse Proxy Cost Breakdown",
            ),
            width="stretch",
        )

    top_pairs = warehouse_summary["top_pairs"]
    if isinstance(top_pairs, pd.DataFrame) and not top_pairs.empty:
        st.caption("Top warehouse pairs by deployed proxy cost improvement.")
        st.dataframe(
            top_pairs.rename(
                columns={
                    "sku_id": "SKU",
                    "deployment_status": "Deployment Status",
                    "baseline_proxy_cost": "Baseline Proxy Cost (€)",
                    "deployed_proxy_cost": "Deployed Proxy Cost (€)",
                    "proxy_delta": "Delta (€)",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    st.divider()


def _monthly_demand_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate demand to month start for chart bars when a usable date column exists."""
    if "date" not in df.columns:
        return df.iloc[0:0].copy()
    dated = df.copy()
    dated["date"] = pd.to_datetime(dated["date"], errors="coerce")
    dated = dated.loc[dated["date"].notna()].copy()
    if dated.empty:
        return dated
    dated["month_start"] = dated["date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        dated.groupby("month_start", dropna=False, observed=False)["demand_qty"]
        .sum()
        .reset_index()
        .rename(columns={"month_start": "date", "demand_qty": "monthly_demand_qty"})
    )
    return monthly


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

    monthly_demand = _monthly_demand_bars(plot_df)
    if not monthly_demand.empty:
        fig.add_trace(
            go.Bar(
                x=monthly_demand["date"],
                y=monthly_demand["monthly_demand_qty"],
                name="Monthly Demand",
                marker_color="rgba(180, 180, 180, 0.3)",
            )
        )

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


def _latest_observed_inventory(pair_history: pd.DataFrame, fallback: float) -> float:
    """Use the last observed stock when available, otherwise fall back to the policy stock level."""
    if "stock_qty" not in pair_history.columns or pair_history.empty:
        return max(float(fallback), 0.0)
    observed = pd.to_numeric(pair_history["stock_qty"], errors="coerce").dropna()
    if observed.empty:
        return max(float(fallback), 0.0)
    return max(float(observed.iloc[-1]), 0.0)


def _build_future_axis(pair_history: pd.DataFrame, horizon_days: int) -> tuple[pd.Series, str]:
    """Build a future x-axis using dates when available, otherwise use forecast day numbers."""
    horizon_days = max(int(horizon_days), 1)
    if "date" in pair_history.columns:
        dates = pd.to_datetime(pair_history["date"], errors="coerce").dropna()
        if not dates.empty:
            start_date = dates.iloc[-1] + pd.Timedelta(days=1)
            return pd.Series(pd.date_range(start=start_date, periods=horizon_days, freq="D")), "Date"
    return pd.Series(np.arange(1, horizon_days + 1, dtype=int)), "Forecast Day"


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
    demand_multiplier: float = 1.0,
) -> dict[str, object]:
    """Thin app wrapper around the shared Monte Carlo engine."""
    demand_scale = max(float(demand_multiplier), 0.0)
    scaled_history = tuple(max(float(v), 0.0) * demand_scale for v in demand_history)
    return run_inventory_monte_carlo(
        avg_demand=max(float(avg_demand), 0.0) * demand_scale,
        std_dev=max(float(std_dev), 0.0) * demand_scale,
        r_point=reorder_point_units,
        s_stock=safety_stock_units,
        lead_time_days=lead_time_days,
        horizon_days=horizon_days,
        iterations=iterations,
        random_seed=random_seed,
        demand_history=scaled_history,
        sampling_method=sampling_method,
        block_size=block_size,
        starting_inventory=starting_inventory,
        production_rate_per_day=production_rate_per_day,
    )


def plot_monte_carlo_inventory_forecast(
    daily_summary: pd.DataFrame,
    x_axis: pd.Series,
    *,
    reorder_point_units: float,
    title: str,
) -> go.Figure:
    """Plot median and 80% interval for forecast inventory paths."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=daily_summary["inventory_p90"],
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=daily_summary["inventory_p10"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(34, 197, 94, 0.18)",
            line=dict(width=0),
            name="80% Interval",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=daily_summary["inventory_p50"],
            mode="lines",
            line=dict(color="#16A34A", width=3),
            name="Median Inventory",
        )
    )
    fig.add_hline(
        y=max(float(reorder_point_units), 0.0),
        line_dash="dash",
        line_color="#FF7F0E",
        annotation_text=f"ROP: {float(reorder_point_units):.0f}",
    )
    fig.update_layout(
        title=title,
        height=400,
        margin=dict(l=10, r=10, t=50, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def display_savings_dashboard(
    selected_row: pd.Series,
    *,
    baseline_replay_cost: float | None = None,
    suggested_replay_cost: float | None = None,
):
    """Summarizes baseline vs suggested policy proxy cost and replay cost."""
    st.subheader("1. Overall Impact")
    
    b_cost = _row_float(selected_row, "baseline_total_cost_proxy", 0.0)
    suggested_cost = _row_float(selected_row, "recommended_total_cost_proxy", 0.0)
    cost_delta_pct = ((suggested_cost - b_cost) / b_cost) * 100 if b_cost > 0 else 0.0

    if baseline_replay_cost is not None and suggested_replay_cost is not None:
        replay_delta_pct = (
            ((float(suggested_replay_cost) - float(baseline_replay_cost)) / float(baseline_replay_cost)) * 100
            if float(baseline_replay_cost) > 0
            else 0.0
        )
        r1, r2 = st.columns(2)
        r1.metric(
            "Baseline Replay Cost (€)",
            f"€{float(baseline_replay_cost):,.0f}",
            help="Replay-based cost computed from day-by-day simulated service, holding, and redistribution behavior.",
        )
        r2.metric(
            "Policy Suggested Replay Cost (€)",
            f"€{float(suggested_replay_cost):,.0f}",
            delta=f"{replay_delta_pct:+.1f}%",
            delta_color="inverse",
            help="Replay-based cost of the raw suggested policy before deployment fallback.",
        )

    c1, c2 = st.columns(2)
    c1.metric(
        "Baseline Estimated Cost (€)",
        f"€{b_cost:,.0f}",
        help="Model objective cost proxy used by the optimization layer (not replay-realized cost).",
    )
    c2.metric(
        "Policy Suggested Estimated Cost (€)",
        f"€{suggested_cost:,.0f}",
        delta=f"{cost_delta_pct:+.1f}%",
        delta_color="inverse",
        help="Model objective cost proxy used by optimization (based on MILP horizon), not the replay trajectory.",
    )

def display_suggested_policy(selected_row: pd.Series):
    """Shows baseline values and suggested policy values side by side."""
    st.subheader("2. Recommended Operating Policy")

    b_rop = _row_float(selected_row, "reorder_point_units", 0.0)
    b_ss = _row_float(selected_row, "safety_stock_units", 0.0)
    baseline_prod = _row_float(
        selected_row,
        "production_rate_per_day",
        _row_float(selected_row, "avg_production_qty", 0.0),
    )
    r_rop = _row_float(selected_row, "recommended_reorder_point_units", 0.0)
    r_ss = _row_float(selected_row, "recommended_safety_stock_units", 0.0)
    r_prod = _row_float(selected_row, "recommended_production_rate_per_day", 0.0)

    st.caption("Baseline values from the current policy, versus the policy suggested by the model.")

    b1, b2, b3 = st.columns(3)
    b1.metric("Baseline Safety Stock", f"{b_ss:.0f}")
    b2.metric("Baseline ROP", f"{b_rop:.0f}")
    b3.metric("Baseline Production Rate", f"{baseline_prod:.1f}")

    r1, r2, r3 = st.columns(3)
    r1.metric("Suggested Safety Stock", f"{r_ss:.0f}", delta=f"{r_ss - b_ss:+.0f}")
    r2.metric("Suggested ROP", f"{r_rop:.0f}", delta=f"{r_rop - b_rop:+.0f}")
    r3.metric("Suggested Production Rate", f"{r_prod:.1f}", delta=f"{r_prod - baseline_prod:+.1f}")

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


@st.cache_data
def compute_warehouse_summary(
    warehouse_id: str,
    suggested_panel: pd.DataFrame,
    deployed_panel: pd.DataFrame,
    demand: pd.DataFrame,
    *,
    stockout_penalty_multiplier: float,
    holding_rate_per_day: float,
    fixed_transfer_cost: float,
    variable_cost_per_ton_km: float,
) -> dict[str, object]:
    """Aggregate baseline vs deployed outcomes for one warehouse."""
    suggested_wh = suggested_panel.loc[suggested_panel["warehouse_id"].astype(str) == str(warehouse_id)].copy()
    deployed_wh = deployed_panel.loc[deployed_panel["warehouse_id"].astype(str) == str(warehouse_id)].copy()
    demand_wh = demand.loc[demand["warehouse_id"].astype(str) == str(warehouse_id)].copy()

    if suggested_wh.empty or deployed_wh.empty or demand_wh.empty:
        zero_components = {"service": 0.0, "holding": 0.0, "redistribution": 0.0, "total": 0.0}
        return {
            "active_pairs": 0,
            "accepted_pairs": 0,
            "retained_pairs": 0,
            "acceptance_rate": 0.0,
            "baseline_proxy_total": 0.0,
            "deployed_proxy_total": 0.0,
            "baseline_proxy_components": zero_components,
            "deployed_proxy_components": zero_components,
            "baseline_replay_total": 0.0,
            "deployed_replay_total": 0.0,
            "baseline_replay_components": zero_components,
            "deployed_replay_components": zero_components,
            "top_pairs": pd.DataFrame(),
        }

    baseline_policy = build_policy_frame_from_panel(
        suggested_wh,
        reorder_point_col="reorder_point_units",
        safety_stock_col="safety_stock_units",
        production_rate_col="production_rate_per_day",
    )
    deployed_policy = build_policy_frame_from_panel(
        deployed_wh,
        reorder_point_col="recommended_reorder_point_units",
        safety_stock_col="recommended_safety_stock_units",
        production_rate_col="recommended_production_rate_per_day",
    )

    baseline_sim = simulate_inventory_path(demand_wh, baseline_policy)
    deployed_sim = simulate_inventory_path(demand_wh, deployed_policy)

    baseline_replay_components = {"service": 0.0, "holding": 0.0, "redistribution": 0.0, "total": 0.0}
    deployed_replay_components = {"service": 0.0, "holding": 0.0, "redistribution": 0.0, "total": 0.0}
    top_pair_rows: list[dict[str, object]] = []

    for _, deployed_row in deployed_wh.iterrows():
        sku_id = str(_row_scalar(deployed_row, "sku_id", ""))
        baseline_row = suggested_wh.loc[suggested_wh["sku_id"].astype(str) == sku_id].iloc[0]

        baseline_pair_sim = baseline_sim.loc[
            baseline_sim["warehouse_id"].astype(str).eq(str(warehouse_id))
            & baseline_sim["sku_id"].astype(str).eq(sku_id)
        ].copy()
        deployed_pair_sim = deployed_sim.loc[
            deployed_sim["warehouse_id"].astype(str).eq(str(warehouse_id))
            & deployed_sim["sku_id"].astype(str).eq(sku_id)
        ].copy()

        unit_cost = _row_float(deployed_row, "unit_cost_eur", 0.0)
        unit_weight = _row_float(deployed_row, "unit_weight_kg", 0.0)
        distance_km = _row_float(deployed_row, "inbound_distance_km_median", 0.0)
        baseline_isolation = max(_row_float(deployed_row, "baseline_warehouse_isolation_factor", 1.0), 1.0)
        deployed_isolation = (
            baseline_isolation
            if str(_row_scalar(deployed_row, "deployment_status", "accepted")) == "baseline_retained"
            else max(
                _row_float(deployed_row, "recommended_warehouse_isolation_factor", baseline_isolation),
                1.0,
            )
        )

        baseline_pair_costs = compute_replay_cost_components(
            baseline_pair_sim,
            unit_cost_eur=unit_cost,
            unit_weight_kg=unit_weight,
            stockout_penalty_multiplier=stockout_penalty_multiplier,
            holding_rate_per_day=holding_rate_per_day,
            fixed_transfer_cost=fixed_transfer_cost,
            variable_cost_per_ton_km=variable_cost_per_ton_km,
            distance_km=distance_km,
            isolation_factor=baseline_isolation,
        )
        deployed_pair_costs = compute_replay_cost_components(
            deployed_pair_sim,
            unit_cost_eur=unit_cost,
            unit_weight_kg=unit_weight,
            stockout_penalty_multiplier=stockout_penalty_multiplier,
            holding_rate_per_day=holding_rate_per_day,
            fixed_transfer_cost=fixed_transfer_cost,
            variable_cost_per_ton_km=variable_cost_per_ton_km,
            distance_km=distance_km,
            isolation_factor=deployed_isolation,
        )

        for key in baseline_replay_components:
            baseline_replay_components[key] += float(baseline_pair_costs.get(key, 0.0))
            deployed_replay_components[key] += float(deployed_pair_costs.get(key, 0.0))

        deployment_status = str(_row_scalar(deployed_row, "deployment_status", "accepted"))
        deployed_proxy_total = (
            _row_float(deployed_row, "baseline_total_cost_proxy", 0.0)
            if deployment_status == "baseline_retained"
            else _row_float(deployed_row, "recommended_total_cost_proxy", 0.0)
        )
        top_pair_rows.append(
            {
                "sku_id": sku_id,
                "deployment_status": deployment_status,
                "baseline_proxy_cost": _row_float(baseline_row, "baseline_total_cost_proxy", 0.0),
                "deployed_proxy_cost": deployed_proxy_total,
                "proxy_delta": deployed_proxy_total - _row_float(baseline_row, "baseline_total_cost_proxy", 0.0),
            }
        )

    retained_mask = deployed_wh["deployment_status"].astype(str).eq("baseline_retained")
    accepted_pairs = int((~retained_mask).sum())
    retained_pairs = int(retained_mask.sum())
    active_pairs = int(len(deployed_wh))

    baseline_proxy_components = {
        "service": float(pd.to_numeric(suggested_wh["baseline_service_cost"], errors="coerce").fillna(0.0).sum()),
        "holding": float(pd.to_numeric(suggested_wh["baseline_holding_cost"], errors="coerce").fillna(0.0).sum()),
        "redistribution": float(pd.to_numeric(suggested_wh["baseline_redistribution_cost"], errors="coerce").fillna(0.0).sum()),
    }
    baseline_proxy_components["total"] = sum(baseline_proxy_components.values())

    deployed_proxy_service = pd.to_numeric(
        np.where(
            retained_mask,
            deployed_wh["baseline_service_cost"],
            deployed_wh["recommended_service_cost"],
        ),
        errors="coerce",
    )
    deployed_proxy_holding = pd.to_numeric(
        np.where(
            retained_mask,
            deployed_wh["baseline_holding_cost"],
            deployed_wh["recommended_holding_cost"],
        ),
        errors="coerce",
    )
    deployed_proxy_redistribution = pd.to_numeric(
        np.where(
            retained_mask,
            deployed_wh["baseline_redistribution_cost"],
            deployed_wh["recommended_redistribution_cost"],
        ),
        errors="coerce",
    )
    deployed_proxy_components = {
        "service": float(pd.Series(deployed_proxy_service).fillna(0.0).sum()),
        "holding": float(pd.Series(deployed_proxy_holding).fillna(0.0).sum()),
        "redistribution": float(pd.Series(deployed_proxy_redistribution).fillna(0.0).sum()),
    }
    deployed_proxy_components["total"] = sum(deployed_proxy_components.values())

    top_pairs = pd.DataFrame(top_pair_rows).sort_values("proxy_delta", ascending=True).head(5)

    return {
        "active_pairs": active_pairs,
        "accepted_pairs": accepted_pairs,
        "retained_pairs": retained_pairs,
        "acceptance_rate": (accepted_pairs / active_pairs) if active_pairs > 0 else 0.0,
        "baseline_proxy_total": float(baseline_proxy_components["total"]),
        "deployed_proxy_total": float(deployed_proxy_components["total"]),
        "baseline_proxy_components": baseline_proxy_components,
        "deployed_proxy_components": deployed_proxy_components,
        "baseline_replay_total": float(baseline_replay_components["total"]),
        "deployed_replay_total": float(deployed_replay_components["total"]),
        "baseline_replay_components": baseline_replay_components,
        "deployed_replay_components": deployed_replay_components,
        "top_pairs": top_pairs,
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
active_demand = data["demand"]

# --- SIDEBAR: PAGE NAVIGATION ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Page", ["Home", "Explorer"], index=0)

panel_for_selection = data["panel"]
warehouses, _ = selector_options(panel_for_selection)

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

if not SAVED_DEPLOYED_RECS_PATH.exists():
    st.error(
        f"Precomputed recommendations file not found: {SAVED_DEPLOYED_RECS_PATH}"
    )
    st.stop()

suggested_recs = (
    load_saved_raw_recommendations()
    if SAVED_RAW_RECS_PATH.exists()
    else load_saved_deployed_recommendations()
)
deployed_recs = load_saved_deployed_recommendations()

full_panel_suggested = data["panel"].merge(
    suggested_recs,
    on=["warehouse_id", "sku_id"],
    how="inner",
    suffixes=("", "_rec"),
)
full_panel_deployed = data["panel"].merge(
    deployed_recs,
    on=["warehouse_id", "sku_id"],
    how="inner",
    suffixes=("", "_rec"),
)
if full_panel_suggested.empty or full_panel_deployed.empty:
    st.error("No recommendation pairs found after merging selected mode output with policy inputs.")
    st.stop()

retained_mask_all = full_panel_deployed["deployment_status"].astype(str).eq("baseline_retained")
accepted_pairs_total = int((~retained_mask_all).sum())
retained_pairs_total = int(retained_mask_all.sum())
home_baseline_replay_total: float | None = None
home_deployed_replay_total: float | None = None
if SAVED_WAREHOUSE_SUMMARY_PATH.exists():
    home_summary_df = load_saved_warehouse_summary()
    if not home_summary_df.empty:
        home_baseline_replay_total = float(
            pd.to_numeric(home_summary_df.get("baseline_replay_total"), errors="coerce").fillna(0.0).sum()
        )
        home_deployed_replay_total = float(
            pd.to_numeric(home_summary_df.get("deployed_replay_total"), errors="coerce").fillna(0.0).sum()
        )

if page == "Home":
    display_home_page(
        accepted_pairs=accepted_pairs_total,
        retained_pairs=retained_pairs_total,
        baseline_replay_total=home_baseline_replay_total,
        deployed_replay_total=home_deployed_replay_total,
        warehouses_df=data["warehouses"],
        distances_df=data["distances"],
    )
    st.sidebar.caption("Open `Explorer` to inspect a warehouse or warehouse-SKU pair.")
    st.stop()

# --- SIDEBAR: OPERATOR CONTROLS ---
st.sidebar.markdown("---")
st.sidebar.title("Operator Controls")
st.sidebar.subheader("Pair Selection")
sel_wh = st.sidebar.selectbox("Warehouse", warehouses)
sku_options = sorted(
    panel_for_selection.loc[
        panel_for_selection["warehouse_id"] == sel_wh, "sku_id"
    ].dropna().unique().tolist()
)
sel_sku = st.sidebar.selectbox("SKU", ["Summary", *sku_options])
st.sidebar.subheader("Computed Parameters")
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

# --- MAIN DASHBOARD LAYOUT ---
st.title("Inventory Policy Explorer")
summary_view = str(sel_sku) == "Summary"
if summary_view:
    if SAVED_WAREHOUSE_SUMMARY_PATH.exists() and SAVED_WAREHOUSE_TOP_PAIRS_PATH.exists():
        warehouse_summary_df = load_saved_warehouse_summary()
        warehouse_top_pairs_df = load_saved_warehouse_top_pairs()
        selected_summary = warehouse_summary_df.loc[
            warehouse_summary_df["warehouse_id"].astype(str) == str(sel_wh)
        ].copy()
        selected_top_pairs = warehouse_top_pairs_df.loc[
            warehouse_top_pairs_df["warehouse_id"].astype(str) == str(sel_wh)
        ].copy()
        if not selected_summary.empty:
            summary_row = selected_summary.iloc[0]
            warehouse_summary = {
                "active_pairs": int(_row_float(summary_row, "active_pairs", 0.0)),
                "accepted_pairs": int(_row_float(summary_row, "accepted_pairs", 0.0)),
                "retained_pairs": int(_row_float(summary_row, "retained_pairs", 0.0)),
                "acceptance_rate": _row_float(summary_row, "acceptance_rate", 0.0),
                "baseline_replay_total": _row_float(summary_row, "baseline_replay_total", 0.0),
                "deployed_replay_total": _row_float(summary_row, "deployed_replay_total", 0.0),
                "baseline_proxy_total": _row_float(summary_row, "baseline_proxy_total", 0.0),
                "deployed_proxy_total": _row_float(summary_row, "deployed_proxy_total", 0.0),
                "baseline_replay_components": {
                    "service": _row_float(summary_row, "baseline_replay_service_cost", 0.0),
                    "holding": _row_float(summary_row, "baseline_replay_holding_cost", 0.0),
                    "redistribution": _row_float(summary_row, "baseline_replay_redistribution_cost", 0.0),
                },
                "deployed_replay_components": {
                    "service": _row_float(summary_row, "deployed_replay_service_cost", 0.0),
                    "holding": _row_float(summary_row, "deployed_replay_holding_cost", 0.0),
                    "redistribution": _row_float(summary_row, "deployed_replay_redistribution_cost", 0.0),
                },
                "baseline_proxy_components": {
                    "service": _row_float(summary_row, "baseline_proxy_service_cost", 0.0),
                    "holding": _row_float(summary_row, "baseline_proxy_holding_cost", 0.0),
                    "redistribution": _row_float(summary_row, "baseline_proxy_redistribution_cost", 0.0),
                },
                "deployed_proxy_components": {
                    "service": _row_float(summary_row, "deployed_proxy_service_cost", 0.0),
                    "holding": _row_float(summary_row, "deployed_proxy_holding_cost", 0.0),
                    "redistribution": _row_float(summary_row, "deployed_proxy_redistribution_cost", 0.0),
                },
                "top_pairs": selected_top_pairs,
            }
        else:
            warehouse_summary = compute_warehouse_summary(
                sel_wh,
                full_panel_suggested,
                full_panel_deployed,
                active_demand,
                stockout_penalty_multiplier=float(stockout_p),
                holding_rate_per_day=float(hold_rate),
                fixed_transfer_cost=float(fixed_transfer_cost),
                variable_cost_per_ton_km=float(variable_cost_km),
            )
    else:
        warehouse_summary = compute_warehouse_summary(
            sel_wh,
            full_panel_suggested,
            full_panel_deployed,
            active_demand,
            stockout_penalty_multiplier=float(stockout_p),
            holding_rate_per_day=float(hold_rate),
            fixed_transfer_cost=float(fixed_transfer_cost),
            variable_cost_per_ton_km=float(variable_cost_km),
        )
    display_warehouse_summary(sel_wh, warehouse_summary)
else:
    suggested_row = full_panel_suggested.loc[
        (full_panel_suggested["warehouse_id"] == sel_wh) & (full_panel_suggested["sku_id"] == sel_sku)
    ].iloc[0].copy()
    deployed_row = full_panel_deployed.loc[
        (full_panel_deployed["warehouse_id"] == sel_wh) & (full_panel_deployed["sku_id"] == sel_sku)
    ].iloc[0].copy()

    pair_history = active_demand.loc[
        (active_demand["warehouse_id"] == sel_wh) & (active_demand["sku_id"] == sel_sku)
    ].copy()
    if pair_history.empty:
        st.warning("No historical records available for this warehouse-SKU pair.")
        st.stop()

    pair_history = pair_history.sort_values("day_index").copy()

    rec_pol_df = build_policy_frame(
        suggested_row,
        "recommended_reorder_point_units",
        "recommended_safety_stock_units",
        prod=_row_float(suggested_row, "recommended_production_rate_per_day", np.nan),
    )
    base_pol_df = build_policy_frame(
        suggested_row,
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
    keep_baseline_policy = str(_row_scalar(deployed_row, "deployment_status", "accepted")) == "baseline_retained"
    deployed_policy_row = deployed_row if not deployed_row.empty else suggested_row
    deployed_rop = _row_float(
        deployed_policy_row,
        "recommended_reorder_point_units",
        _row_float(deployed_policy_row, "reorder_point_units", 0.0),
    )
    deployed_ss = _row_float(
        deployed_policy_row,
        "recommended_safety_stock_units",
        _row_float(deployed_policy_row, "safety_stock_units", 0.0),
    )
    deployed_prod_rate = _row_float(
        deployed_policy_row,
        "recommended_production_rate_per_day",
        _row_float(
            deployed_policy_row,
            "production_rate_per_day",
            _row_float(deployed_policy_row, "avg_production_qty", 0.0),
        ),
    )
    unit_cost = _row_float(suggested_row, "unit_cost_eur", 0.0)
    unit_weight_kg = _row_float(suggested_row, "unit_weight_kg", 0.0)
    baseline_distance_km = _row_float(suggested_row, "inbound_distance_km_median", 0.0)
    baseline_isolation = max(_row_float(suggested_row, "baseline_warehouse_isolation_factor", 1.0), 1.0)
    suggested_isolation = max(
        _row_float(suggested_row, "recommended_warehouse_isolation_factor", baseline_isolation),
        1.0,
    )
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
    suggested_replay_costs = compute_replay_cost_components(
        rec_sim,
        unit_cost_eur=unit_cost,
        unit_weight_kg=unit_weight_kg,
        stockout_penalty_multiplier=float(stockout_p),
        holding_rate_per_day=float(hold_rate),
        fixed_transfer_cost=float(fixed_transfer_cost),
        variable_cost_per_ton_km=float(variable_cost_km),
        distance_km=baseline_distance_km,
        isolation_factor=suggested_isolation,
    )

    status_label = "Baseline Retained" if keep_baseline_policy else "Recommended Policy Accepted"
    status_color = "#7C3AED" if keep_baseline_policy else "#15803D"
    st.markdown(
        (
            f"<div style='margin-bottom:0.6rem;'>"
            f"<div style='font-size:1.8rem;font-weight:700;color:#303245;'>"
            f"Warehouse {sel_wh}, Product {sel_sku} "
            f"<span style='color:{status_color};font-weight:800;'>&ndash; {status_label}</span>"
            f"</div>"
            f"</div>"
        ),
        unsafe_allow_html=True,
    )

    # SECTION 1: IMPACT & COSTS
    display_savings_dashboard(
        suggested_row,
        baseline_replay_cost=baseline_replay_costs["total"],
        suggested_replay_cost=suggested_replay_costs["total"],
    )
    st.plotly_chart(
        plot_cost_breakdown(suggested_row),
        width="stretch",
    )
    st.divider()

    # SECTION 2: POLICY COMPARISON
    display_suggested_policy(suggested_row)
    baseline_prod = _row_float(
        suggested_row,
        "production_rate_per_day",
        _row_float(suggested_row, "avg_production_qty", 0.0),
    )
    suggested_prod = _row_float(suggested_row, "recommended_production_rate_per_day", 0.0)
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        st.plotly_chart(
            plot_policy_comparison(
                _row_float(suggested_row, "safety_stock_units", 0.0),
                _row_float(suggested_row, "recommended_safety_stock_units", 0.0),
                "Safety Stock (SS) Target",
            ),
            width="stretch",
        )
    with col_p2:
        st.plotly_chart(
            plot_policy_comparison(
                _row_float(suggested_row, "reorder_point_units", 0.0),
                _row_float(suggested_row, "recommended_reorder_point_units", 0.0),
                "Reorder Point (ROP) Trigger",
            ),
            width="stretch",
        )
    with col_p3:
        st.plotly_chart(
            plot_policy_comparison(
                baseline_prod,
                suggested_prod,
                "Production Rate (Average)",
            ),
            width="stretch",
        )

    st.divider()

    # SECTION 3: REPLAY PROOF
    st.subheader("3. Replay Comparison")
    st.caption("Baseline and suggested policy replayed on the same historical demand, side by side.")

    m_col = st.columns(4)
    m_col[0].metric(
        "Suggested Replay Stockouts",
        f"{rk['stockout_days']:.0f} days",
        delta=f"{rk['stockout_days']-bk['stockout_days']:.0f}",
        delta_color="inverse",
        help="Number of historical days in the replay where demand was positive and simulated inventory was exhausted.",
    )
    m_col[1].metric(
        "Suggested Replay Unmet Qty",
        f"{rk['total_unmet_qty']:.1f}",
        delta=f"{rk['total_unmet_qty']-bk['total_unmet_qty']:.1f}",
        delta_color="inverse",
        help="Total quantity of demand that the replayed suggested policy could not serve over the historical horizon.",
    )
    m_col[2].metric(
        "Suggested Replay Avg Stock",
        f"{rk['avg_inventory']:.1f}",
        delta=f"{rk['avg_inventory']-bk['avg_inventory']:.1f}",
        delta_color="off",
        help="Average simulated on-hand inventory across the historical replay horizon.",
    )
    m_col[3].metric(
        "Suggested Replay Fill Rate",
        f"{rk['fill_rate']:.2%}",
        delta=f"{rk['fill_rate']-bk['fill_rate']:.2%}",
        help="Share of historical demand served by the replayed suggested policy. Higher is better.",
    )

    if keep_baseline_policy:
        st.caption("The suggested policy is not deployed for this pair because replay service was worse than baseline.")
    elif (
        (rk["fill_rate"] - bk["fill_rate"]) >= 0
        and (rk["stockout_days"] - bk["stockout_days"]) <= 0
        and (rk["total_unmet_qty"] - bk["total_unmet_qty"]) <= 0
        and (rk["avg_inventory"] - bk["avg_inventory"]) < 0
    ):
        st.success(
            "Suggested policy is efficient for this pair: service is maintained/improved with lower average stock."
        )

    sim_c1, sim_c2 = st.columns(2)
    with sim_c1:
        st.plotly_chart(
            plot_inventory_replay(
                base_sim,
                pair_history,
                _row_float(suggested_row, "reorder_point_units", 0.0),
                _row_float(suggested_row, "safety_stock_units", 0.0),
                "Baseline Policy Replay (Simulated)",
            ),
            width="stretch",
        )
    with sim_c2:
        st.plotly_chart(
            plot_inventory_replay(
                rec_sim,
                pair_history,
                _row_float(suggested_row, "recommended_reorder_point_units", 0.0),
                _row_float(suggested_row, "recommended_safety_stock_units", 0.0),
                "Suggested Policy Replay (Simulated)",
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
    mc_history_mean = (
        float(mc_history.mean())
        if mc_history_days > 0
        else _row_float(deployed_policy_row, "avg_demand_qty", 0.0)
    )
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
            f"Lead time: {_row_float(deployed_policy_row, 'inbound_lead_time_days_median', 1.0):.1f} days"
        )

    mc_result = compute_monte_carlo_forecast(
        demand_history=tuple(float(v) for v in mc_history_values.tolist()),
        avg_demand=mc_history_mean,
        std_dev=mc_history_std,
        reorder_point_units=deployed_rop,
        safety_stock_units=deployed_ss,
        lead_time_days=_row_float(deployed_policy_row, "inbound_lead_time_days_median", 1.0),
        horizon_days=mc_days,
        iterations=1000,
        random_seed=42,
        sampling_method=selected_sampling_method,
        block_size=1,
        starting_inventory=mc_start_inventory,
        production_rate_per_day=deployed_prod_rate,
        demand_multiplier=(1.0 + demand_shock),
    )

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

        st.divider()

artifact_version_info = load_artifact_version_info()
canonical_artifacts = artifact_version_info.loc[
    artifact_version_info["artifact"].isin(
        [
            "raw_recommendations",
            "deployed_recommendations",
            "backtest_comparison",
            "warehouse_summary",
            "warehouse_top_pairs",
            "selected_config",
        ]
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
