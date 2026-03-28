from __future__ import annotations

from pathlib import Path

import pandas as pd


CORE_DAILY_COLUMNS = [
    "stock_qty",
    "demand_qty",
    "unmet_demand_qty",
    "local_client_sales_qty",
    "stockout_flag",
]

FLOW_COLUMNS = [
    "production_qty",
    "received_qty",
    "shipped_to_network_qty",
]


def annotate_daily_demand_rows(daily_demand: pd.DataFrame) -> pd.DataFrame:
    """Annotate daily demand rows with explicit preprocessing flags."""
    annotated = daily_demand.copy()
    annotated["is_active_bool"] = annotated["is_active"].fillna(False).astype(bool)
    annotated["core_ops_all_missing"] = annotated[CORE_DAILY_COLUMNS].isna().all(axis=1)
    annotated["flow_all_missing"] = annotated[FLOW_COLUMNS].isna().all(axis=1)
    annotated["flow_all_zero"] = annotated[FLOW_COLUMNS].fillna(0).eq(0).all(axis=1)
    annotated["usable_for_modeling"] = annotated["is_active_bool"] & (~annotated["core_ops_all_missing"])

    annotated["exclude_reason"] = "keep"
    annotated.loc[~annotated["is_active_bool"], "exclude_reason"] = "inactive_window"
    annotated.loc[
        annotated["is_active_bool"] & annotated["core_ops_all_missing"],
        "exclude_reason",
    ] = "active_but_core_missing"

    return annotated


def clean_daily_demand(daily_demand: pd.DataFrame) -> pd.DataFrame:
    """Return the subset of daily demand rows usable for modeling and evaluation."""
    cleaned = annotate_daily_demand_rows(daily_demand)
    cleaned = cleaned.loc[cleaned["usable_for_modeling"]].copy()

    cleaned["stockout_flag"] = cleaned["stockout_flag"].astype("boolean").fillna(False).astype(bool)
    cleaned["promotion_active"] = cleaned["promotion_active"].astype("boolean").fillna(False).astype(bool)
    cleaned["is_holiday"] = cleaned["is_holiday"].astype("boolean").fillna(False).astype(bool)
    cleaned["is_active"] = cleaned["is_active_bool"]

    return cleaned


def normalize_policy_config(
    config_df: pd.DataFrame,
    horizon_end_day: int | None = None,
) -> pd.DataFrame:
    """Normalize policy config and make open-ended active windows explicit."""
    normalized = config_df.copy()
    if horizon_end_day is None:
        horizon_end_day = int(normalized["active_from_day"].max())

    normalized["active_to_day_effective"] = normalized["active_to_day"].fillna(horizon_end_day).astype(int)
    normalized["active_window_open_ended"] = normalized["active_to_day"].isna()
    normalized["reorder_point_below_safety_stock"] = (
        normalized["reorder_point_units"] < normalized["safety_stock_units"]
    )
    return normalized


def inbound_lead_time_by_warehouse(warehouse_distances: pd.DataFrame) -> pd.DataFrame:
    """Collapse the distance matrix to a simple inbound lead-time proxy by warehouse."""
    lead_times = (
        warehouse_distances.groupby("to_warehouse_id", dropna=False, observed=False)
        .agg(
            inbound_lead_time_days_median=("lead_time_days", "median"),
            inbound_lead_time_days_min=("lead_time_days", "min"),
            inbound_lead_time_days_max=("lead_time_days", "max"),
            inbound_distance_km_median=("distance_km", "median"),
        )
        .reset_index()
        .rename(columns={"to_warehouse_id": "warehouse_id"})
    )
    return lead_times


def build_pair_level_panel(
    daily_demand_clean: pd.DataFrame,
    config_df: pd.DataFrame,
    products_df: pd.DataFrame,
    warehouses_df: pd.DataFrame,
    warehouse_distances: pd.DataFrame,
) -> pd.DataFrame:
    """Create an analysis-ready warehouse-SKU panel for policy design."""
    pair_panel = (
        daily_demand_clean.groupby(["warehouse_id", "sku_id"], dropna=False)
        .agg(
            first_day_observed=("day_index", "min"),
            last_day_observed=("day_index", "max"),
            active_days=("day_index", "nunique"),
            avg_demand_qty=("demand_qty", "mean"),
            demand_std_qty=("demand_qty", "std"),
            total_demand_qty=("demand_qty", "sum"),
            avg_production_qty=("production_qty", "mean"),
            total_production_qty=("production_qty", "sum"),
            total_received_qty=("received_qty", "sum"),
            total_shipped_to_network_qty=("shipped_to_network_qty", "sum"),
            zero_demand_share=("demand_qty", lambda s: s.fillna(0).eq(0).mean()),
            avg_stock_qty=("stock_qty", "mean"),
            stockout_rate=("stockout_flag", "mean"),
            total_unmet_demand_qty=("unmet_demand_qty", "sum"),
            total_local_sales_qty=("local_client_sales_qty", "sum"),
            promotion_day_share=("promotion_active", "mean"),
            holiday_day_share=("is_holiday", "mean"),
            weather_goodness_mean=("weather_goodness", "mean"),
        )
        .reset_index()
    )

    pair_panel["demand_std_qty"] = pair_panel["demand_std_qty"].fillna(0)
    pair_panel["avg_production_qty"] = pair_panel["avg_production_qty"].fillna(0)
    pair_panel["total_production_qty"] = pair_panel["total_production_qty"].fillna(0)
    pair_panel["total_received_qty"] = pair_panel["total_received_qty"].fillna(0)
    pair_panel["total_shipped_to_network_qty"] = pair_panel["total_shipped_to_network_qty"].fillna(0)
    pair_panel["fill_rate_proxy"] = 1 - (
        pair_panel["total_unmet_demand_qty"] / pair_panel["total_demand_qty"].replace(0, pd.NA)
    )

    lead_times = inbound_lead_time_by_warehouse(warehouse_distances)

    pair_panel = pair_panel.merge(config_df, on=["warehouse_id", "sku_id"], how="left")
    pair_panel = pair_panel.merge(products_df, on="sku_id", how="left")
    pair_panel = pair_panel.merge(warehouses_df, on="warehouse_id", how="left")
    pair_panel = pair_panel.merge(lead_times, on="warehouse_id", how="left")

    return pair_panel


def write_local_preprocessing_outputs(
    daily_demand_clean: pd.DataFrame,
    pair_panel: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write local artifacts for downstream notebooks and the demo."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    daily_path = output_dir / "daily_demand_clean.parquet"
    pair_path = output_dir / "pair_level_panel.parquet"

    daily_demand_clean.to_parquet(daily_path, index=False)
    pair_panel.to_parquet(pair_path, index=False)

    return {
        "daily_demand_clean": daily_path,
        "pair_level_panel": pair_path,
    }
