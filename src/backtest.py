import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pandas as pd
from src.metrics import pair_policy_cost_components, CostProxyConfig


def _is_likely_cumulative(series: pd.Series) -> bool:
    """Heuristic check for cumulative-style time series."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 5:
        return False
    diffs = s.diff().dropna()
    if diffs.empty:
        return False
    non_decreasing_share = float((diffs >= 0).mean())
    total_growth = float(s.iloc[-1] - s.iloc[0])
    typical_step = float(diffs.abs().median()) if pd.notna(diffs.abs().median()) else 0.0
    return non_decreasing_share >= 0.97 and total_growth > 0 and typical_step >= 0


def _to_daily_increments(series: pd.Series) -> pd.Series:
    """Convert cumulative values to daily increments with non-negative clipping."""
    s = pd.to_numeric(series, errors="coerce")
    inc = s.diff()
    if len(inc) > 0:
        inc.iloc[0] = s.iloc[0] if pd.notna(s.iloc[0]) else 0.0
    return inc.fillna(0.0).clip(lower=0.0)


def _round_nonnegative_units(value: float | int | None) -> int:
    """Round operational flows to whole non-negative units for replay."""
    try:
        if value is None or pd.isna(value):
            return 0
        numeric_value = float(value)
    except (TypeError, ValueError):
        return 0
    if numeric_value != numeric_value:  # NaN-safe check without extra pandas allocation
        return 0
    return int(max(round(numeric_value), 0))


def _resolve_replay_n_jobs(n_jobs: int | None) -> int:
    """Normalize requested workers for replay simulation."""
    try:
        parsed = int(n_jobs) if n_jobs is not None else 1
    except (TypeError, ValueError):
        parsed = 1
    if parsed <= 1:
        return 1
    cpu_count = os.cpu_count() or 1
    return max(1, min(parsed, cpu_count))


def _simulate_inventory_group(group: pd.DataFrame) -> list[dict[str, object]]:
    """Replay one (warehouse_id, sku_id) path and return row-wise simulation outputs."""
    group = group.sort_values("day_index").copy()
    wh_id = group["warehouse_id"].iloc[0]
    sku_id = group["sku_id"].iloc[0]
    group_results: list[dict[str, object]] = []

    for flow_col in ["production_qty", "received_qty", "shipped_to_network_qty"]:
        if flow_col in group.columns and _is_likely_cumulative(group[flow_col]):
            group[flow_col] = _to_daily_increments(group[flow_col])

    stock_is_cumulative = "stock_qty" in group.columns and _is_likely_cumulative(group["stock_qty"])

    first_observed_stock = group["stock_qty"].dropna()
    if (not first_observed_stock.empty) and (not stock_is_cumulative):
        current_inventory = float(first_observed_stock.iloc[0])
    else:
        current_inventory = float(group["initial_stock_units"].iloc[0])
    lead_time = int(group["lead_time_days"].iloc[0]) if "lead_time_days" in group.columns else 2
    pending_shipments: dict[int | float, float] = {}
    pending_policy_imports: dict[int | float, float] = {}

    for _, row in group.iterrows():
        day = row["day_index"]
        inbound_arrivals_qty = float(pending_shipments.pop(day, 0.0))
        policy_import_arrivals_qty = float(pending_policy_imports.pop(day, 0.0))
        current_inventory += inbound_arrivals_qty + policy_import_arrivals_qty

        production_qty = (
            row["recommended_production_rate_per_day"]
            if pd.notna(row.get("recommended_production_rate_per_day"))
            else (row["production_qty"] if pd.notna(row.get("production_qty")) else 0)
        )
        production_qty = _round_nonnegative_units(production_qty)
        current_inventory += production_qty

        shipped_to_network_qty = (
            row["recommended_export_qty_per_day"]
            if pd.notna(row.get("recommended_export_qty_per_day"))
            else (row["shipped_to_network_qty"] if pd.notna(row.get("shipped_to_network_qty")) else 0)
        )
        shipped_to_network_qty = _round_nonnegative_units(shipped_to_network_qty)
        current_inventory = max(current_inventory - shipped_to_network_qty, 0)

        policy_import_qty = 0
        policy_import_lead_time = (
            int(row["policy_import_lead_time_days"])
            if pd.notna(row.get("policy_import_lead_time_days"))
            else lead_time
        )

        demand = row["demand_qty"] if pd.notna(row["demand_qty"]) else 0
        actual_sales = min(current_inventory, demand)
        unmet = demand - actual_sales
        current_inventory -= actual_sales

        rop = row["reorder_point_units"]
        ss = row["safety_stock_units"]
        order_qty = 0
        configured_import_support = _round_nonnegative_units(row.get("recommended_import_qty_per_day"))
        if current_inventory <= rop and not pending_shipments and not pending_policy_imports:
            order_qty = _round_nonnegative_units(max(ss - current_inventory, 0))
            if order_qty > 0:
                if configured_import_support > 0:
                    policy_import_qty = order_qty
                    arrival_day = day + max(policy_import_lead_time, 1)
                    pending_policy_imports[arrival_day] = (
                        pending_policy_imports.get(arrival_day, 0.0) + policy_import_qty
                    )
                else:
                    arrival_day = day + lead_time
                    pending_shipments[arrival_day] = pending_shipments.get(arrival_day, 0.0) + order_qty

        group_results.append(
            {
                "day_index": day,
                "warehouse_id": wh_id,
                "sku_id": sku_id,
                "sim_stock_qty": current_inventory,
                "sim_unmet_qty": unmet,
                "sim_stockout_flag": 1 if current_inventory <= 0 and demand > 0 else 0,
                "sim_production_qty": production_qty,
                "sim_shipped_to_network_qty": shipped_to_network_qty,
                "sim_policy_import_qty": policy_import_qty,
                "sim_policy_import_arrivals_qty": policy_import_arrivals_qty,
                "sim_inbound_arrivals_qty": inbound_arrivals_qty,
                "sim_order_qty": order_qty,
            }
        )
    return group_results

def simulate_and_score_policies(
    pair_level_panel: pd.DataFrame, 
    cost_config: CostProxyConfig
) -> pd.DataFrame:
    """Calculates savings by comparing baseline vs adaptive costs."""
    results = []
    for _, row in pair_level_panel.iterrows():
        baseline_costs = pair_policy_cost_components(
            pair_row=row,
            reorder_point_units=row["reorder_point_units"],
            safety_stock_units=row["safety_stock_units"],
            config=cost_config
        )
        recommended_costs = pair_policy_cost_components(
            pair_row=row,
            reorder_point_units=row["recommended_reorder_point_units"],
            safety_stock_units=row["recommended_safety_stock_units"],
            config=cost_config
        )
        savings = baseline_costs["total_cost_proxy"] - recommended_costs["total_cost_proxy"]
        results.append({
            "warehouse_id": row["warehouse_id"],
            "sku_id": row["sku_id"],
            "baseline_total_cost": baseline_costs["total_cost_proxy"],
            "recommended_total_cost": recommended_costs["total_cost_proxy"],
            "realized_savings": savings
        })
    return pd.DataFrame(results)

def simulate_inventory_path(
    daily_demand: pd.DataFrame,
    policy: pd.DataFrame,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """
    Simplified day-by-day replay for inventory charts.

    The replay respects local production from the historical daily table, while
    inbound replenishment is generated by the candidate policy itself.
    Use ``n_jobs > 1`` to parallelize replay across warehouse-SKU groups.
    """
    df = daily_demand.merge(policy, on=["warehouse_id", "sku_id"], how="left")
    df = df.sort_values(["warehouse_id", "sku_id", "day_index"])
    groups = [group for _, group in df.groupby(["warehouse_id", "sku_id"], sort=False)]
    if not groups:
        return pd.DataFrame()

    resolved_n_jobs = _resolve_replay_n_jobs(n_jobs)
    if resolved_n_jobs > 1 and len(groups) > 1:
        max_workers = min(resolved_n_jobs, len(groups))
        chunksize = max(1, len(groups) // (max_workers * 4))
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                grouped_results = list(executor.map(_simulate_inventory_group, groups, chunksize=chunksize))
        except (PermissionError, OSError, RuntimeError, BrokenProcessPool):
            # Fall back to serial replay in constrained environments where
            # multiprocessing primitives are unavailable.
            grouped_results = [_simulate_inventory_group(group) for group in groups]
    else:
        grouped_results = [_simulate_inventory_group(group) for group in groups]

    results = [row for group_rows in grouped_results for row in group_rows]
    return pd.DataFrame(results)


def build_policy_frame_from_panel(
    panel: pd.DataFrame,
    reorder_point_col: str,
    safety_stock_col: str,
    production_rate_col: str | None = None,
    import_qty_col: str | None = None,
    export_qty_col: str | None = None,
    import_lead_time_col: str | None = None,
) -> pd.DataFrame:
    """
    Build a policy frame compatible with ``simulate_inventory_path`` from a pair-level panel.
    Optional policy-control columns default to NA so the simulator falls back to history.
    """
    policy = panel[
        [
            "warehouse_id",
            "sku_id",
            "initial_stock_units",
            "inbound_lead_time_days_median",
            reorder_point_col,
            safety_stock_col,
        ]
    ].copy()
    policy = policy.rename(
        columns={
            "inbound_lead_time_days_median": "lead_time_days",
            reorder_point_col: "reorder_point_units",
            safety_stock_col: "safety_stock_units",
        }
    )

    policy["recommended_production_rate_per_day"] = (
        pd.to_numeric(panel[production_rate_col], errors="coerce")
        if production_rate_col and production_rate_col in panel.columns
        else pd.NA
    )
    policy["recommended_import_qty_per_day"] = (
        pd.to_numeric(panel[import_qty_col], errors="coerce")
        if import_qty_col and import_qty_col in panel.columns
        else pd.NA
    )
    policy["recommended_export_qty_per_day"] = (
        pd.to_numeric(panel[export_qty_col], errors="coerce")
        if export_qty_col and export_qty_col in panel.columns
        else pd.NA
    )
    policy["policy_import_lead_time_days"] = (
        pd.to_numeric(panel[import_lead_time_col], errors="coerce")
        if import_lead_time_col and import_lead_time_col in panel.columns
        else pd.NA
    )
    return policy


def summarize_policy_simulation(
    sim_df: pd.DataFrame,
    daily_demand: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarize a policy replay at ``(warehouse_id, sku_id)`` level.
    """
    demand_summary = (
        daily_demand.groupby(["warehouse_id", "sku_id"], dropna=False)
        .agg(
            total_demand_qty=("demand_qty", lambda s: pd.to_numeric(s, errors="coerce").fillna(0.0).sum()),
            observed_stockout_days=("stockout_flag", lambda s: pd.Series(s).fillna(False).astype(bool).sum()),
            observed_unmet_qty=("unmet_demand_qty", lambda s: pd.to_numeric(s, errors="coerce").fillna(0.0).sum()),
            active_days=("day_index", "count"),
        )
        .reset_index()
    )

    sim_summary = (
        sim_df.groupby(["warehouse_id", "sku_id"], dropna=False)
        .agg(
            simulated_stockout_days=("sim_stockout_flag", "sum"),
            simulated_unmet_qty=("sim_unmet_qty", "sum"),
            simulated_avg_inventory=("sim_stock_qty", "mean"),
            simulated_total_import_arrivals=("sim_policy_import_arrivals_qty", "sum"),
            simulated_total_replenishment_arrivals=("sim_inbound_arrivals_qty", "sum"),
        )
        .reset_index()
    )

    summary = demand_summary.merge(sim_summary, on=["warehouse_id", "sku_id"], how="left")
    summary["simulated_stockout_days"] = summary["simulated_stockout_days"].fillna(0.0)
    summary["simulated_unmet_qty"] = summary["simulated_unmet_qty"].fillna(0.0)
    summary["simulated_avg_inventory"] = summary["simulated_avg_inventory"].fillna(0.0)
    summary["simulated_total_import_arrivals"] = summary["simulated_total_import_arrivals"].fillna(0.0)
    summary["simulated_total_replenishment_arrivals"] = summary["simulated_total_replenishment_arrivals"].fillna(0.0)
    summary["simulated_fill_rate"] = 1.0 - (
        summary["simulated_unmet_qty"] / summary["total_demand_qty"].where(summary["total_demand_qty"] > 0, 1.0)
    )
    summary["observed_fill_rate"] = 1.0 - (
        summary["observed_unmet_qty"] / summary["total_demand_qty"].where(summary["total_demand_qty"] > 0, 1.0)
    )
    return summary


def compare_policy_backtests(
    daily_demand: pd.DataFrame,
    baseline_policy: pd.DataFrame,
    recommended_policy: pd.DataFrame,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Replay baseline and recommended policies and return:
    - baseline simulation path
    - recommended simulation path
    - pair-level comparison table
    ``n_jobs`` is forwarded to ``simulate_inventory_path``.
    """
    baseline_sim = simulate_inventory_path(daily_demand, baseline_policy, n_jobs=n_jobs)
    recommended_sim = simulate_inventory_path(daily_demand, recommended_policy, n_jobs=n_jobs)

    baseline_summary = summarize_policy_simulation(baseline_sim, daily_demand).rename(
        columns={
            "simulated_stockout_days": "baseline_stockout_days",
            "simulated_unmet_qty": "baseline_unmet_qty",
            "simulated_avg_inventory": "baseline_avg_inventory",
            "simulated_total_import_arrivals": "baseline_total_import_arrivals",
            "simulated_total_replenishment_arrivals": "baseline_total_replenishment_arrivals",
            "simulated_fill_rate": "baseline_fill_rate",
        }
    )
    recommended_summary = summarize_policy_simulation(recommended_sim, daily_demand).rename(
        columns={
            "simulated_stockout_days": "recommended_stockout_days",
            "simulated_unmet_qty": "recommended_unmet_qty",
            "simulated_avg_inventory": "recommended_avg_inventory",
            "simulated_total_import_arrivals": "recommended_total_import_arrivals",
            "simulated_total_replenishment_arrivals": "recommended_total_replenishment_arrivals",
            "simulated_fill_rate": "recommended_fill_rate",
        }
    )

    comparison = baseline_summary.merge(
        recommended_summary[
            [
                "warehouse_id",
                "sku_id",
                "recommended_stockout_days",
                "recommended_unmet_qty",
                "recommended_avg_inventory",
                "recommended_total_import_arrivals",
                "recommended_total_replenishment_arrivals",
                "recommended_fill_rate",
            ]
        ],
        on=["warehouse_id", "sku_id"],
        how="left",
    )
    comparison["delta_stockout_days"] = comparison["recommended_stockout_days"] - comparison["baseline_stockout_days"]
    comparison["delta_unmet_qty"] = comparison["recommended_unmet_qty"] - comparison["baseline_unmet_qty"]
    comparison["delta_avg_inventory"] = comparison["recommended_avg_inventory"] - comparison["baseline_avg_inventory"]
    comparison["delta_fill_rate"] = comparison["recommended_fill_rate"] - comparison["baseline_fill_rate"]
    return baseline_sim, recommended_sim, comparison


def compare_policy_to_baseline_summary(
    daily_demand: pd.DataFrame,
    baseline_summary: pd.DataFrame,
    recommended_policy: pd.DataFrame,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Replay only the recommended policy and compare it against a precomputed
    baseline summary. This avoids rerunning the baseline simulation repeatedly
    during parameter calibration. ``n_jobs`` is forwarded to replay execution.
    """
    recommended_sim = simulate_inventory_path(daily_demand, recommended_policy, n_jobs=n_jobs)
    recommended_summary = summarize_policy_simulation(recommended_sim, daily_demand).rename(
        columns={
            "simulated_stockout_days": "recommended_stockout_days",
            "simulated_unmet_qty": "recommended_unmet_qty",
            "simulated_avg_inventory": "recommended_avg_inventory",
            "simulated_total_import_arrivals": "recommended_total_import_arrivals",
            "simulated_total_replenishment_arrivals": "recommended_total_replenishment_arrivals",
            "simulated_fill_rate": "recommended_fill_rate",
        }
    )

    comparison = baseline_summary.merge(
        recommended_summary[
            [
                "warehouse_id",
                "sku_id",
                "recommended_stockout_days",
                "recommended_unmet_qty",
                "recommended_avg_inventory",
                "recommended_total_import_arrivals",
                "recommended_total_replenishment_arrivals",
                "recommended_fill_rate",
            ]
        ],
        on=["warehouse_id", "sku_id"],
        how="left",
    )
    comparison["delta_stockout_days"] = comparison["recommended_stockout_days"] - comparison["baseline_stockout_days"]
    comparison["delta_unmet_qty"] = comparison["recommended_unmet_qty"] - comparison["baseline_unmet_qty"]
    comparison["delta_avg_inventory"] = comparison["recommended_avg_inventory"] - comparison["baseline_avg_inventory"]
    comparison["delta_fill_rate"] = comparison["recommended_fill_rate"] - comparison["baseline_fill_rate"]
    return recommended_sim, comparison


def apply_replay_acceptance_filter(
    pair_level_panel: pd.DataFrame,
    recommendations: pd.DataFrame,
    comparison: pd.DataFrame,
    fill_rate_tolerance: float = -0.005,
) -> pd.DataFrame:
    """
    Convert raw recommendations into deployed recommendations by retaining the
    baseline policy whenever replay service gets worse than the allowed tolerance.
    """
    key_cols = ["warehouse_id", "sku_id"]
    baseline_cols = [
        "reorder_point_units",
        "safety_stock_units",
        "avg_production_qty",
        "baseline_service_cost",
        "baseline_holding_cost",
        "baseline_redistribution_cost",
        "baseline_total_cost_proxy",
        "baseline_implied_service_level",
    ]
    available_baseline_cols = [col for col in baseline_cols if col in recommendations.columns]
    deployed = recommendations.merge(
        pair_level_panel[key_cols + ["reorder_point_units", "safety_stock_units", "avg_production_qty"]],
        on=key_cols,
        how="left",
        suffixes=("", "_baseline_src"),
    ).merge(
        comparison[key_cols + ["delta_stockout_days", "delta_unmet_qty", "delta_fill_rate", "delta_avg_inventory"]],
        on=key_cols,
        how="left",
    )

    accept_mask = (
        deployed["delta_stockout_days"].fillna(0.0) <= 0.0
    ) & (
        deployed["delta_unmet_qty"].fillna(0.0) <= 0.0
    ) & (
        deployed["delta_fill_rate"].fillna(0.0) >= fill_rate_tolerance
    )

    reject_mask = ~accept_mask
    deployed["deployment_status"] = "accepted"
    deployed.loc[reject_mask, "deployment_status"] = "baseline_retained"

    baseline_reorder_col = "reorder_point_units_baseline_src" if "reorder_point_units_baseline_src" in deployed.columns else "reorder_point_units"
    baseline_safety_col = "safety_stock_units_baseline_src" if "safety_stock_units_baseline_src" in deployed.columns else "safety_stock_units"
    baseline_production_col = "avg_production_qty_baseline_src" if "avg_production_qty_baseline_src" in deployed.columns else "avg_production_qty"

    deployed.loc[reject_mask, "recommended_reorder_point_units"] = deployed.loc[reject_mask, baseline_reorder_col]
    deployed.loc[reject_mask, "recommended_safety_stock_units"] = deployed.loc[reject_mask, baseline_safety_col]
    deployed.loc[reject_mask, "recommended_production_rate_per_day"] = deployed.loc[reject_mask, baseline_production_col].fillna(0.0)
    for col in [
        "recommended_import_qty_per_day",
        "recommended_export_qty_per_day",
        "uncovered_import_need_qty_per_day",
        "production_reduction_recommendation_qty_per_day",
    ]:
        if col in deployed.columns:
            deployed.loc[reject_mask, col] = 0.0
    for col in ["recommended_import_source_warehouse", "source_lead_time_days", "source_distance_km", "source_surplus_after_allocation"]:
        if col in deployed.columns:
            deployed.loc[reject_mask, col] = pd.NA

    replacement_map = {
        "recommended_service_cost": "baseline_service_cost",
        "recommended_holding_cost": "baseline_holding_cost",
        "recommended_redistribution_cost": "baseline_redistribution_cost",
        "recommended_total_cost_proxy": "baseline_total_cost_proxy",
        "recommended_implied_service_level": "baseline_implied_service_level",
    }
    for target_col, source_col in replacement_map.items():
        if target_col in deployed.columns and source_col in deployed.columns:
            deployed.loc[reject_mask, target_col] = deployed.loc[reject_mask, source_col]

    if "expected_total_cost_proxy_improvement" in deployed.columns and "baseline_total_cost_proxy" in deployed.columns and "recommended_total_cost_proxy" in deployed.columns:
        deployed["expected_total_cost_proxy_improvement"] = (
            deployed["baseline_total_cost_proxy"] - deployed["recommended_total_cost_proxy"]
        )

    if "production_posture" in deployed.columns:
        deployed.loc[reject_mask, "production_posture"] = "baseline_retained"
    if "production_posture_reason" in deployed.columns:
        deployed.loc[
            reject_mask,
            "production_posture_reason",
        ] = (
            "Candidate recommendation underperformed baseline in replay service metrics, "
            "so baseline policy is retained as deployed policy."
        )

    drop_cols = [col for col in deployed.columns if col.endswith("_baseline_src")]
    if drop_cols:
        deployed = deployed.drop(columns=drop_cols)
    return deployed
