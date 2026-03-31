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


def _safe_int(value: float | int | None, default: int = 0) -> int:
    try:
        if value is None or pd.isna(value):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _collect_due_arrivals(pending: dict[int | float, float], day: int | float) -> float:
    """
    Collect all arrivals due on or before ``day``.

    Pair histories may skip some day_index values. In that case, arrivals
    scheduled on missing days must be delivered on the next available row.
    """
    if not pending:
        return 0.0
    due_keys = [key for key in pending.keys() if key <= day]
    if not due_keys:
        return 0.0
    total = 0.0
    for key in due_keys:
        total += float(pending.pop(key, 0.0))
    return float(total)


def _row_value_with_suffixes(row: pd.Series, key: str, default: object = pd.NA):
    for candidate in (key, f"{key}_x", f"{key}_y"):
        if candidate in row.index:
            value = row.get(candidate, default)
            if pd.notna(value):
                return value
    return default


def _simulate_inventory_sku_network(sku_df: pd.DataFrame) -> list[dict[str, object]]:
    """
    Replay one SKU across all warehouses with conserved inter-warehouse transfers.

    Historical ``received_qty`` / ``shipped_to_network_qty`` are treated as
    fixed exogenous flows from the dataset. Additional network transfers are
    executed only when a destination requests policy import, and each dispatched
    unit is subtracted from a source warehouse and scheduled to arrive at a
    destination after lead time.
    """
    sku_df = sku_df.sort_values(["warehouse_id", "day_index"]).copy()
    sku_id = sku_df["sku_id"].iloc[0]
    warehouse_ids = list(dict.fromkeys(sku_df["warehouse_id"].tolist()))
    single_warehouse_mode = len(warehouse_ids) == 1
    day_index_values = sorted(sku_df["day_index"].unique())

    row_lookup: dict[object, dict[object, pd.Series]] = {}
    config_by_wh: dict[object, dict[str, object]] = {}

    inventory_by_wh: dict[object, float] = {}
    pending_supplier_shipments: dict[object, dict[object, float]] = {wh: {} for wh in warehouse_ids}
    pending_policy_imports: dict[object, dict[object, float]] = {wh: {} for wh in warehouse_ids}

    for wh_id in warehouse_ids:
        wh_df = sku_df.loc[sku_df["warehouse_id"] == wh_id].sort_values("day_index").copy()
        for flow_col in ["production_qty", "received_qty", "shipped_to_network_qty"]:
            if flow_col in wh_df.columns and _is_likely_cumulative(wh_df[flow_col]):
                wh_df[flow_col] = _to_daily_increments(wh_df[flow_col])

        stock_is_cumulative = "stock_qty" in wh_df.columns and _is_likely_cumulative(wh_df["stock_qty"])
        first_observed_stock = wh_df["stock_qty"].dropna() if "stock_qty" in wh_df.columns else pd.Series(dtype=float)
        if (not first_observed_stock.empty) and (not stock_is_cumulative):
            start_inventory = float(first_observed_stock.iloc[0])
        else:
            start_inventory = float(_row_value_with_suffixes(wh_df.iloc[0], "initial_stock_units", 0.0) or 0.0)
        inventory_by_wh[wh_id] = max(start_inventory, 0.0)

        first_row = wh_df.iloc[0]
        config_by_wh[wh_id] = {
            "lead_time_days": max(_safe_int(_row_value_with_suffixes(first_row, "lead_time_days", 2), default=2), 1),
            "rop": float(_row_value_with_suffixes(first_row, "reorder_point_units", 0.0) or 0.0),
            "ss": float(_row_value_with_suffixes(first_row, "safety_stock_units", 0.0) or 0.0),
            "recommended_import_cap": _round_nonnegative_units(_row_value_with_suffixes(first_row, "recommended_import_qty_per_day", pd.NA)),
            "recommended_export_cap": _round_nonnegative_units(_row_value_with_suffixes(first_row, "recommended_export_qty_per_day", pd.NA)),
            "preferred_import_source": _row_value_with_suffixes(first_row, "recommended_import_source_warehouse", pd.NA),
            "policy_import_lead_time_days": max(
                _safe_int(
                    _row_value_with_suffixes(first_row, "policy_import_lead_time_days", pd.NA),
                    default=_safe_int(_row_value_with_suffixes(first_row, "lead_time_days", 2), default=2),
                ),
                1,
            ),
        }
        row_lookup[wh_id] = {row["day_index"]: row for _, row in wh_df.iterrows()}

    results: list[dict[str, object]] = []

    for day in day_index_values:
        day_metrics: dict[object, dict[str, float]] = {
            wh: {
                "inbound_arrivals_qty": 0.0,
                "policy_import_arrivals_qty": 0.0,
                "observed_received_qty": 0.0,
                "production_qty": 0.0,
                "demand": 0.0,
                "actual_sales": 0.0,
                "unmet": 0.0,
                "order_qty": 0.0,
                "policy_import_request_qty": 0.0,
                "policy_import_qty": 0.0,
                "observed_shipped_to_network_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            }
            for wh in warehouse_ids
        }

        # 1) Apply arrivals and production before demand.
        for wh_id in warehouse_ids:
            cfg = config_by_wh[wh_id]
            row = row_lookup[wh_id].get(day)

            inbound_arrivals_qty = _collect_due_arrivals(pending_supplier_shipments[wh_id], day)
            policy_import_arrivals_qty = _collect_due_arrivals(pending_policy_imports[wh_id], day)
            observed_received_qty = (
                _round_nonnegative_units(_row_value_with_suffixes(row, "received_qty", pd.NA))
                if row is not None
                else 0
            )
            inventory_by_wh[wh_id] += inbound_arrivals_qty + policy_import_arrivals_qty + observed_received_qty

            if row is not None and pd.notna(_row_value_with_suffixes(row, "recommended_production_rate_per_day", pd.NA)):
                production_qty = _round_nonnegative_units(_row_value_with_suffixes(row, "recommended_production_rate_per_day", pd.NA))
            elif row is not None:
                production_qty = _round_nonnegative_units(_row_value_with_suffixes(row, "production_qty", pd.NA))
            else:
                production_qty = 0
            inventory_by_wh[wh_id] += production_qty

            demand_qty = 0.0
            if row is not None and pd.notna(_row_value_with_suffixes(row, "demand_qty", pd.NA)):
                demand_qty = float(_row_value_with_suffixes(row, "demand_qty", 0.0) or 0.0)
            actual_sales = min(inventory_by_wh[wh_id], demand_qty)
            unmet = max(demand_qty - actual_sales, 0.0)
            inventory_by_wh[wh_id] -= actual_sales

            day_metrics[wh_id]["inbound_arrivals_qty"] = inbound_arrivals_qty
            day_metrics[wh_id]["policy_import_arrivals_qty"] = policy_import_arrivals_qty
            day_metrics[wh_id]["observed_received_qty"] = float(observed_received_qty)
            day_metrics[wh_id]["production_qty"] = float(production_qty)
            day_metrics[wh_id]["demand"] = demand_qty
            day_metrics[wh_id]["actual_sales"] = actual_sales
            day_metrics[wh_id]["unmet"] = unmet

            observed_shipped_to_network_qty = (
                _round_nonnegative_units(_row_value_with_suffixes(row, "shipped_to_network_qty", pd.NA))
                if row is not None
                else 0
            )
            observed_shipped_to_network_qty = min(
                observed_shipped_to_network_qty,
                _round_nonnegative_units(inventory_by_wh[wh_id]),
            )
            inventory_by_wh[wh_id] = max(inventory_by_wh[wh_id] - observed_shipped_to_network_qty, 0.0)
            day_metrics[wh_id]["observed_shipped_to_network_qty"] = float(observed_shipped_to_network_qty)
            day_metrics[wh_id]["shipped_to_network_qty"] = float(observed_shipped_to_network_qty)

            # Preserve the historical single-warehouse replay semantics for
            # additional local outbound policy controls when they are supplied.
            if single_warehouse_mode and row is not None and pd.notna(
                _row_value_with_suffixes(row, "recommended_export_qty_per_day", pd.NA)
            ):
                policy_export_qty = _round_nonnegative_units(
                    _row_value_with_suffixes(row, "recommended_export_qty_per_day", pd.NA)
                )
                policy_export_qty = min(policy_export_qty, _round_nonnegative_units(inventory_by_wh[wh_id]))
                inventory_by_wh[wh_id] = max(inventory_by_wh[wh_id] - policy_export_qty, 0.0)
                day_metrics[wh_id]["shipped_to_network_qty"] += float(policy_export_qty)

            # Compute replenishment request after demand and outbound flows.
            has_pending_local = bool(pending_supplier_shipments[wh_id]) or bool(pending_policy_imports[wh_id])
            order_qty = 0
            policy_import_request_qty = 0
            if inventory_by_wh[wh_id] <= cfg["rop"] and not has_pending_local:
                order_qty = _round_nonnegative_units(max(cfg["ss"] - inventory_by_wh[wh_id], 0.0))
                import_cap = int(cfg["recommended_import_cap"])
                if order_qty > 0 and import_cap > 0:
                    if single_warehouse_mode:
                        policy_import_request_qty = order_qty
                    else:
                        policy_import_request_qty = min(order_qty, import_cap)
                        supplier_fallback_qty = max(order_qty - policy_import_request_qty, 0)
                        if supplier_fallback_qty > 0:
                            arrival_day = day + int(cfg["lead_time_days"])
                            pending_supplier_shipments[wh_id][arrival_day] = (
                                pending_supplier_shipments[wh_id].get(arrival_day, 0.0) + float(supplier_fallback_qty)
                            )
                elif order_qty > 0:
                    arrival_day = day + int(cfg["lead_time_days"])
                    pending_supplier_shipments[wh_id][arrival_day] = (
                        pending_supplier_shipments[wh_id].get(arrival_day, 0.0) + float(order_qty)
                    )

            day_metrics[wh_id]["order_qty"] = float(order_qty)
            day_metrics[wh_id]["policy_import_request_qty"] = float(policy_import_request_qty)

            if single_warehouse_mode and policy_import_request_qty > 0:
                arrival_day = day + int(cfg["policy_import_lead_time_days"])
                pending_policy_imports[wh_id][arrival_day] = (
                    pending_policy_imports[wh_id].get(arrival_day, 0.0) + float(policy_import_request_qty)
                )
                day_metrics[wh_id]["policy_import_qty"] = float(policy_import_request_qty)

        # 2) Allocate network imports with source-constrained dispatch.
        if single_warehouse_mode:
            for wh_id in warehouse_ids:
                demand = day_metrics[wh_id]["demand"]
                results.append(
                    {
                        "day_index": day,
                        "warehouse_id": wh_id,
                        "sku_id": sku_id,
                        "sim_stock_qty": max(float(inventory_by_wh[wh_id]), 0.0),
                        "sim_unmet_qty": float(day_metrics[wh_id]["unmet"]),
                        "sim_stockout_flag": 1 if inventory_by_wh[wh_id] <= 0 and demand > 0 else 0,
                        "sim_production_qty": float(day_metrics[wh_id]["production_qty"]),
                        "sim_shipped_to_network_qty": float(day_metrics[wh_id]["shipped_to_network_qty"]),
                        "sim_policy_import_qty": float(day_metrics[wh_id]["policy_import_qty"]),
                        "sim_policy_import_arrivals_qty": float(day_metrics[wh_id]["policy_import_arrivals_qty"]),
                        "sim_observed_received_qty": float(day_metrics[wh_id]["observed_received_qty"]),
                        "sim_observed_shipped_to_network_qty": float(day_metrics[wh_id]["observed_shipped_to_network_qty"]),
                        "sim_inbound_arrivals_qty": float(day_metrics[wh_id]["inbound_arrivals_qty"]),
                        "sim_order_qty": float(day_metrics[wh_id]["order_qty"]),
                    }
                )
            continue

        export_capacity_remaining = {
            wh: float(config_by_wh[wh]["recommended_export_cap"])
            for wh in warehouse_ids
            if int(config_by_wh[wh]["recommended_export_cap"]) > 0
        }
        import_requests = {
            wh: float(day_metrics[wh]["policy_import_request_qty"])
            for wh in warehouse_ids
            if day_metrics[wh]["policy_import_request_qty"] > 0
        }

        for dest_wh in sorted(import_requests.keys()):
            requested = import_requests[dest_wh]
            if requested <= 0:
                continue
            cfg_dest = config_by_wh[dest_wh]
            remaining = requested

            preferred = cfg_dest["preferred_import_source"]
            candidate_sources: list[object] = []
            if preferred in export_capacity_remaining and preferred != dest_wh:
                candidate_sources.append(preferred)
            candidate_sources.extend(
                source_wh
                for source_wh in sorted(export_capacity_remaining.keys())
                if source_wh not in candidate_sources and source_wh != dest_wh
            )

            for source_wh in candidate_sources:
                if remaining <= 0:
                    break
                source_capacity = export_capacity_remaining.get(source_wh, 0.0)
                if source_capacity <= 0:
                    continue
                source_available_inventory = max(inventory_by_wh[source_wh], 0.0)
                transfer_qty = min(remaining, source_capacity, source_available_inventory)
                transfer_qty = float(_round_nonnegative_units(transfer_qty))
                if transfer_qty <= 0:
                    continue

                inventory_by_wh[source_wh] = max(inventory_by_wh[source_wh] - transfer_qty, 0.0)
                export_capacity_remaining[source_wh] = max(source_capacity - transfer_qty, 0.0)
                remaining -= transfer_qty

                arrival_day = day + int(cfg_dest["policy_import_lead_time_days"])
                pending_policy_imports[dest_wh][arrival_day] = (
                    pending_policy_imports[dest_wh].get(arrival_day, 0.0) + transfer_qty
                )
                day_metrics[source_wh]["shipped_to_network_qty"] += transfer_qty
                day_metrics[dest_wh]["policy_import_qty"] += transfer_qty

            # If network cannot fully satisfy requested policy import, fall back to
            # standard supplier replenishment for the unmet remainder.
            if remaining > 0:
                supplier_fallback_qty = float(_round_nonnegative_units(remaining))
                if supplier_fallback_qty > 0:
                    arrival_day = day + int(cfg_dest["lead_time_days"])
                    pending_supplier_shipments[dest_wh][arrival_day] = (
                        pending_supplier_shipments[dest_wh].get(arrival_day, 0.0) + supplier_fallback_qty
                    )

        # 3) Emit daily rows after transfers have been applied at source side.
        for wh_id in warehouse_ids:
            demand = day_metrics[wh_id]["demand"]
            results.append(
                {
                    "day_index": day,
                    "warehouse_id": wh_id,
                    "sku_id": sku_id,
                    "sim_stock_qty": max(float(inventory_by_wh[wh_id]), 0.0),
                    "sim_unmet_qty": float(day_metrics[wh_id]["unmet"]),
                    "sim_stockout_flag": 1 if inventory_by_wh[wh_id] <= 0 and demand > 0 else 0,
                    "sim_production_qty": float(day_metrics[wh_id]["production_qty"]),
                    "sim_shipped_to_network_qty": float(day_metrics[wh_id]["shipped_to_network_qty"]),
                    "sim_policy_import_qty": float(day_metrics[wh_id]["policy_import_qty"]),
                    "sim_policy_import_arrivals_qty": float(day_metrics[wh_id]["policy_import_arrivals_qty"]),
                    "sim_observed_received_qty": float(day_metrics[wh_id]["observed_received_qty"]),
                    "sim_observed_shipped_to_network_qty": float(day_metrics[wh_id]["observed_shipped_to_network_qty"]),
                    "sim_inbound_arrivals_qty": float(day_metrics[wh_id]["inbound_arrivals_qty"]),
                    "sim_order_qty": float(day_metrics[wh_id]["order_qty"]),
                }
            )
    return results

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
    Day-by-day replay for inventory charts using strict network-level
    inter-warehouse flow conservation across all warehouses of each SKU.
    """
    df = daily_demand.merge(policy, on=["warehouse_id", "sku_id"], how="left")
    df = df.sort_values(["warehouse_id", "sku_id", "day_index"])
    groups = [group for _, group in df.groupby(["sku_id"], sort=False)]
    replay_fn = _simulate_inventory_sku_network
    if not groups:
        return pd.DataFrame()

    resolved_n_jobs = _resolve_replay_n_jobs(n_jobs)
    if resolved_n_jobs > 1 and len(groups) > 1:
        max_workers = min(resolved_n_jobs, len(groups))
        chunksize = max(1, len(groups) // (max_workers * 4))
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                grouped_results = list(executor.map(replay_fn, groups, chunksize=chunksize))
        except (PermissionError, OSError, RuntimeError, BrokenProcessPool):
            # Fall back to serial replay in constrained environments where
            # multiprocessing primitives are unavailable.
            grouped_results = [replay_fn(group) for group in groups]
    else:
        grouped_results = [replay_fn(group) for group in groups]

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
    import_source_col: str | None = None,
    include_advisory_network_controls: bool = False,
) -> pd.DataFrame:
    """
    Build a policy frame compatible with ``simulate_inventory_path`` from a pair-level panel.
    By default, replay/deployment enforces only inventory and production controls.
    Advisory network redistribution fields are included only when explicitly requested.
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
    if include_advisory_network_controls:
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
        policy["recommended_import_source_warehouse"] = (
            panel[import_source_col]
            if import_source_col and import_source_col in panel.columns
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
    demand_input = daily_demand.copy()
    for required_col, default_value in {
        "demand_qty": 0.0,
        "stockout_flag": False,
        "unmet_demand_qty": 0.0,
    }.items():
        if required_col not in demand_input.columns:
            demand_input[required_col] = default_value

    demand_summary = (
        demand_input.groupby(["warehouse_id", "sku_id"], dropna=False)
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
            simulated_total_observed_receipts=("sim_observed_received_qty", "sum"),
            simulated_total_network_shipments=("sim_shipped_to_network_qty", "sum"),
            simulated_total_replenishment_arrivals=("sim_inbound_arrivals_qty", "sum"),
        )
        .reset_index()
    )

    summary = demand_summary.merge(sim_summary, on=["warehouse_id", "sku_id"], how="left")
    summary["simulated_stockout_days"] = summary["simulated_stockout_days"].fillna(0.0)
    summary["simulated_unmet_qty"] = summary["simulated_unmet_qty"].fillna(0.0)
    summary["simulated_avg_inventory"] = summary["simulated_avg_inventory"].fillna(0.0)
    summary["simulated_total_import_arrivals"] = summary["simulated_total_import_arrivals"].fillna(0.0)
    summary["simulated_total_observed_receipts"] = summary["simulated_total_observed_receipts"].fillna(0.0)
    summary["simulated_total_network_shipments"] = summary["simulated_total_network_shipments"].fillna(0.0)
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
    ``n_jobs`` is forwarded to replay execution.
    """
    baseline_sim = simulate_inventory_path(
        daily_demand,
        baseline_policy,
        n_jobs=n_jobs,
    )
    recommended_sim = simulate_inventory_path(
        daily_demand,
        recommended_policy,
        n_jobs=n_jobs,
    )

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
    recommended_sim = simulate_inventory_path(
        daily_demand,
        recommended_policy,
        n_jobs=n_jobs,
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
    return recommended_sim, comparison


def apply_replay_acceptance_filter(
    pair_level_panel: pd.DataFrame,
    recommendations: pd.DataFrame,
    comparison: pd.DataFrame,
    fill_rate_tolerance: float = -0.005,
    max_cost_increase_ratio: float = 0.25,
) -> pd.DataFrame:
    """
    Convert raw recommendations into deployed recommendations by retaining the
    baseline policy whenever replay service gets worse than the allowed tolerance
    or the expected proxy cost increases beyond an allowed threshold.
    """
    key_cols = ["warehouse_id", "sku_id"]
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

    service_accept_mask = (
        deployed["delta_stockout_days"].fillna(0.0) <= 0.0
    ) & (
        deployed["delta_unmet_qty"].fillna(0.0) <= 0.0
    ) & (
        deployed["delta_fill_rate"].fillna(0.0) >= fill_rate_tolerance
    )
    accept_mask = service_accept_mask.copy()

    if {"baseline_total_cost_proxy", "recommended_total_cost_proxy"}.issubset(deployed.columns):
        baseline_cost = pd.to_numeric(deployed["baseline_total_cost_proxy"], errors="coerce")
        recommended_cost = pd.to_numeric(deployed["recommended_total_cost_proxy"], errors="coerce")
        allowed_ratio = max(float(max_cost_increase_ratio), 0.0)
        cost_accept_mask = (baseline_cost <= 0.0) | (
            recommended_cost <= baseline_cost * (1.0 + allowed_ratio)
        )
        accept_mask = accept_mask & cost_accept_mask.fillna(False)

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
        cost_reject_mask = pd.Series(False, index=deployed.index)
        if {"baseline_total_cost_proxy", "recommended_total_cost_proxy"}.issubset(deployed.columns):
            baseline_cost = pd.to_numeric(deployed["baseline_total_cost_proxy"], errors="coerce")
            recommended_cost = pd.to_numeric(deployed["recommended_total_cost_proxy"], errors="coerce")
            allowed_ratio = max(float(max_cost_increase_ratio), 0.0)
            cost_reject_mask = (baseline_cost > 0.0) & (
                recommended_cost > baseline_cost * (1.0 + allowed_ratio)
            )
        service_reject_mask = reject_mask & (~cost_reject_mask)
        deployed.loc[
            service_reject_mask,
            "production_posture_reason",
        ] = (
            "Candidate recommendation underperformed baseline in replay service metrics, "
            "so baseline policy is retained as deployed policy."
        )
        deployed.loc[
            reject_mask & cost_reject_mask,
            "production_posture_reason",
        ] = (
            "Candidate recommendation passed or tied service metrics but exceeded the "
            "allowed proxy cost increase threshold, so baseline policy is retained."
        )

    drop_cols = [col for col in deployed.columns if col.endswith("_baseline_src")]
    if drop_cols:
        deployed = deployed.drop(columns=drop_cols)
    return deployed
