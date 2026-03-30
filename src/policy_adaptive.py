from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from itertools import repeat
from statistics import NormalDist

import numpy as np
import pandas as pd

from src.metrics import CostProxyConfig, pair_policy_cost_components


SERVICE_LEVEL_TO_Z = {
    0.90: 1.28,
    0.95: 1.64,
    0.975: 1.96,
    0.99: 2.33,
    0.995: 2.58,
    0.999: 3.09, 
}

@dataclass(frozen=True)
class PolicySearchConfig:
    service_levels: tuple[float, ...] = (0.90, 0.95, 0.975, 0.99)
    extra_safety_days: tuple[float, ...] = (0.0, 1.0, 2.0)
    restore_gap_days: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 5.0)
    baseline_scale_factors: tuple[float, ...] = (0.75, 0.9, 1.0, 1.1, 1.25)
    minimum_reorder_point_units: int = 1
    minimum_safety_stock_units: int = 1


@dataclass(frozen=True)
class IntegratedMILPConfig:
    horizon_days: int = 28
    solver_names: tuple[str, ...] = ("SCIP", "CBC_MIXED_INTEGER_PROGRAMMING")
    time_limit_seconds: float = 20.0
    mip_relative_gap: float = 0.01
    enforce_route_fixed_costs: bool = True


class IntegratedMILPSolveError(RuntimeError):
    """Structured MILP solve failure with exact solver status metadata."""

    def __init__(self, *, sku_id: str, status_name: str, status_code: int, wall_time_ms: int | None) -> None:
        self.sku_id = sku_id
        self.status_name = status_name
        self.status_code = int(status_code)
        self.wall_time_ms = None if wall_time_ms is None else int(wall_time_ms)
        detail = f"Integrated MILP status={status_name} (code={status_code}) for SKU '{sku_id}'"
        if self.wall_time_ms is not None:
            detail += f" after {self.wall_time_ms} ms"
        super().__init__(detail + ".")


def _to_scalar(value: object) -> object:
    """Unwrap duplicate-label Series values into a single scalar."""
    if isinstance(value, pd.Series):
        if value.empty:
            return np.nan
        non_null = value.dropna()
        return non_null.iloc[0] if not non_null.empty else value.iloc[0]
    return value


def _to_nonnegative_float(value: object, default: float = 0.0) -> float:
    numeric = pd.to_numeric(pd.Series([_to_scalar(value)]), errors="coerce").fillna(default).iloc[0]
    return float(max(float(numeric), 0.0))


def _isolation_factor_for_pair(pair_row: pd.Series | dict, cost_config: CostProxyConfig) -> float:
    row = pair_row if isinstance(pair_row, dict) else pair_row.to_dict()
    lead_time_days = _to_nonnegative_float(row.get("inbound_lead_time_days_median", 1.0), default=1.0)
    inbound_distance_km = _to_nonnegative_float(row.get("inbound_distance_km_median", 0.0), default=0.0)
    lead_time_score = lead_time_days / max(float(cost_config.lead_time_normalizer_days), 1e-9)
    distance_score = inbound_distance_km / max(float(cost_config.distance_normalizer_km), 1e-9)
    isolation_score = 0.5 * lead_time_score + 0.5 * distance_score
    return float(1.0 + float(cost_config.isolation_penalty_weight) * isolation_score)


def _build_recent_demand_window(daily_demand: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    demand = daily_demand.copy()
    demand["day_index"] = pd.to_numeric(demand["day_index"], errors="coerce")
    demand["demand_qty"] = pd.to_numeric(demand["demand_qty"], errors="coerce").fillna(0.0).clip(lower=0.0)
    demand = demand.dropna(subset=["day_index", "warehouse_id", "sku_id"])
    if demand.empty:
        return demand
    max_day = int(demand["day_index"].max())
    min_day = max_day - max(int(horizon_days), 1) + 1
    return demand.loc[demand["day_index"] >= min_day].copy()

def service_level_to_z(service_level: float) -> float:
    """
    Convert a service level into a Z-score with continuous interpolation.

    This keeps slider-driven values like 0.98 meaningful instead of silently
    falling back to the nearest hard-coded level.
    """
    service_level = float(service_level)
    service_level = min(max(service_level, 0.5001), 0.9999)
    return float(NormalDist().inv_cdf(service_level))


def implied_cycle_service_level(
    avg_demand_qty: float,
    demand_std_qty: float,
    lead_time_days: float,
    reorder_point_units: float,
) -> float:
    """
    Approximate cycle service level implied by the reorder point under a Normal approximation.
    """
    lead_time_days = max(float(lead_time_days), 1.0)
    lead_time_mean = max(float(avg_demand_qty), 0.0) * lead_time_days
    lead_time_std = max(float(demand_std_qty), 0.0) * np.sqrt(lead_time_days)

    if lead_time_mean <= 0:
        return 1.0
    if lead_time_std <= 0:
        return 1.0 if float(reorder_point_units) >= lead_time_mean else 0.0

    z_value = (float(reorder_point_units) - lead_time_mean) / lead_time_std
    return float(NormalDist().cdf(z_value))


def _best_lower_production_rate(
    avg_demand_qty: float,
    avg_stock_qty: float,
    recommended_safety_stock_units: float,
    total_shipped_to_network_qty: float,
    active_days: float,
    configured_production_rate: float,
    depletion_horizon_days: float = 21.0,
) -> float:
    """
    Heuristic best lower production target.

    Target output covers local demand plus observed average network outbound,
    while burning down excess stock above the recommended safety target over a
    finite horizon.
    """
    avg_demand_qty = max(float(avg_demand_qty), 0.0)
    avg_stock_qty = max(float(avg_stock_qty), 0.0)
    recommended_safety_stock_units = max(float(recommended_safety_stock_units), 0.0)
    total_shipped_to_network_qty = max(float(total_shipped_to_network_qty), 0.0)
    active_days = max(float(active_days), 1.0)
    configured_production_rate = max(float(configured_production_rate), 0.0)
    depletion_horizon_days = max(float(depletion_horizon_days), 1.0)

    avg_network_outbound_per_day = total_shipped_to_network_qty / active_days
    excess_stock_units = max(avg_stock_qty - recommended_safety_stock_units, 0.0)
    stock_burn_down_per_day = excess_stock_units / depletion_horizon_days

    target_rate = avg_demand_qty + avg_network_outbound_per_day - stock_burn_down_per_day
    target_rate = min(max(target_rate, 0.0), configured_production_rate)
    return float(np.ceil(target_rate))


def _minimum_active_production_rate(
    configured_production_rate: float,
    avg_production_qty: float,
    avg_demand_qty: float,
) -> float:
    """
    Keep local production active at a small positive floor when pause is disallowed.
    """
    configured_production_rate = max(float(configured_production_rate), 0.0)
    avg_production_qty = max(float(avg_production_qty), 0.0)
    avg_demand_qty = max(float(avg_demand_qty), 0.0)
    available_cap = max(configured_production_rate, avg_production_qty, 0.0)
    if available_cap <= 0.0:
        return 0.0
    floor_units = float(np.ceil(max(1.0, avg_demand_qty * 0.01)))
    return float(min(floor_units, available_cap))


def recommend_production_posture(
    pair_row: pd.Series | dict,
    recommended_reorder_point_units: float,
    recommended_safety_stock_units: float,
) -> dict[str, float | str]:
    """
    Rule-based production decision layer on top of the inventory policy.
    """
    row = pair_row if isinstance(pair_row, dict) else pair_row.to_dict()

    avg_demand_qty = max(float(row.get("avg_demand_qty", 0.0) or 0.0), 0.0)
    avg_stock_qty = max(float(row.get("avg_stock_qty", 0.0) or 0.0), 0.0)
    avg_production_qty = max(float(row.get("avg_production_qty", 0.0) or 0.0), 0.0)
    configured_production_rate = max(float(row.get("production_rate_per_day", 0.0) or 0.0), 0.0)
    stockout_rate = max(float(row.get("stockout_rate", 0.0) or 0.0), 0.0)
    total_shipped_to_network_qty = max(float(row.get("total_shipped_to_network_qty", 0.0) or 0.0), 0.0)
    total_production_qty = max(float(row.get("total_production_qty", 0.0) or 0.0), 0.0)
    active_days = max(float(row.get("active_days", 1.0) or 1.0), 1.0)

    # Hard constraint: no effective local production capability/activity means
    # import-only recommendation (avoid misleading "pause" posture labels).
    no_effective_local_production = (
        configured_production_rate <= 0
        and avg_production_qty <= 0
        and total_production_qty <= 0
    )
    if no_effective_local_production:
        return {
            "production_posture": "no_local_production",
            "recommended_production_rate_per_day": 0.0,
            "production_posture_reason": "No effective local production is available for this pair, so it is forced to import-only.",
        }

    effective_production_rate = min(
        configured_production_rate,
        avg_production_qty if avg_production_qty > 0 else configured_production_rate,
    )
    network_absorption_share = (
        total_shipped_to_network_qty / total_production_qty if total_production_qty > 0 else 0.0
    )
    target_stock = max(float(recommended_safety_stock_units), 1.0)
    overstock_ratio = avg_stock_qty / target_stock
    production_coverage = (
        effective_production_rate / avg_demand_qty if avg_demand_qty > 0 else (1.0 if effective_production_rate == 0 else float("inf"))
    )

    if effective_production_rate <= 0:
        return {
            "production_posture": "no_local_production",
            "recommended_production_rate_per_day": 0.0,
            "production_posture_reason": "This pair is not produced locally, so the recommendation stays on inventory and network supply only.",
        }

    if (
        overstock_ratio >= 3.0
        and production_coverage > 1.2
        and network_absorption_share < 0.05
        and stockout_rate < 0.02
    ):
        min_active_rate = _minimum_active_production_rate(
            configured_production_rate=configured_production_rate,
            avg_production_qty=avg_production_qty,
            avg_demand_qty=avg_demand_qty,
        )
        return {
            "production_posture": "reduce_local_production",
            "recommended_production_rate_per_day": float(min_active_rate),
            "production_posture_reason": (
                "Observed stock is far above target and production materially exceeds demand; "
                "local production is reduced to a minimal non-zero floor instead of pausing."
            ),
        }

    if (
        overstock_ratio >= 1.5
        and production_coverage > 1.05
        and network_absorption_share < 0.10
        and stockout_rate < 0.05
    ):
        best_lower_rate = _best_lower_production_rate(
            avg_demand_qty=avg_demand_qty,
            avg_stock_qty=avg_stock_qty,
            recommended_safety_stock_units=float(recommended_safety_stock_units),
            total_shipped_to_network_qty=total_shipped_to_network_qty,
            active_days=active_days,
            configured_production_rate=configured_production_rate,
        )
        best_lower_rate = max(
            best_lower_rate,
            _minimum_active_production_rate(
                configured_production_rate=configured_production_rate,
                avg_production_qty=avg_production_qty,
                avg_demand_qty=avg_demand_qty,
            ),
        )
        return {
            "production_posture": "reduce_local_production",
            "recommended_production_rate_per_day": float(best_lower_rate),
            "production_posture_reason": "Inventory is above target; production is reduced to a demand-plus-network target with gradual excess-stock burn-down.",
        }

    if stockout_rate > 0.10 and production_coverage < 0.9:
        return {
            "production_posture": "increase_local_production",
            "recommended_production_rate_per_day": float(np.ceil(max(avg_demand_qty, effective_production_rate * 1.15))),
            "production_posture_reason": "Frequent stockouts suggest local production is too low relative to observed demand.",
        }

    return {
        "production_posture": "maintain_local_production",
        "recommended_production_rate_per_day": float(np.ceil(effective_production_rate)),
        "production_posture_reason": "Current production is broadly aligned with the recommended inventory posture.",
    }


def _enforce_milp_production_guardrail(
    *,
    pair_row: pd.Series | dict,
    recommended_reorder_point_units: float,
    recommended_safety_stock_units: float,
    milp_production_rate_per_day: float,
    milp_posture: str,
    milp_posture_reason: str,
) -> tuple[float, str, str]:
    """
    Apply the rule-based production posture as a post-solve guardrail for MILP output.

    The MILP can return a production plan that is mathematically feasible but
    operationally too aggressive for chronic-overstock pairs. Reuse the same
    posture heuristics used elsewhere and only override the MILP when the
    heuristic recommends a lower, safer production posture.
    """
    guarded_rate = max(float(milp_production_rate_per_day), 0.0)
    posture = str(milp_posture)
    reason = str(milp_posture_reason)

    heuristic = recommend_production_posture(
        pair_row=pair_row,
        recommended_reorder_point_units=recommended_reorder_point_units,
        recommended_safety_stock_units=recommended_safety_stock_units,
    )
    heuristic_rate = max(float(heuristic["recommended_production_rate_per_day"]), 0.0)
    heuristic_posture = str(heuristic["production_posture"])
    heuristic_reason = str(heuristic["production_posture_reason"])

    if heuristic_posture in {"reduce_local_production", "no_local_production"} and heuristic_rate < guarded_rate:
        return (
            heuristic_rate,
            heuristic_posture,
            f"{heuristic_reason} Applied MILP production guardrail to avoid an overly aggressive production plan.",
        )

    return guarded_rate, posture, reason


def recommend_policy(
    demand_features: pd.DataFrame,
    lead_times: pd.DataFrame,
    service_level: float = 0.95,
) -> pd.DataFrame:
    """Compute a simple adaptive policy based on demand and lead time."""
    z_score = service_level_to_z(service_level)

    lead_time_lookup = (
        lead_times.groupby("to_warehouse_id", dropna=False)["lead_time_days"]
        .median()
        .rename("lead_time_days")
        .reset_index()
        .rename(columns={"to_warehouse_id": "warehouse_id"})
    )

    policy = demand_features.merge(lead_time_lookup, on="warehouse_id", how="left")
    policy["lead_time_days"] = policy["lead_time_days"].fillna(1).clip(lower=1)
    policy["avg_demand_qty"] = policy["avg_demand_qty"].fillna(0)
    policy["demand_std_qty"] = policy["demand_std_qty"].fillna(0)

    policy["recommended_safety_stock_units"] = np.ceil(
        z_score * policy["demand_std_qty"] * np.sqrt(policy["lead_time_days"])
    )
    policy["recommended_reorder_point_units"] = np.ceil(
        policy["avg_demand_qty"] * policy["lead_time_days"] + policy["recommended_safety_stock_units"]
    )

    return policy[
        [
            "warehouse_id",
            "sku_id",
            "lead_time_days",
            "recommended_safety_stock_units",
            "recommended_reorder_point_units",
        ]
    ].copy()


def _build_candidate_policy(
    pair_row: pd.Series,
    service_level: float,
    extra_safety_days: float,
    restore_gap_days: float,
    search_config: PolicySearchConfig,
) -> dict[str, float]:
    avg_demand_qty = max(float(pair_row.get("avg_demand_qty", 0.0) or 0.0), 0.0)
    demand_std_qty = max(float(pair_row.get("demand_std_qty", 0.0) or 0.0), 0.0)
    lead_time_days = max(float(pair_row.get("inbound_lead_time_days_median", 1.0) or 1.0), 1.0)

    z_score = service_level_to_z(service_level)

    reorder_point_units = np.ceil(
        (avg_demand_qty * (lead_time_days + extra_safety_days)) +
        (z_score * demand_std_qty * np.sqrt(lead_time_days))
    )
    reorder_point_units = max(reorder_point_units, search_config.minimum_reorder_point_units)

    safety_stock_units = np.ceil(reorder_point_units + (avg_demand_qty * restore_gap_days))
    safety_stock_units = max(
        safety_stock_units,
        reorder_point_units,
        search_config.minimum_safety_stock_units,
    )

    return {
        "candidate_service_level": float(service_level),
        "candidate_extra_safety_days": float(extra_safety_days),
        "candidate_restore_gap_days": float(restore_gap_days),
        "recommended_reorder_point_units": float(reorder_point_units),
        "recommended_safety_stock_units": float(safety_stock_units),
    }


def _build_baseline_scaled_policy(
    pair_row: pd.Series,
    scale_factor: float,
    search_config: PolicySearchConfig,
) -> dict[str, float]:
    baseline_reorder_point = max(float(pair_row.get("reorder_point_units", 0.0) or 0.0), 0.0)
    baseline_safety_stock = max(float(pair_row.get("safety_stock_units", 0.0) or 0.0), baseline_reorder_point)
    baseline_gap = max(baseline_safety_stock - baseline_reorder_point, 0.0)

    reorder_point_units = max(
        float(np.ceil(baseline_reorder_point * scale_factor)),
        float(search_config.minimum_reorder_point_units),
    )
    scaled_gap_units = max(
        float(np.ceil(baseline_gap * scale_factor)),
        0.0,
    )
    safety_stock_units = max(
        reorder_point_units + scaled_gap_units,
        reorder_point_units,
        float(search_config.minimum_safety_stock_units),
    )

    return {
        "candidate_service_level": np.nan,
        "candidate_extra_safety_days": np.nan,
        "candidate_restore_gap_days": np.nan,
        "candidate_baseline_scale_factor": float(scale_factor),
        "recommended_reorder_point_units": float(reorder_point_units),
        "recommended_safety_stock_units": float(safety_stock_units),
    }


def _allocate_network_redistribution(
    recommendations_df: pd.DataFrame,
    pair_level_panel: pd.DataFrame,
    warehouse_distances: pd.DataFrame | None,
) -> pd.DataFrame:
    try:
        from ortools.linear_solver import pywraplp
    except ImportError:
        raise RuntimeError(
            "OR-Tools is required for network redistribution allocation (heuristic path removed)."
        )

    return _allocate_network_redistribution_ortools(
        recommendations_df=recommendations_df,
        pair_level_panel=pair_level_panel,
        warehouse_distances=warehouse_distances,
        pywraplp=pywraplp,
    )


def _allocate_network_redistribution_ortools(
    recommendations_df: pd.DataFrame,
    pair_level_panel: pd.DataFrame,
    warehouse_distances: pd.DataFrame | None,
    pywraplp,
) -> pd.DataFrame:
    """
    Allocate SKU deficits to surplus warehouses with OR-Tools.

    For each SKU, solve a continuous linear program:
    - decision variable x[i,j] = quantity/day moved from source i to destination j
    - slack variable u[j] = uncovered deficit for destination j
    - objective = minimize sum((distance + lead_time) * x[i,j]) + big_penalty * sum(u[j])
    - constraints:
      * outbound from a source <= surplus at that source
      * inbound to a destination + slack == deficit at that destination
    """
    result = recommendations_df.copy()

    result["recommended_import_source_warehouse"] = pd.NA
    result["recommended_import_qty_per_day"] = 0.0
    result["recommended_export_qty_per_day"] = 0.0
    result["source_lead_time_days"] = np.nan
    result["source_distance_km"] = np.nan
    result["source_surplus_after_allocation"] = 0.0
    result["uncovered_import_need_qty_per_day"] = 0.0
    result["production_reduction_recommendation_qty_per_day"] = 0.0

    if warehouse_distances is None or warehouse_distances.empty:
        return result

    route_cols = [
        "from_warehouse_id",
        "to_warehouse_id",
        "lead_time_days",
        "distance_km",
    ]
    if not all(col in warehouse_distances.columns for col in route_cols):
        return result

    route_df = warehouse_distances[route_cols].dropna(subset=["from_warehouse_id", "to_warehouse_id"]).copy()
    route_df = route_df.loc[route_df["from_warehouse_id"] != route_df["to_warehouse_id"]]
    route_df["lead_time_days"] = pd.to_numeric(route_df["lead_time_days"], errors="coerce")
    route_df["distance_km"] = pd.to_numeric(route_df["distance_km"], errors="coerce")
    route_df = route_df.dropna(subset=["lead_time_days", "distance_km"])
    if route_df.empty:
        return result
    route_df["route_cost"] = route_df["distance_km"] + route_df["lead_time_days"]

    enriched = result.merge(
        pair_level_panel[
            ["warehouse_id", "sku_id", "avg_demand_qty", "production_rate_per_day", "avg_production_qty"]
        ],
        on=["warehouse_id", "sku_id"],
        how="left",
    )
    enriched["avg_demand_qty"] = pd.to_numeric(enriched["avg_demand_qty"], errors="coerce").fillna(0.0)
    enriched["production_rate_per_day"] = pd.to_numeric(
        enriched["production_rate_per_day"], errors="coerce"
    ).fillna(0.0)
    enriched["avg_production_qty"] = pd.to_numeric(
        enriched["avg_production_qty"], errors="coerce"
    ).fillna(0.0)
    enriched["recommended_production_rate_per_day"] = pd.to_numeric(
        enriched["recommended_production_rate_per_day"], errors="coerce"
    ).fillna(0.0)
    enriched["effective_production_capacity"] = enriched["production_rate_per_day"].where(
        enriched["production_rate_per_day"] > 0.0,
        enriched["avg_production_qty"],
    )

    zero_capacity_mask = enriched["effective_production_capacity"] <= 0
    enriched.loc[zero_capacity_mask, "production_posture"] = "no_local_production"
    enriched.loc[zero_capacity_mask, "recommended_production_rate_per_day"] = 0.0
    enriched.loc[
        zero_capacity_mask,
        "production_posture_reason",
    ] = "Configured local production capacity is zero, so this pair is forced to import-only."

    for sku_id, sku_rows in enriched.groupby("sku_id", dropna=False):
        wh_ids = sku_rows["warehouse_id"].tolist()
        demand_map = {
            row["warehouse_id"]: max(float(row["avg_demand_qty"]), 0.0)
            for _, row in sku_rows.iterrows()
        }
        capacity_map = {
            row["warehouse_id"]: max(float(row.get("effective_production_capacity", 0.0)), 0.0)
            for _, row in sku_rows.iterrows()
        }
        production_map = {
            row["warehouse_id"]: min(
                max(float(row["recommended_production_rate_per_day"]), 0.0),
                capacity_map[row["warehouse_id"]],
            )
            for _, row in sku_rows.iterrows()
        }

        surplus_map = {
            wh_id: max(production_map[wh_id] - demand_map[wh_id], 0.0)
            for wh_id in wh_ids
        }
        deficit_map = {
            wh_id: max(demand_map[wh_id] - production_map[wh_id], 0.0)
            for wh_id in wh_ids
        }

        source_ids = [wh_id for wh_id in wh_ids if surplus_map[wh_id] > 0]
        dest_ids = [wh_id for wh_id in wh_ids if deficit_map[wh_id] > 0]
        if not source_ids and not dest_ids:
            continue

        sku_routes = route_df.loc[
            route_df["from_warehouse_id"].isin(source_ids)
            & route_df["to_warehouse_id"].isin(dest_ids)
        ].copy()

        allocations: list[dict[str, float | str]] = []
        surplus_remaining = {wh_id: float(surplus_map[wh_id]) for wh_id in wh_ids}
        deficit_remaining = {wh_id: float(deficit_map[wh_id]) for wh_id in wh_ids}

        if source_ids and dest_ids:
            solver = pywraplp.Solver.CreateSolver("GLOP")
            if solver is None:
                raise RuntimeError("OR-Tools GLOP solver is unavailable for redistribution allocation.")

            flow_vars: dict[tuple[str, str], object] = {}
            route_lookup: dict[tuple[str, str], dict[str, float | str]] = {}
            for _, route in sku_routes.iterrows():
                source_id = route["from_warehouse_id"]
                dest_id = route["to_warehouse_id"]
                var_key = (source_id, dest_id)
                flow_vars[var_key] = solver.NumVar(0.0, solver.infinity(), f"x_{sku_id}_{source_id}_{dest_id}")
                route_lookup[var_key] = {
                    "lead_time_days": float(route["lead_time_days"]),
                    "distance_km": float(route["distance_km"]),
                    "route_cost": float(route["route_cost"]),
                }

            slack_vars = {
                dest_id: solver.NumVar(0.0, solver.infinity(), f"u_{sku_id}_{dest_id}")
                for dest_id in dest_ids
            }

            for source_id in source_ids:
                solver.Add(
                    sum(
                        flow_vars[(source_id, dest_id)]
                        for dest_id in dest_ids
                        if (source_id, dest_id) in flow_vars
                    ) <= surplus_map[source_id]
                )

            for dest_id in dest_ids:
                solver.Add(
                    sum(
                        flow_vars[(source_id, dest_id)]
                        for source_id in source_ids
                        if (source_id, dest_id) in flow_vars
                    ) + slack_vars[dest_id] == deficit_map[dest_id]
                )

            max_route_cost = float(sku_routes["route_cost"].max()) if not sku_routes.empty else 1.0
            slack_penalty = max(max_route_cost * 10.0 + 1.0, 1.0)

            objective = solver.Objective()
            for var_key, var in flow_vars.items():
                objective.SetCoefficient(var, route_lookup[var_key]["route_cost"])
            for slack_var in slack_vars.values():
                objective.SetCoefficient(slack_var, slack_penalty)
            objective.SetMinimization()

            status = solver.Solve()
            optimal_statuses = {
                pywraplp.Solver.OPTIMAL,
                pywraplp.Solver.FEASIBLE,
            }
            if status not in optimal_statuses:
                raise RuntimeError(f"OR-Tools redistribution LP failed for SKU '{sku_id}' with status={status}.")

            for (source_id, dest_id), var in flow_vars.items():
                allocated_qty = float(var.solution_value())
                if allocated_qty <= 1e-9:
                    continue
                allocations.append(
                    {
                        "sku_id": sku_id,
                        "from_warehouse_id": source_id,
                        "to_warehouse_id": dest_id,
                        "allocated_qty": allocated_qty,
                        "lead_time_days": float(route_lookup[(source_id, dest_id)]["lead_time_days"]),
                        "distance_km": float(route_lookup[(source_id, dest_id)]["distance_km"]),
                        "route_cost": float(route_lookup[(source_id, dest_id)]["route_cost"]),
                    }
                )

            for source_id in wh_ids:
                total_outbound = sum(
                    float(flow_vars[(source_id, dest_id)].solution_value())
                    for dest_id in dest_ids
                    if (source_id, dest_id) in flow_vars
                )
                surplus_remaining[source_id] = max(float(surplus_map[source_id]) - total_outbound, 0.0)

            for dest_id in wh_ids:
                if dest_id in slack_vars:
                    deficit_remaining[dest_id] = max(float(slack_vars[dest_id].solution_value()), 0.0)

        alloc_df = pd.DataFrame(allocations)

        for wh_id in wh_ids:
            row_selector = (enriched["sku_id"] == sku_id) & (enriched["warehouse_id"] == wh_id)

            if not alloc_df.empty:
                inbound_alloc = alloc_df.loc[alloc_df["to_warehouse_id"] == wh_id].copy()
                outbound_alloc = alloc_df.loc[alloc_df["from_warehouse_id"] == wh_id].copy()
            else:
                inbound_alloc = pd.DataFrame()
                outbound_alloc = pd.DataFrame()

            total_inbound = float(inbound_alloc["allocated_qty"].sum()) if not inbound_alloc.empty else 0.0
            total_outbound = float(outbound_alloc["allocated_qty"].sum()) if not outbound_alloc.empty else 0.0

            enriched.loc[row_selector, "recommended_import_qty_per_day"] = total_inbound
            enriched.loc[row_selector, "recommended_export_qty_per_day"] = total_outbound
            enriched.loc[row_selector, "uncovered_import_need_qty_per_day"] = float(deficit_remaining[wh_id])
            enriched.loc[row_selector, "source_surplus_after_allocation"] = float(surplus_remaining[wh_id])

            if not inbound_alloc.empty:
                primary_inbound = inbound_alloc.sort_values(
                    ["allocated_qty", "route_cost", "lead_time_days", "distance_km"],
                    ascending=[False, True, True, True],
                    na_position="last",
                ).iloc[0]
                enriched.loc[row_selector, "recommended_import_source_warehouse"] = primary_inbound["from_warehouse_id"]
                enriched.loc[row_selector, "source_lead_time_days"] = primary_inbound["lead_time_days"]
                enriched.loc[row_selector, "source_distance_km"] = primary_inbound["distance_km"]

            reduction_qty = max(float(surplus_remaining[wh_id]), 0.0)
            enriched.loc[row_selector, "production_reduction_recommendation_qty_per_day"] = reduction_qty

            if reduction_qty > 0:
                new_rate = max(production_map[wh_id] - reduction_qty, 0.0)
                enriched.loc[row_selector, "recommended_production_rate_per_day"] = float(np.ceil(new_rate))
                posture = str(enriched.loc[row_selector, "production_posture"].iloc[0])
                if posture in {"maintain_local_production", "increase_local_production"}:
                    enriched.loc[row_selector, "production_posture"] = "reduce_local_production"
                    enriched.loc[
                        row_selector,
                        "production_posture_reason",
                    ] = (
                        "This warehouse has persistent net surplus after OR-Tools redistribution; "
                        "reducing local production is recommended."
                    )

    return enriched[result.columns.tolist()]


def _ensure_posture_consistency(recommendations_df: pd.DataFrame) -> pd.DataFrame:
    """
    Final safeguard: ensure production posture is consistent with recommended production rate.
    Preserve the difference between:
    - no local production capability/activity
    - local production kept active at a reduced non-zero floor
    """
    result = recommendations_df.copy()

    # Single consolidated policy floor: avoid degenerate all-zero inventory
    # controls on active-demand pairs while keeping floors tied to baseline.
    if {"recommended_reorder_point_units", "recommended_safety_stock_units"}.issubset(result.columns):
        avg_demand = (
            pd.to_numeric(result["avg_demand_qty"], errors="coerce").fillna(0.0)
            if "avg_demand_qty" in result.columns
            else pd.Series(0.0, index=result.index)
        )
        baseline_reorder = (
            pd.to_numeric(result["baseline_reorder_point_units"], errors="coerce").fillna(0.0)
            if "baseline_reorder_point_units" in result.columns
            else (
                pd.to_numeric(result["reorder_point_units"], errors="coerce").fillna(0.0)
                if "reorder_point_units" in result.columns
                else pd.Series(0.0, index=result.index)
            )
        )
        baseline_safety = (
            pd.to_numeric(result["baseline_safety_stock_units"], errors="coerce").fillna(0.0)
            if "baseline_safety_stock_units" in result.columns
            else (
                pd.to_numeric(result["safety_stock_units"], errors="coerce").fillna(0.0)
                if "safety_stock_units" in result.columns
                else pd.Series(0.0, index=result.index)
            )
        )

        rec_reorder = pd.to_numeric(result["recommended_reorder_point_units"], errors="coerce").fillna(0.0)
        rec_safety = pd.to_numeric(result["recommended_safety_stock_units"], errors="coerce").fillna(0.0)
        zero_inventory_policy_mask = (avg_demand > 0.1) & (rec_reorder <= 0.01) & (rec_safety <= 0.01)
        if zero_inventory_policy_mask.any():
            reorder_floor = pd.Series(np.maximum(baseline_reorder, np.ceil(avg_demand)), index=result.index)
            safety_floor = pd.Series(np.maximum(baseline_safety, reorder_floor), index=result.index)
            result.loc[zero_inventory_policy_mask, "recommended_reorder_point_units"] = reorder_floor.loc[
                zero_inventory_policy_mask
            ].values
            result.loc[zero_inventory_policy_mask, "recommended_safety_stock_units"] = safety_floor.loc[
                zero_inventory_policy_mask
            ].values

        rec_reorder = pd.to_numeric(result["recommended_reorder_point_units"], errors="coerce").fillna(0.0)
        rec_safety = pd.to_numeric(result["recommended_safety_stock_units"], errors="coerce").fillna(0.0)
        result["recommended_safety_stock_units"] = np.maximum(rec_safety, rec_reorder)

    zero_prod_mask = result["recommended_production_rate_per_day"] <= 0.01
    configured_capacity = (
        pd.to_numeric(result["production_rate_per_day"], errors="coerce").fillna(0.0)
        if "production_rate_per_day" in result.columns
        else pd.Series(0.0, index=result.index)
    )
    observed_capacity = (
        pd.to_numeric(result["avg_production_qty"], errors="coerce").fillna(0.0)
        if "avg_production_qty" in result.columns
        else pd.Series(0.0, index=result.index)
    )
    effective_capacity = configured_capacity.where(configured_capacity > 0.0, observed_capacity)

    # If there is truly no configured local production capability, keep the
    # posture as import-only. Otherwise keep production active with a reduced
    # non-zero floor (pause decisions disabled for producible pairs).
    no_capacity_mask = (
        zero_prod_mask
        & (effective_capacity <= 0.0)
    )
    result.loc[no_capacity_mask, "production_posture"] = "no_local_production"
    result.loc[
        no_capacity_mask,
        "production_posture_reason",
    ] = "Configured local production capacity is zero, so this pair is import-only."

    other_zero_prod_mask = zero_prod_mask & (~no_capacity_mask)
    if other_zero_prod_mask.any():
        floor_rates = result.loc[other_zero_prod_mask].apply(
            lambda row: _minimum_active_production_rate(
                configured_production_rate=_to_nonnegative_float(row.get("production_rate_per_day", 0.0), default=0.0),
                avg_production_qty=_to_nonnegative_float(row.get("avg_production_qty", 0.0), default=0.0),
                avg_demand_qty=_to_nonnegative_float(row.get("avg_demand_qty", 0.0), default=0.0),
            ),
            axis=1,
        )
        floor_rates = pd.to_numeric(floor_rates, errors="coerce").fillna(1.0).clip(lower=1.0)
        result.loc[other_zero_prod_mask, "recommended_production_rate_per_day"] = floor_rates.values

    result.loc[other_zero_prod_mask, "production_posture"] = "reduce_local_production"
    result.loc[
        other_zero_prod_mask,
        "production_posture_reason",
    ] = "Local production is available; pause is disabled, so production is kept at a reduced non-zero floor."

    return result


def recommend_policy_by_cost_proxy(
    pair_level_panel: pd.DataFrame,
    search_config: PolicySearchConfig | None = None,
    cost_config: CostProxyConfig | None = None,
    warehouse_distances: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Search candidate trigger-to-target inventory policies and keep the one that minimizes
    the hybrid total-cost proxy.
    """
    if search_config is None:
        search_config = PolicySearchConfig()
    if cost_config is None:
        cost_config = CostProxyConfig()

    recommendations: list[dict[str, float | str]] = []
    required_service_level = (
        float(search_config.service_levels[0]) if len(search_config.service_levels) == 1 else None
    )

    for _, pair_row in pair_level_panel.iterrows():
        baseline_costs = pair_policy_cost_components(
            pair_row=pair_row,
            reorder_point_units=float(pair_row.get("reorder_point_units", 0.0) or 0.0),
            safety_stock_units=float(pair_row.get("safety_stock_units", 0.0) or 0.0),
            config=cost_config,
        )

        candidates = [
            {
                "candidate_service_level": np.nan,
                "candidate_extra_safety_days": np.nan,
                "candidate_restore_gap_days": np.nan,
                "candidate_baseline_scale_factor": 1.0,
                "recommended_reorder_point_units": float(pair_row.get("reorder_point_units", 0.0) or 0.0),
                "recommended_safety_stock_units": float(pair_row.get("safety_stock_units", 0.0) or 0.0),
            }
        ]

        for scale_factor in search_config.baseline_scale_factors:
            candidates.append(
                _build_baseline_scaled_policy(
                    pair_row=pair_row,
                    scale_factor=scale_factor,
                    search_config=search_config,
                )
            )

        for service_level in search_config.service_levels:
            for extra_safety_days in search_config.extra_safety_days:
                for restore_gap_days in search_config.restore_gap_days:
                    candidates.append(
                        _build_candidate_policy(
                            pair_row=pair_row,
                            service_level=service_level,
                            extra_safety_days=extra_safety_days,
                            restore_gap_days=restore_gap_days,
                            search_config=search_config,
                        )
                    )

        candidate_df = pd.DataFrame(candidates).drop_duplicates(
            subset=["recommended_reorder_point_units", "recommended_safety_stock_units"]
        )

        scored_candidates: list[dict[str, float | str]] = []
        for candidate in candidate_df.to_dict("records"):
            achieved_service_level = implied_cycle_service_level(
                avg_demand_qty=float(pair_row.get("avg_demand_qty", 0.0) or 0.0),
                demand_std_qty=float(pair_row.get("demand_std_qty", 0.0) or 0.0),
                lead_time_days=float(pair_row.get("inbound_lead_time_days_median", 1.0) or 1.0),
                reorder_point_units=float(candidate["recommended_reorder_point_units"]),
            )
            cost_breakdown = pair_policy_cost_components(
                pair_row=pair_row,
                reorder_point_units=float(candidate["recommended_reorder_point_units"]),
                safety_stock_units=float(candidate["recommended_safety_stock_units"]),
                config=cost_config,
            )
            meets_required_service_level = (
                True
                if required_service_level is None
                else achieved_service_level >= required_service_level
            )
            scored_candidates.append(
                {
                    **candidate,
                    **cost_breakdown,
                    "achieved_cycle_service_level": float(achieved_service_level),
                    "meets_required_service_level": bool(meets_required_service_level),
                }
            )

        feasible_candidates = [item for item in scored_candidates if item["meets_required_service_level"]]
        candidate_pool = feasible_candidates if feasible_candidates else scored_candidates
        best_candidate = min(candidate_pool, key=lambda item: item["total_cost_proxy"])

        recommendations.append(
            {
                "warehouse_id": pair_row["warehouse_id"],
                "sku_id": pair_row["sku_id"],
                "baseline_reorder_point_units": float(pair_row.get("reorder_point_units", 0.0) or 0.0),
                "baseline_safety_stock_units": float(pair_row.get("safety_stock_units", 0.0) or 0.0),
                "recommended_reorder_point_units": float(best_candidate["recommended_reorder_point_units"]),
                "recommended_safety_stock_units": float(best_candidate["recommended_safety_stock_units"]),
                "selected_service_level": best_candidate["candidate_service_level"],
                "selected_extra_safety_days": best_candidate.get("candidate_extra_safety_days", np.nan),
                "selected_restore_gap_days": best_candidate["candidate_restore_gap_days"],
                "selected_baseline_scale_factor": best_candidate.get("candidate_baseline_scale_factor", np.nan),
                "required_service_level": required_service_level if required_service_level is not None else np.nan,
                "baseline_implied_service_level": implied_cycle_service_level(
                    avg_demand_qty=float(pair_row.get("avg_demand_qty", 0.0) or 0.0),
                    demand_std_qty=float(pair_row.get("demand_std_qty", 0.0) or 0.0),
                    lead_time_days=float(pair_row.get("inbound_lead_time_days_median", 1.0) or 1.0),
                    reorder_point_units=float(pair_row.get("reorder_point_units", 0.0) or 0.0),
                ),
                "recommended_implied_service_level": float(best_candidate["achieved_cycle_service_level"]),
                "meets_required_service_level": bool(best_candidate["meets_required_service_level"]),
                "baseline_service_cost": float(baseline_costs["service_cost"]),
                "baseline_holding_cost": float(baseline_costs["holding_cost"]),
                "baseline_redistribution_cost": float(baseline_costs["redistribution_cost"]),
                "baseline_warehouse_isolation_factor": float(baseline_costs["warehouse_isolation_factor"]),
                "baseline_total_cost_proxy": float(baseline_costs["total_cost_proxy"]),
                "recommended_total_cost_proxy": float(best_candidate["total_cost_proxy"]),
                "expected_total_cost_proxy_improvement": float(
                    baseline_costs["total_cost_proxy"] - best_candidate["total_cost_proxy"]
                ),
                "recommended_service_cost": float(best_candidate["service_cost"]),
                "recommended_holding_cost": float(best_candidate["holding_cost"]),
                "recommended_redistribution_cost": float(best_candidate["redistribution_cost"]),
                "recommended_warehouse_isolation_factor": float(best_candidate["warehouse_isolation_factor"]),
                **recommend_production_posture(
                    pair_row=pair_row,
                    recommended_reorder_point_units=float(best_candidate["recommended_reorder_point_units"]),
                    recommended_safety_stock_units=float(best_candidate["recommended_safety_stock_units"]),
                ),
            }
        )

    recommendations_df = pd.DataFrame(recommendations)
    allocated_recommendations = _allocate_network_redistribution(
        recommendations_df=recommendations_df,
        pair_level_panel=pair_level_panel,
        warehouse_distances=warehouse_distances,
    )
    return _ensure_posture_consistency(allocated_recommendations)


def _create_mip_solver(pywraplp, config: IntegratedMILPConfig):
    for solver_name in config.solver_names:
        solver = pywraplp.Solver.CreateSolver(solver_name)
        if solver is None:
            continue
        if config.time_limit_seconds > 0:
            solver.SetTimeLimit(int(config.time_limit_seconds * 1000))
        return solver
    return None


def _resolve_milp_n_jobs(n_jobs: int | None) -> int:
    """Normalize requested process count for per-SKU MILP solves."""
    try:
        parsed = int(n_jobs) if n_jobs is not None else 1
    except (TypeError, ValueError):
        parsed = 1
    if parsed <= 1:
        return 1
    cpu_count = os.cpu_count() or 1
    return max(1, min(parsed, cpu_count))


def _solver_status_name(pywraplp, status: int) -> str:
    status_mapping = {
        pywraplp.Solver.OPTIMAL: "OPTIMAL",
        pywraplp.Solver.FEASIBLE: "FEASIBLE",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
        pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
        pywraplp.Solver.ABNORMAL: "ABNORMAL",
        pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
    }
    model_invalid = getattr(pywraplp.Solver, "MODEL_INVALID", None)
    if model_invalid is not None:
        status_mapping[model_invalid] = "MODEL_INVALID"
    return status_mapping.get(int(status), f"UNKNOWN_STATUS_{int(status)}")


def _integrated_milp_rows_for_sku(
    sku_panel: pd.DataFrame,
    sku_demand: pd.DataFrame,
    route_df: pd.DataFrame,
    cost_config: CostProxyConfig,
    milp_config: IntegratedMILPConfig,
    target_service_level: float | None,
    pywraplp,
) -> tuple[list[dict[str, object]], str, int | None]:
    warehouse_key_to_raw: dict[str, object] = {}
    for _, row in sku_panel.dropna(subset=["warehouse_id"]).drop_duplicates(subset=["warehouse_id"]).iterrows():
        raw_warehouse_id = row["warehouse_id"]
        warehouse_key_to_raw[str(raw_warehouse_id)] = raw_warehouse_id
    warehouses = list(warehouse_key_to_raw.keys())
    if not warehouses:
        return []

    day_values = sorted(pd.to_numeric(sku_demand["day_index"], errors="coerce").dropna().astype(int).unique().tolist())
    if not day_values:
        day_values = list(range(1, max(int(milp_config.horizon_days), 1) + 1))
    day_to_pos = {day: idx for idx, day in enumerate(day_values)}
    horizon_len = len(day_values)

    demand_by_key = (
        sku_demand.groupby(["warehouse_id", "day_index"], dropna=False)["demand_qty"]
        .sum()
        .reset_index()
    )
    demand_map: dict[tuple[str, int], float] = {}
    for _, row in demand_by_key.iterrows():
        day_idx = int(pd.to_numeric(row["day_index"], errors="coerce"))
        if day_idx not in day_to_pos:
            continue
        demand_map[(str(row["warehouse_id"]), day_to_pos[day_idx])] = _to_nonnegative_float(row["demand_qty"], default=0.0)

    pair_rows = {
        str(row["warehouse_id"]): row
        for _, row in sku_panel.drop_duplicates(subset=["warehouse_id"]).iterrows()
    }
    sku_id_raw = sku_panel["sku_id"].iloc[0]
    sku_id_value = str(sku_id_raw)

    initial_stock = {
        wh: _to_nonnegative_float(pair_rows[wh].get("initial_stock_units", 0.0), default=0.0)
        for wh in warehouses
    }
    production_cap: dict[str, float] = {}
    for wh in warehouses:
        configured_cap = _to_nonnegative_float(pair_rows[wh].get("production_rate_per_day", 0.0), default=0.0)
        observed_cap = _to_nonnegative_float(pair_rows[wh].get("avg_production_qty", 0.0), default=0.0)
        production_cap[wh] = configured_cap if configured_cap > 0.0 else observed_cap
    unit_cost = {
        wh: _to_nonnegative_float(pair_rows[wh].get("unit_cost_eur", 0.0), default=0.0)
        for wh in warehouses
    }
    isolation_factor = {
        wh: _isolation_factor_for_pair(pair_rows[wh], cost_config)
        for wh in warehouses
    }
    holding_cost_coeff = {
        wh: float(cost_config.holding_rate_per_day) * unit_cost[wh]
        for wh in warehouses
    }
    service_penalty_coeff = {
        wh: float(cost_config.stockout_penalty_multiplier) * unit_cost[wh] * isolation_factor[wh]
        for wh in warehouses
    }

    unit_weight_kg = _to_nonnegative_float(
        sku_panel["unit_weight_kg"].dropna().median() if "unit_weight_kg" in sku_panel.columns else 0.0,
        default=0.0,
    )
    unit_weight_tons = unit_weight_kg / 1000.0

    routes_for_sku = route_df.loc[
        route_df["from_warehouse_id"].astype(str).isin(warehouses)
        & route_df["to_warehouse_id"].astype(str).isin(warehouses)
        & (route_df["from_warehouse_id"].astype(str) != route_df["to_warehouse_id"].astype(str))
    ].copy()

    routes: list[tuple[str, str, int, float, float]] = []
    route_lookup: dict[tuple[str, str], tuple[int, float, float]] = {}
    for _, route in routes_for_sku.iterrows():
        source_id = str(route["from_warehouse_id"])
        dest_id = str(route["to_warehouse_id"])
        lead_time_days = int(max(round(_to_nonnegative_float(route["lead_time_days"], default=1.0)), 1))
        distance_km = _to_nonnegative_float(route["distance_km"], default=0.0)
        variable_cost = float(cost_config.variable_cost_per_ton_km) * distance_km * unit_weight_tons
        routes.append((source_id, dest_id, lead_time_days, distance_km, variable_cost))
        route_lookup[(source_id, dest_id)] = (lead_time_days, distance_km, variable_cost)

    total_demand = sum(demand_map.get((wh, t), 0.0) for wh in warehouses for t in range(horizon_len))
    total_initial = sum(initial_stock.values())
    total_capacity = sum(production_cap.values()) * horizon_len
    max_bound = max(total_demand + total_initial + total_capacity + 1.0, 1.0)
    policy_upper_bound = int(max(np.ceil(max_bound), 1))
    inventory_upper_bound = float(max_bound)
    flow_upper_bound = float(max_bound)
    supplier_lead_time = {
        wh: int(
            max(
                round(
                    _to_nonnegative_float(
                        pair_rows[wh].get("inbound_lead_time_days_median", 1.0),
                        default=1.0,
                    )
                ),
                1,
            )
        )
        for wh in warehouses
    }
    supplier_distance = {
        wh: _to_nonnegative_float(
            pair_rows[wh].get("inbound_distance_km_median", 0.0),
            default=0.0,
        )
        for wh in warehouses
    }
    supplier_variable_cost = {
        wh: float(cost_config.variable_cost_per_ton_km) * supplier_distance[wh] * unit_weight_tons
        for wh in warehouses
    }

    solver = _create_mip_solver(pywraplp, milp_config)
    if solver is None:
        raise RuntimeError("No MIP solver backend available in OR-Tools for integrated MILP.")

    reorder_point_var = {
        wh: solver.IntVar(0.0, policy_upper_bound, f"rop_{sku_id_value}_{wh}")
        for wh in warehouses
    }
    safety_stock_var = {
        wh: solver.IntVar(0.0, policy_upper_bound, f"ss_{sku_id_value}_{wh}")
        for wh in warehouses
    }
    inventory_var: dict[tuple[str, int], object] = {}
    production_var: dict[tuple[str, int], object] = {}
    served_var: dict[tuple[str, int], object] = {}
    unmet_var: dict[tuple[str, int], object] = {}
    arrivals_var: dict[tuple[str, int], object] = {}
    order_qty_var: dict[tuple[str, int], object] = {}
    trigger_var: dict[tuple[str, int], object] = {}
    flow_var: dict[tuple[str, str, int], object] = {}
    route_use_var: dict[tuple[str, str], object] = {}
    supplier_order_var: dict[tuple[str, int], object] = {}
    supplier_arrivals_var: dict[tuple[str, int], object] = {}
    supplier_use_var: dict[tuple[str, int], object] = {}

    for src, dst, _, _, _ in routes:
        for t in range(horizon_len):
            flow_var[(src, dst, t)] = solver.NumVar(0.0, flow_upper_bound, f"x_{sku_id_value}_{src}_{dst}_{t}")
        if milp_config.enforce_route_fixed_costs:
            route_use_var[(src, dst)] = solver.BoolVar(f"y_{sku_id_value}_{src}_{dst}")
            solver.Add(
                sum(flow_var[(src, dst, t)] for t in range(horizon_len))
                <= flow_upper_bound * route_use_var[(src, dst)]
            )

    for wh in warehouses:
        solver.Add(safety_stock_var[wh] >= reorder_point_var[wh])
        for t in range(horizon_len):
            inventory_var[(wh, t)] = solver.NumVar(0.0, inventory_upper_bound, f"inv_{sku_id_value}_{wh}_{t}")
            production_var[(wh, t)] = solver.NumVar(0.0, production_cap[wh], f"prod_{sku_id_value}_{wh}_{t}")
            served_var[(wh, t)] = solver.NumVar(0.0, demand_map.get((wh, t), 0.0), f"served_{sku_id_value}_{wh}_{t}")
            unmet_var[(wh, t)] = solver.NumVar(0.0, demand_map.get((wh, t), 0.0), f"unmet_{sku_id_value}_{wh}_{t}")
            arrivals_var[(wh, t)] = solver.NumVar(0.0, flow_upper_bound, f"arr_{sku_id_value}_{wh}_{t}")
            order_qty_var[(wh, t)] = solver.NumVar(0.0, flow_upper_bound, f"order_{sku_id_value}_{wh}_{t}")
            trigger_var[(wh, t)] = solver.BoolVar(f"trigger_{sku_id_value}_{wh}_{t}")
            supplier_order_var[(wh, t)] = solver.NumVar(0.0, flow_upper_bound, f"supp_order_{sku_id_value}_{wh}_{t}")
            supplier_arrivals_var[(wh, t)] = solver.NumVar(0.0, flow_upper_bound, f"supp_arr_{sku_id_value}_{wh}_{t}")
            supplier_use_var[(wh, t)] = solver.BoolVar(f"supp_use_{sku_id_value}_{wh}_{t}")

            if t == 0:
                prior_inventory_expr = initial_stock[wh]
            else:
                prior_inventory_expr = inventory_var[(wh, t - 1)]

            demand_value = demand_map.get((wh, t), 0.0)
            solver.Add(served_var[(wh, t)] + unmet_var[(wh, t)] == demand_value)

            inbound_dispatch_terms = [
                flow_var[(src, dst, t)]
                for src, dst, _, _, _ in routes
                if dst == wh and (src, dst, t) in flow_var
            ]
            outbound_dispatch_terms = [
                flow_var[(src, dst, t)]
                for src, dst, _, _, _ in routes
                if src == wh and (src, dst, t) in flow_var
            ]

            incoming_arrival_terms = []
            for src, dst, lead_days, _, _ in routes:
                if dst != wh:
                    continue
                dispatch_t = t - lead_days
                if dispatch_t < 0:
                    continue
                incoming_arrival_terms.append(flow_var[(src, dst, dispatch_t)])

            solver.Add(arrivals_var[(wh, t)] == sum(incoming_arrival_terms))
            supplier_dispatch_t = t - supplier_lead_time[wh]
            if supplier_dispatch_t < 0:
                solver.Add(supplier_arrivals_var[(wh, t)] == 0.0)
            else:
                solver.Add(
                    supplier_arrivals_var[(wh, t)] == supplier_order_var[(wh, supplier_dispatch_t)]
                )
            solver.Add(supplier_order_var[(wh, t)] <= flow_upper_bound * supplier_use_var[(wh, t)])
            solver.Add(
                order_qty_var[(wh, t)] ==
                sum(inbound_dispatch_terms) + supplier_order_var[(wh, t)]
            )
            solver.Add(
                inventory_var[(wh, t)] ==
                prior_inventory_expr
                + production_var[(wh, t)]
                + arrivals_var[(wh, t)]
                + supplier_arrivals_var[(wh, t)]
                - sum(outbound_dispatch_terms)
                - served_var[(wh, t)]
            )

            solver.Add(prior_inventory_expr - reorder_point_var[wh] <= inventory_upper_bound * (1 - trigger_var[(wh, t)]))
            solver.Add(prior_inventory_expr - reorder_point_var[wh] >= -inventory_upper_bound * trigger_var[(wh, t)])
            solver.Add(order_qty_var[(wh, t)] <= flow_upper_bound * trigger_var[(wh, t)])
            solver.Add(
                order_qty_var[(wh, t)] >=
                safety_stock_var[wh] - prior_inventory_expr - flow_upper_bound * (1 - trigger_var[(wh, t)])
            )
            solver.Add(
                order_qty_var[(wh, t)] <=
                safety_stock_var[wh] - prior_inventory_expr + flow_upper_bound * (1 - trigger_var[(wh, t)])
            )

    if target_service_level is not None and total_demand > 0:
        solver.Add(
            sum(unmet_var[(wh, t)] for wh in warehouses for t in range(horizon_len))
            <= float(max(1.0 - target_service_level, 0.0)) * total_demand
        )

    objective = solver.Objective()
    for wh in warehouses:
        for t in range(horizon_len):
            objective.SetCoefficient(inventory_var[(wh, t)], holding_cost_coeff[wh])
            objective.SetCoefficient(unmet_var[(wh, t)], service_penalty_coeff[wh])
            objective.SetCoefficient(supplier_order_var[(wh, t)], supplier_variable_cost[wh])
            objective.SetCoefficient(supplier_use_var[(wh, t)], float(cost_config.fixed_transfer_cost))

    for src, dst, _, _, variable_cost in routes:
        for t in range(horizon_len):
            objective.SetCoefficient(flow_var[(src, dst, t)], variable_cost)
        if milp_config.enforce_route_fixed_costs:
            objective.SetCoefficient(route_use_var[(src, dst)], float(cost_config.fixed_transfer_cost))
    objective.SetMinimization()

    status = solver.Solve()
    status_name = _solver_status_name(pywraplp, status)
    wall_time_ms = int(solver.WallTime()) if hasattr(solver, "WallTime") else None
    if status not in {pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE}:
        raise IntegratedMILPSolveError(
            sku_id=sku_id_value,
            status_name=status_name,
            status_code=int(status),
            wall_time_ms=wall_time_ms,
        )

    flow_totals: dict[tuple[str, str], float] = {(src, dst): 0.0 for src, dst, _, _, _ in routes}
    for src, dst, _, _, _ in routes:
        for t in range(horizon_len):
            flow_totals[(src, dst)] += float(flow_var[(src, dst, t)].solution_value())
    route_use_totals: dict[tuple[str, str], float] = {(src, dst): 0.0 for src, dst, _, _, _ in routes}
    if milp_config.enforce_route_fixed_costs:
        for src, dst, _, _, _ in routes:
            route_use_totals[(src, dst)] = float(route_use_var[(src, dst)].solution_value())
    supplier_totals: dict[str, float] = {wh: 0.0 for wh in warehouses}
    supplier_use_totals: dict[str, float] = {wh: 0.0 for wh in warehouses}
    for wh in warehouses:
        for t in range(horizon_len):
            supplier_totals[wh] += float(supplier_order_var[(wh, t)].solution_value())
            supplier_use_totals[wh] += float(supplier_use_var[(wh, t)].solution_value())

    recommendations: list[dict[str, float | str | bool]] = []
    for wh in warehouses:
        pair_row = pair_rows[wh]
        baseline_reorder = _to_nonnegative_float(pair_row.get("reorder_point_units", 0.0), default=0.0)
        baseline_safety = _to_nonnegative_float(pair_row.get("safety_stock_units", 0.0), default=baseline_reorder)
        baseline_safety = max(baseline_safety, baseline_reorder)

        rec_reorder = float(round(reorder_point_var[wh].solution_value()))
        rec_safety = float(round(safety_stock_var[wh].solution_value()))
        rec_safety = max(rec_safety, rec_reorder)

        holding_cost = sum(
            holding_cost_coeff[wh] * float(inventory_var[(wh, t)].solution_value())
            for t in range(horizon_len)
        )
        service_cost = sum(
            service_penalty_coeff[wh] * float(unmet_var[(wh, t)].solution_value())
            for t in range(horizon_len)
        )
        redistribution_cost = 0.0
        supplier_cost = (
            supplier_totals[wh] * supplier_variable_cost[wh]
            + supplier_use_totals[wh] * float(cost_config.fixed_transfer_cost)
        )
        outbound_total = 0.0
        inbound_total = 0.0
        for src, dst, _, _, variable_cost in routes:
            route_flow = flow_totals[(src, dst)]
            if src == wh:
                outbound_total += route_flow
                redistribution_cost += route_flow * variable_cost
                if milp_config.enforce_route_fixed_costs:
                    redistribution_cost += route_use_totals[(src, dst)] * float(cost_config.fixed_transfer_cost)
            if dst == wh:
                inbound_total += route_flow
        redistribution_cost += supplier_cost

        avg_production_rate = (
            sum(float(production_var[(wh, t)].solution_value()) for t in range(horizon_len))
            / max(float(horizon_len), 1.0)
        )
        total_unmet = sum(float(unmet_var[(wh, t)].solution_value()) for t in range(horizon_len))
        avg_unmet = total_unmet / max(float(horizon_len), 1.0)

        inbound_breakdown = [
            (src, qty)
            for (src, dst), qty in flow_totals.items()
            if dst == wh and qty > 1e-9
        ]
        primary_source = pd.NA
        source_lead_time = np.nan
        source_distance = np.nan
        if inbound_breakdown:
            best_source, _ = sorted(inbound_breakdown, key=lambda item: item[1], reverse=True)[0]
            primary_source = best_source
            source_lead_time, source_distance, _ = route_lookup[(best_source, wh)]

        avg_production_history = _to_nonnegative_float(pair_row.get("avg_production_qty", 0.0), default=0.0)
        configured_capacity = _to_nonnegative_float(pair_row.get("production_rate_per_day", 0.0), default=0.0)
        if configured_capacity <= 0.0:
            configured_capacity = _to_nonnegative_float(pair_row.get("avg_production_qty", 0.0), default=0.0)
        if configured_capacity <= 0.0:
            milp_posture = "no_local_production"
            milp_posture_reason = "Configured local production capacity is zero, so this pair is import-only."
        elif avg_production_rate <= 0.01:
            milp_posture = "reduce_local_production"
            milp_posture_reason = "Integrated optimization pushes local production near zero; reduced non-zero production is enforced."
        elif avg_production_rate < max(avg_production_history - 0.25, 0.0):
            milp_posture = "reduce_local_production"
            milp_posture_reason = "Integrated optimization reduces local production to lower total cost."
        elif avg_production_rate > avg_production_history + 0.25:
            milp_posture = "increase_local_production"
            milp_posture_reason = "Integrated optimization increases local production to protect service."
        else:
            milp_posture = "maintain_local_production"
            milp_posture_reason = "Integrated optimization keeps local production close to observed levels."

        avg_production_rate, posture, posture_reason = _enforce_milp_production_guardrail(
            pair_row=pair_row,
            recommended_reorder_point_units=rec_reorder,
            recommended_safety_stock_units=rec_safety,
            milp_production_rate_per_day=avg_production_rate,
            milp_posture=milp_posture,
            milp_posture_reason=milp_posture_reason,
        )

        baseline_components = pair_policy_cost_components(
            pair_row=pair_row,
            reorder_point_units=baseline_reorder,
            safety_stock_units=baseline_safety,
            config=cost_config,
        )
        baseline_service = float(baseline_components["service_cost"])
        baseline_holding = float(baseline_components["holding_cost"])
        baseline_redistribution = float(baseline_components["redistribution_cost"])
        baseline_total = baseline_service + baseline_holding + baseline_redistribution

        avg_demand_qty = _to_nonnegative_float(pair_row.get("avg_demand_qty", 0.0), default=0.0)
        demand_std_qty = _to_nonnegative_float(pair_row.get("demand_std_qty", 0.0), default=0.0)
        lead_time_days = (
            float(source_lead_time)
            if pd.notna(source_lead_time)
            else _to_nonnegative_float(pair_row.get("inbound_lead_time_days_median", 1.0), default=1.0)
        )
        recommended_implied_service_level = implied_cycle_service_level(
            avg_demand_qty=avg_demand_qty,
            demand_std_qty=demand_std_qty,
            lead_time_days=lead_time_days,
            reorder_point_units=rec_reorder,
        )
        baseline_implied_service_level = implied_cycle_service_level(
            avg_demand_qty=avg_demand_qty,
            demand_std_qty=demand_std_qty,
            lead_time_days=_to_nonnegative_float(pair_row.get("inbound_lead_time_days_median", 1.0), default=1.0),
            reorder_point_units=baseline_reorder,
        )

        total_demand_warehouse = sum(demand_map.get((wh, t), 0.0) for t in range(horizon_len))
        realized_fill_rate = (
            1.0 - (total_unmet / total_demand_warehouse)
            if total_demand_warehouse > 0
            else 1.0
        )
        meets_required_service = (
            True if target_service_level is None else realized_fill_rate >= float(target_service_level)
        )

        recommended_total = holding_cost + service_cost + redistribution_cost
        recommendations.append(
            {
                "warehouse_id": warehouse_key_to_raw.get(wh, wh),
                "sku_id": sku_id_raw,
                "baseline_reorder_point_units": baseline_reorder,
                "baseline_safety_stock_units": baseline_safety,
                "recommended_reorder_point_units": rec_reorder,
                "recommended_safety_stock_units": rec_safety,
                "selected_service_level": np.nan,
                "selected_extra_safety_days": np.nan,
                "selected_restore_gap_days": np.nan,
                "selected_baseline_scale_factor": np.nan,
                "required_service_level": float(target_service_level) if target_service_level is not None else np.nan,
                "baseline_implied_service_level": baseline_implied_service_level,
                "recommended_implied_service_level": float(recommended_implied_service_level),
                "meets_required_service_level": bool(meets_required_service),
                "baseline_service_cost": baseline_service,
                "baseline_holding_cost": baseline_holding,
                "baseline_redistribution_cost": baseline_redistribution,
                "baseline_warehouse_isolation_factor": float(baseline_components["warehouse_isolation_factor"]),
                "baseline_total_cost_proxy": baseline_total,
                "recommended_total_cost_proxy": float(recommended_total),
                "expected_total_cost_proxy_improvement": float(baseline_total - recommended_total),
                "recommended_service_cost": float(service_cost),
                "recommended_holding_cost": float(holding_cost),
                "recommended_redistribution_cost": float(redistribution_cost),
                "recommended_warehouse_isolation_factor": isolation_factor[wh],
                "production_posture": posture,
                "recommended_production_rate_per_day": float(avg_production_rate),
                "production_posture_reason": posture_reason,
                "production_rate_per_day": float(production_cap[wh]),
                "recommended_import_source_warehouse": primary_source,
                "recommended_import_qty_per_day": float(inbound_total / max(float(horizon_len), 1.0)),
                "recommended_export_qty_per_day": float(outbound_total / max(float(horizon_len), 1.0)),
                "recommended_supplier_replenishment_qty_per_day": float(
                    supplier_totals[wh] / max(float(horizon_len), 1.0)
                ),
                "source_lead_time_days": float(source_lead_time) if pd.notna(source_lead_time) else np.nan,
                "source_distance_km": float(source_distance) if pd.notna(source_distance) else np.nan,
                "source_surplus_after_allocation": 0.0,
                "uncovered_import_need_qty_per_day": float(avg_unmet),
                "production_reduction_recommendation_qty_per_day": float(max(avg_production_history - avg_production_rate, 0.0)),
            }
        )

    return recommendations, status_name, wall_time_ms


def _solve_single_sku_integrated_policy(
    sku_panel: pd.DataFrame,
    sku_demand: pd.DataFrame,
    route_df: pd.DataFrame,
    warehouse_distances: pd.DataFrame,
    cost_config: CostProxyConfig,
    milp_config: IntegratedMILPConfig,
    target_service_level: float | None,
    pywraplp=None,
) -> pd.DataFrame:
    """Run strict/relaxed MILP for one SKU, with cost-proxy fallback on failure."""
    if pywraplp is None:
        from ortools.linear_solver import pywraplp as _pywraplp
        pywraplp = _pywraplp

    def _status_payload(error: RuntimeError) -> tuple[str, int | None, str]:
        if isinstance(error, IntegratedMILPSolveError):
            return error.status_name, error.wall_time_ms, str(error)
        return "RUNTIME_ERROR", None, str(error)

    try:
        sku_recommendations, solver_status, solver_wall_time_ms = _integrated_milp_rows_for_sku(
            sku_panel=sku_panel.copy(),
            sku_demand=sku_demand.copy(),
            route_df=route_df,
            cost_config=cost_config,
            milp_config=milp_config,
            target_service_level=target_service_level,
            pywraplp=pywraplp,
        )
        sku_df = pd.DataFrame(sku_recommendations)
        sku_df["solver_used"] = "integrated_milp"
        sku_df["solver_status"] = solver_status
        sku_df["solver_wall_time_ms"] = solver_wall_time_ms
        sku_df["strict_solver_status"] = solver_status if target_service_level is not None else pd.NA
        sku_df["strict_solver_wall_time_ms"] = solver_wall_time_ms if target_service_level is not None else pd.NA
        sku_df["relaxed_solver_status"] = pd.NA
        sku_df["relaxed_solver_wall_time_ms"] = pd.NA
        sku_df["fallback_reason"] = pd.NA
        return sku_df
    except RuntimeError as strict_error:
        relaxed_error_message: str | None = None
        strict_status_name, strict_wall_time_ms, strict_error_message = _status_payload(strict_error)
        relaxed_status_name: str | None = None
        relaxed_wall_time_ms: int | None = None
        if target_service_level is not None:
            try:
                sku_recommendations, relaxed_status_name, relaxed_wall_time_ms = _integrated_milp_rows_for_sku(
                    sku_panel=sku_panel.copy(),
                    sku_demand=sku_demand.copy(),
                    route_df=route_df,
                    cost_config=cost_config,
                    milp_config=milp_config,
                    target_service_level=None,
                    pywraplp=pywraplp,
                )
                sku_df = pd.DataFrame(sku_recommendations)
                sku_df["solver_used"] = "integrated_milp"
                sku_df["solver_status"] = relaxed_status_name
                sku_df["solver_wall_time_ms"] = relaxed_wall_time_ms
                sku_df["strict_solver_status"] = strict_status_name
                sku_df["strict_solver_wall_time_ms"] = strict_wall_time_ms
                sku_df["relaxed_solver_status"] = relaxed_status_name
                sku_df["relaxed_solver_wall_time_ms"] = relaxed_wall_time_ms
                sku_df["fallback_reason"] = (
                    f"strict_service_level_status={strict_status_name}_relaxed_to_objective_penalty_only"
                )
                return sku_df
            except RuntimeError as relaxed_error:
                relaxed_status_name, relaxed_wall_time_ms, relaxed_error_message = _status_payload(relaxed_error)

        search_config = (
            PolicySearchConfig(service_levels=(float(target_service_level),))
            if target_service_level is not None
            else PolicySearchConfig()
        )
        fallback = recommend_policy_by_cost_proxy(
            pair_level_panel=sku_panel.copy(),
            search_config=search_config,
            cost_config=cost_config,
            warehouse_distances=warehouse_distances,
        )
        if relaxed_error_message:
            reason = f"milp_failed_strict={strict_error_message};milp_failed_relaxed={relaxed_error_message}"
        else:
            reason = f"milp_failed_strict={strict_error_message}"
        fallback["solver_used"] = "cost_proxy_fallback"
        fallback["solver_status"] = "cost_proxy_fallback"
        fallback["solver_wall_time_ms"] = pd.NA
        fallback["strict_solver_status"] = strict_status_name if target_service_level is not None else pd.NA
        fallback["strict_solver_wall_time_ms"] = strict_wall_time_ms if target_service_level is not None else pd.NA
        fallback["relaxed_solver_status"] = relaxed_status_name if relaxed_status_name is not None else pd.NA
        fallback["relaxed_solver_wall_time_ms"] = relaxed_wall_time_ms if relaxed_wall_time_ms is not None else pd.NA
        fallback["fallback_reason"] = reason[:500]
        return fallback


def _solve_single_sku_integrated_policy_worker(
    sku_panel: pd.DataFrame,
    sku_demand: pd.DataFrame,
    route_df: pd.DataFrame,
    warehouse_distances: pd.DataFrame,
    cost_config: CostProxyConfig,
    milp_config: IntegratedMILPConfig,
    target_service_level: float | None,
) -> pd.DataFrame:
    """ProcessPool worker wrapper for one-SKU integrated MILP solve."""
    return _solve_single_sku_integrated_policy(
        sku_panel=sku_panel,
        sku_demand=sku_demand,
        route_df=route_df,
        warehouse_distances=warehouse_distances,
        cost_config=cost_config,
        milp_config=milp_config,
        target_service_level=target_service_level,
        pywraplp=None,
    )


def recommend_policy_by_integrated_milp(
    pair_level_panel: pd.DataFrame,
    daily_demand: pd.DataFrame,
    warehouse_distances: pd.DataFrame,
    cost_config: CostProxyConfig | None = None,
    milp_config: IntegratedMILPConfig | None = None,
    target_service_level: float | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """
    Jointly optimize reorder point, safety stock, and redistribution flows with a single-objective MILP.
    """
    if cost_config is None:
        cost_config = CostProxyConfig()
    if milp_config is None:
        milp_config = IntegratedMILPConfig()

    try:
        from ortools.linear_solver import pywraplp
    except ImportError:
        raise RuntimeError(
            "OR-Tools is required for integrated MILP policy optimization (fallback path removed)."
        )

    demand_window = _build_recent_demand_window(daily_demand=daily_demand, horizon_days=milp_config.horizon_days)
    if demand_window.empty:
        search_config = (
            PolicySearchConfig(service_levels=(float(target_service_level),))
            if target_service_level is not None
            else PolicySearchConfig()
        )
        fallback = recommend_policy_by_cost_proxy(
            pair_level_panel=pair_level_panel,
            search_config=search_config,
            cost_config=cost_config,
            warehouse_distances=warehouse_distances,
        )
        fallback["solver_used"] = "cost_proxy_fallback"
        fallback["fallback_reason"] = "empty_demand_window_for_integrated_milp"
        return fallback

    route_df = warehouse_distances.copy()
    route_df["from_warehouse_id"] = route_df["from_warehouse_id"].astype(str)
    route_df["to_warehouse_id"] = route_df["to_warehouse_id"].astype(str)
    route_df["lead_time_days"] = pd.to_numeric(route_df["lead_time_days"], errors="coerce")
    route_df["distance_km"] = pd.to_numeric(route_df["distance_km"], errors="coerce")
    route_df = route_df.dropna(subset=["from_warehouse_id", "to_warehouse_id", "lead_time_days", "distance_km"])
    route_df = route_df.loc[route_df["from_warehouse_id"] != route_df["to_warehouse_id"]].copy()

    sku_panels = [sku_panel.copy() for _, sku_panel in pair_level_panel.groupby("sku_id", dropna=False)]
    if not sku_panels:
        return pd.DataFrame()

    empty_demand = demand_window.iloc[0:0].copy()
    sku_demand_groups = {
        str(sku_id): group.copy()
        for sku_id, group in demand_window.groupby("sku_id", dropna=False)
    }
    sku_demands = [
        sku_demand_groups.get(str(sku_panel["sku_id"].iloc[0]), empty_demand.copy())
        for sku_panel in sku_panels
    ]

    resolved_n_jobs = _resolve_milp_n_jobs(n_jobs)
    all_recommendations: list[pd.DataFrame]
    if resolved_n_jobs > 1 and len(sku_panels) > 1:
        max_workers = min(resolved_n_jobs, len(sku_panels))
        chunksize = max(1, len(sku_panels) // (max_workers * 4))
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                all_recommendations = list(
                    executor.map(
                        _solve_single_sku_integrated_policy_worker,
                        sku_panels,
                        sku_demands,
                        repeat(route_df),
                        repeat(warehouse_distances),
                        repeat(cost_config),
                        repeat(milp_config),
                        repeat(target_service_level),
                        chunksize=chunksize,
                    )
                )
        except (PermissionError, OSError, RuntimeError, BrokenProcessPool):
            all_recommendations = [
                _solve_single_sku_integrated_policy(
                    sku_panel=sku_panel,
                    sku_demand=sku_demand,
                    route_df=route_df,
                    warehouse_distances=warehouse_distances,
                    cost_config=cost_config,
                    milp_config=milp_config,
                    target_service_level=target_service_level,
                    pywraplp=pywraplp,
                )
                for sku_panel, sku_demand in zip(sku_panels, sku_demands)
            ]
    else:
        all_recommendations = [
            _solve_single_sku_integrated_policy(
                sku_panel=sku_panel,
                sku_demand=sku_demand,
                route_df=route_df,
                warehouse_distances=warehouse_distances,
                cost_config=cost_config,
                milp_config=milp_config,
                target_service_level=target_service_level,
                pywraplp=pywraplp,
            )
            for sku_panel, sku_demand in zip(sku_panels, sku_demands)
        ]

    if not all_recommendations:
        return pd.DataFrame()
    recommendations = pd.concat(all_recommendations, ignore_index=True)
    return _ensure_posture_consistency(recommendations)
