from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, pi, sqrt

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostProxyConfig:
    """Weights for the hybrid total-cost proxy objective."""

    stockout_penalty_multiplier: float = 5.0
    holding_rate_per_day: float = 0.002
    fixed_transfer_cost: float = 2.0
    variable_cost_per_ton_km: float = 0.2
    minimum_transfer_qty: float = 1.0
    isolation_penalty_weight: float = 0.5
    lead_time_normalizer_days: float = 3.0
    distance_normalizer_km: float = 400.0


def stockout_rate(daily_demand: pd.DataFrame) -> float:
    return float(daily_demand["stockout_flag"].fillna(0).mean())


def total_unmet_demand(daily_demand: pd.DataFrame) -> float:
    return float(daily_demand["unmet_demand_qty"].fillna(0).sum())


def average_inventory(daily_demand: pd.DataFrame) -> float:
    return float(daily_demand["stock_qty"].fillna(0).mean())


def inventory_turnover(daily_demand: pd.DataFrame) -> float:
    avg_inventory = average_inventory(daily_demand)
    if avg_inventory == 0:
        return 0.0
    return float(daily_demand["local_client_sales_qty"].fillna(0).sum() / avg_inventory)


def transparent_cost_proxy(
    daily_demand: pd.DataFrame,
    holding_cost_per_unit_day: float = 0.01,
    stockout_penalty_per_unit: float = 1.0,
) -> float:
    holding_cost = daily_demand["stock_qty"].fillna(0).sum() * holding_cost_per_unit_day
    stockout_cost = daily_demand["unmet_demand_qty"].fillna(0).sum() * stockout_penalty_per_unit
    return float(holding_cost + stockout_cost)


def _normal_pdf(z_value: float) -> float:
    return exp(-0.5 * z_value * z_value) / sqrt(2.0 * pi)


def _normal_cdf(z_value: float) -> float:
    return 0.5 * (1.0 + erf(z_value / sqrt(2.0)))


def expected_shortage_units(
    lead_time_demand_mean: float,
    lead_time_demand_std: float,
    reorder_point_units: float,
) -> float:
    """
    Expected shortage E[(D_L - r)^+] under a Normal approximation.
    """
    if lead_time_demand_mean <= 0:
        return 0.0
    if lead_time_demand_std <= 0:
        return float(max(lead_time_demand_mean - reorder_point_units, 0.0))

    z_value = (reorder_point_units - lead_time_demand_mean) / lead_time_demand_std
    shortage = lead_time_demand_std * _normal_pdf(z_value) + (
        lead_time_demand_mean - reorder_point_units
    ) * (1.0 - _normal_cdf(z_value))
    return float(max(shortage, 0.0))


def _transfer_dependency_factor(avg_demand_qty: float, production_rate_per_day: float) -> float:
    """
    Proxy for how dependent a pair is on inbound redistribution rather than local production.
    """
    if avg_demand_qty <= 0:
        return 0.0
    uncovered_demand_qty = max(avg_demand_qty - max(production_rate_per_day, 0.0), 0.0)
    return float(uncovered_demand_qty / max(avg_demand_qty, 1e-9))


def _warehouse_isolation_factor(
    inbound_lead_time_days: float,
    inbound_distance_km: float,
    config: CostProxyConfig,
) -> float:
    """
    Scale stockout severity for warehouses that are harder to replenish.
    """
    lead_time_score = max(inbound_lead_time_days, 0.0) / max(config.lead_time_normalizer_days, 1e-9)
    distance_score = max(inbound_distance_km, 0.0) / max(config.distance_normalizer_km, 1e-9)
    isolation_score = 0.5 * lead_time_score + 0.5 * distance_score
    return float(1.0 + config.isolation_penalty_weight * isolation_score)


def pair_policy_cost_components(
    pair_row: pd.Series | dict,
    reorder_point_units: float,
    safety_stock_units: float,
    config: CostProxyConfig | None = None,
) -> dict[str, float]:
    """
    Score a single warehouse-SKU candidate policy with a transparent total-cost proxy.

    The objective combines:
    - service cost
    - holding cost
    - redistribution cost
    """
    if config is None:
        config = CostProxyConfig()

    row = pair_row if isinstance(pair_row, dict) else pair_row.to_dict()

    avg_demand_qty = max(float(row.get("avg_demand_qty", 0.0) or 0.0), 0.0)
    demand_std_qty = max(float(row.get("demand_std_qty", 0.0) or 0.0), 0.0)
    total_demand_qty = max(
        float(
            row.get(
                "total_demand_qty",
                avg_demand_qty * float(row.get("active_days", 1.0) or 1.0),
            )
            or 0.0
        ),
        0.0,
    )
    active_days = max(float(row.get("active_days", 1.0) or 1.0), 1.0)
    lead_time_days = max(float(row.get("inbound_lead_time_days_median", 1.0) or 1.0), 1.0)
    inbound_distance_km = max(float(row.get("inbound_distance_km_median", 0.0) or 0.0), 0.0)
    unit_cost_eur = max(float(row.get("unit_cost_eur", 0.0) or 0.0), 0.0)
    unit_weight_kg = max(float(row.get("unit_weight_kg", 0.0) or 0.0), 0.0)
    production_rate_per_day = max(float(row.get("production_rate_per_day", 0.0) or 0.0), 0.0)

    reorder_point_units = max(float(reorder_point_units), 0.0)
    safety_stock_units = max(float(safety_stock_units), reorder_point_units)

    lead_time_demand_mean = avg_demand_qty * lead_time_days
    lead_time_demand_std = demand_std_qty * sqrt(lead_time_days)
    isolation_factor = _warehouse_isolation_factor(
        inbound_lead_time_days=lead_time_days,
        inbound_distance_km=inbound_distance_km,
        config=config,
    )

    shortage_per_cycle_units = expected_shortage_units(
        lead_time_demand_mean=lead_time_demand_mean,
        lead_time_demand_std=lead_time_demand_std,
        reorder_point_units=reorder_point_units,
    )

    replenishment_cycle_qty = max(
        safety_stock_units - reorder_point_units,
        max(float(config.minimum_transfer_qty), 1e-9),
    )
    expected_replenishment_events = (
        total_demand_qty / replenishment_cycle_qty if total_demand_qty > 0 else 0.0
    )

    service_cost = (
        shortage_per_cycle_units
        * expected_replenishment_events
        * unit_cost_eur
        * config.stockout_penalty_multiplier
        * isolation_factor
    )

    avg_inventory_proxy_units = 0.5 * (safety_stock_units + reorder_point_units)
    holding_cost = (
        avg_inventory_proxy_units
        * unit_cost_eur
        * config.holding_rate_per_day
        * active_days
    )

    transfer_dependency = _transfer_dependency_factor(avg_demand_qty, production_rate_per_day)
    transferred_ton_km = (
        expected_replenishment_events
        * replenishment_cycle_qty
        * unit_weight_kg
        / 1000.0
        * inbound_distance_km
        * transfer_dependency
    )
    redistribution_cost = (
        expected_replenishment_events * config.fixed_transfer_cost * transfer_dependency
        + transferred_ton_km * config.variable_cost_per_ton_km
    )

    total_cost_proxy = service_cost + holding_cost + redistribution_cost

    return {
        "service_cost": float(service_cost),
        "holding_cost": float(holding_cost),
        "redistribution_cost": float(redistribution_cost),
        "total_cost_proxy": float(total_cost_proxy),
        "expected_shortage_units_per_cycle": float(shortage_per_cycle_units),
        "expected_replenishment_events": float(expected_replenishment_events),
        "avg_inventory_proxy_units": float(avg_inventory_proxy_units),
        "transfer_dependency_factor": float(transfer_dependency),
        "warehouse_isolation_factor": float(isolation_factor),
        "transferred_ton_km_proxy": float(transferred_ton_km),
    }


def calculate_service_level_gap(daily_demand: pd.DataFrame, target_service_level: float) -> float:
    """Objective: How far was the actual service from the target?"""
    if daily_demand.empty:
        return 0.0
    actual_service = 1.0 - daily_demand["stockout_flag"].mean()
    return float(actual_service - target_service_level)


def calculate_inventory_days_of_cover(avg_demand: float, safety_stock: float) -> float:
    """Objective: How many days of safety buffer are we holding?"""
    if avg_demand <= 0:
        return 0.0
    return float(safety_stock / avg_demand)


def calculate_policy_drift(baseline_value: float, recommended_value: float) -> float:
    """Measures structural drift between the static baseline and demand reality."""
    if baseline_value == 0:
        return 1.0 if recommended_value > 0 else 0.0
    return float((recommended_value - baseline_value) / baseline_value)


def get_drift_severity(drift_pct: float) -> str:
    """Categorizes the drift for the UI."""
    abs_drift = abs(drift_pct)
    if abs_drift < 0.10:
        return "Stable"
    if abs_drift < 0.25:
        return "Drifting"
    return "Structural Break"


def calculate_confidence_score(daily_demand: pd.DataFrame) -> tuple[float, str]:
    """
    Evaluates if the recommendation is based on enough data.
    Returns: (Score 0-1, Category Label)
    """
    days_of_data = len(daily_demand)

    if days_of_data < 14:
        return 0.3, "LOW (Insufficient History)"
    if days_of_data < 30:
        return 0.7, "MEDIUM (Limited History)"

    zero_rate = (daily_demand["demand_qty"] == 0).mean()
    if zero_rate > 0.8:
        return 0.6, "MEDIUM (Highly Intermittent)"
    return 1.0, "HIGH"


def _coerce_nonnegative_array(
    values: pd.Series | np.ndarray | list[float] | None,
) -> np.ndarray:
    if values is None:
        return np.array([], dtype=float)
    numeric = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if numeric.empty:
        return np.array([], dtype=float)
    return numeric.clip(lower=0.0).to_numpy(dtype=float)


def _ci95_bounds(values: np.ndarray) -> tuple[float, float]:
    """Return percentile-based 95% interval bounds for a 1D numeric array."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _build_bootstrap_demand_paths(
    demand_history: np.ndarray,
    *,
    iterations: int,
    horizon_days: int,
    rng: np.random.Generator,
    block_size: int,
) -> np.ndarray:
    if demand_history.size == 0:
        return np.zeros((iterations, horizon_days), dtype=float)

    effective_block_size = max(1, min(int(block_size), int(demand_history.size)))
    if effective_block_size == 1:
        sample_idx = rng.integers(0, demand_history.size, size=(iterations, horizon_days))
        return demand_history[sample_idx]

    blocks_needed = int(np.ceil(horizon_days / effective_block_size))
    block_starts = rng.integers(0, demand_history.size, size=(iterations, blocks_needed))
    offsets = np.arange(effective_block_size, dtype=int)
    block_indices = (block_starts[..., None] + offsets) % demand_history.size
    demand_paths = demand_history[block_indices].reshape(iterations, blocks_needed * effective_block_size)
    return demand_paths[:, :horizon_days]


def run_inventory_monte_carlo(
    avg_demand: float,
    std_dev: float,
    r_point: float,
    s_stock: float,
    lead_time_days: float = 1.0,
    horizon_days: int = 14,
    iterations: int = 1000,
    random_seed: int = 42,
    demand_history: pd.Series | np.ndarray | list[float] | None = None,
    sampling_method: str = "bootstrap",
    block_size: int = 1,
    starting_inventory: float | None = None,
    production_rate_per_day: float = 0.0,
) -> dict[str, object]:
    """
    Simulate future inventory paths under an ``(r, S)`` policy using NumPy.

    Supported sampling methods:
    - ``bootstrap``: sample historical daily demand with replacement
    - ``block_bootstrap``: sample contiguous historical blocks with replacement
    - ``normal``: sample from a Normal approximation
    """
    avg_demand = max(float(avg_demand), 0.0)
    std_dev = max(float(std_dev), 0.0)
    r_point = max(float(r_point), 0.0)
    s_stock = max(float(s_stock), r_point)
    lead_time_days = max(float(lead_time_days), 0.0)
    horizon_days = max(int(horizon_days), 1)
    iterations = max(int(iterations), 1)
    block_size = max(int(block_size), 1)
    starting_inventory = (
        max(float(starting_inventory), 0.0)
        if starting_inventory is not None
        else float(s_stock)
    )
    production_rate_per_day = max(float(production_rate_per_day), 0.0)

    requested_method = str(sampling_method or "bootstrap").strip().lower()
    if requested_method not in {"bootstrap", "block_bootstrap", "normal"}:
        raise ValueError(
            "sampling_method must be one of 'bootstrap', 'block_bootstrap', or 'normal'"
        )

    history_values = _coerce_nonnegative_array(demand_history)
    resolved_method = requested_method
    if requested_method in {"bootstrap", "block_bootstrap"} and history_values.size == 0:
        resolved_method = "normal"

    if resolved_method == "normal" and history_values.size > 0 and avg_demand == 0.0 and std_dev == 0.0:
        avg_demand = float(history_values.mean())
        std_dev = float(history_values.std(ddof=0))

    rng = np.random.default_rng(random_seed)
    if resolved_method == "bootstrap":
        demand_paths = _build_bootstrap_demand_paths(
            history_values,
            iterations=iterations,
            horizon_days=horizon_days,
            rng=rng,
            block_size=1,
        )
    elif resolved_method == "block_bootstrap":
        demand_paths = _build_bootstrap_demand_paths(
            history_values,
            iterations=iterations,
            horizon_days=horizon_days,
            rng=rng,
            block_size=block_size,
        )
    elif avg_demand == 0.0 and std_dev == 0.0:
        demand_paths = np.zeros((iterations, horizon_days), dtype=float)
    else:
        demand_paths = np.maximum(
            rng.normal(avg_demand, std_dev, size=(iterations, horizon_days)),
            0.0,
        )

    lead_time_steps = max(int(round(lead_time_days)), 0)
    inventory = np.full(iterations, starting_inventory, dtype=float)
    pending_arrival_day = np.full(iterations, -1, dtype=int)
    pending_order_qty = np.zeros(iterations, dtype=float)
    inventory_paths = np.zeros((iterations, horizon_days), dtype=float)
    unmet_paths = np.zeros((iterations, horizon_days), dtype=float)
    stockout_flags = np.zeros((iterations, horizon_days), dtype=bool)
    order_flags = np.zeros((iterations, horizon_days), dtype=bool)

    for day in range(horizon_days):
        arrivals_mask = pending_arrival_day == day
        if np.any(arrivals_mask):
            inventory[arrivals_mask] += pending_order_qty[arrivals_mask]
            pending_arrival_day[arrivals_mask] = -1
            pending_order_qty[arrivals_mask] = 0.0

        if production_rate_per_day > 0.0:
            inventory += production_rate_per_day

        daily_demand = demand_paths[:, day]
        fulfilled_demand = np.minimum(inventory, daily_demand)
        unmet_qty = daily_demand - fulfilled_demand
        inventory -= fulfilled_demand

        stockout_today = unmet_qty > 1e-9
        unmet_paths[:, day] = unmet_qty
        stockout_flags[:, day] = stockout_today

        reorder_mask = (inventory <= r_point) & (pending_arrival_day < 0)
        if np.any(reorder_mask):
            order_qty = np.maximum(s_stock - inventory[reorder_mask], 0.0)
            order_flags[reorder_mask, day] = order_qty > 0.0
            if lead_time_steps <= 0:
                inventory[reorder_mask] += order_qty
            else:
                pending_arrival_day[reorder_mask] = day + lead_time_steps
                pending_order_qty[reorder_mask] = order_qty

        inventory_paths[:, day] = np.maximum(inventory, 0.0)

    total_demand_by_path = demand_paths.sum(axis=1)
    total_unmet_by_path = unmet_paths.sum(axis=1)
    unmet_share_by_path = np.divide(
        total_unmet_by_path,
        total_demand_by_path,
        out=np.zeros_like(total_unmet_by_path, dtype=float),
        where=total_demand_by_path > 0,
    )
    fill_rate_by_path = 1.0 - unmet_share_by_path
    path_stockout = stockout_flags.any(axis=1)
    cumulative_stockout = np.maximum.accumulate(stockout_flags, axis=1)
    total_orders_by_path = order_flags.sum(axis=1).astype(float)
    fill_rate_ci95 = _ci95_bounds(fill_rate_by_path)
    unmet_qty_ci95 = _ci95_bounds(total_unmet_by_path)
    total_demand_ci95 = _ci95_bounds(total_demand_by_path)
    replenishment_orders_ci95 = _ci95_bounds(total_orders_by_path)

    daily_summary = pd.DataFrame(
        {
            "day_number": np.arange(1, horizon_days + 1, dtype=int),
            "inventory_p05": np.percentile(inventory_paths, 5, axis=0),
            "inventory_p10": np.percentile(inventory_paths, 10, axis=0),
            "inventory_p50": np.percentile(inventory_paths, 50, axis=0),
            "inventory_p90": np.percentile(inventory_paths, 90, axis=0),
            "inventory_p95": np.percentile(inventory_paths, 95, axis=0),
            "inventory_mean": inventory_paths.mean(axis=0),
            "demand_p50": np.percentile(demand_paths, 50, axis=0),
            "daily_stockout_probability": stockout_flags.mean(axis=0),
            "cumulative_stockout_probability": cumulative_stockout.mean(axis=0),
            "expected_daily_unmet_qty": unmet_paths.mean(axis=0),
        }
    )

    return {
        "stockout_probability": float(path_stockout.mean()),
        "fill_rate_mean": float(fill_rate_by_path.mean()),
        "fill_rate_ci95_low": fill_rate_ci95[0],
        "fill_rate_ci95_high": fill_rate_ci95[1],
        "expected_unmet_qty": float(total_unmet_by_path.mean()),
        "expected_unmet_qty_ci95_low": unmet_qty_ci95[0],
        "expected_unmet_qty_ci95_high": unmet_qty_ci95[1],
        "expected_total_demand": float(total_demand_by_path.mean()),
        "expected_total_demand_ci95_low": total_demand_ci95[0],
        "expected_total_demand_ci95_high": total_demand_ci95[1],
        "average_replenishment_orders": float(total_orders_by_path.mean()),
        "average_replenishment_orders_ci95_low": replenishment_orders_ci95[0],
        "average_replenishment_orders_ci95_high": replenishment_orders_ci95[1],
        "terminal_inventory_median": float(np.percentile(inventory_paths[:, -1], 50)),
        "terminal_inventory_p10": float(np.percentile(inventory_paths[:, -1], 10)),
        "terminal_inventory_p90": float(np.percentile(inventory_paths[:, -1], 90)),
        "peak_daily_stockout_probability": float(daily_summary["daily_stockout_probability"].max()),
        "peak_daily_stockout_day": int(daily_summary["daily_stockout_probability"].idxmax() + 1),
        "inventory_paths": inventory_paths,
        "demand_paths": demand_paths,
        "daily_summary": daily_summary,
        "resolved_sampling_method": resolved_method,
        "history_observations": int(history_values.size),
        "starting_inventory": float(starting_inventory),
        "production_rate_per_day": float(production_rate_per_day),
        "lead_time_days": float(lead_time_days),
        "reorder_point_units": float(r_point),
        "safety_stock_units": float(s_stock),
    }


def run_monte_carlo_simulation(
    avg_demand: float,
    std_dev: float,
    r_point: float,
    s_stock: float,
    lead_time_days: float = 1.0,
    horizon_days: int = 14,
    iterations: int = 1000,
    random_seed: int = 42,
    demand_history: pd.Series | np.ndarray | list[float] | None = None,
    sampling_method: str = "bootstrap",
    block_size: int = 1,
    starting_inventory: float | None = None,
    production_rate_per_day: float = 0.0,
) -> tuple[float, list[list[float]]]:
    """
    Backward-compatible wrapper returning stockout probability and inventory paths.
    """
    result = run_inventory_monte_carlo(
        avg_demand=avg_demand,
        std_dev=std_dev,
        r_point=r_point,
        s_stock=s_stock,
        lead_time_days=lead_time_days,
        horizon_days=horizon_days,
        iterations=iterations,
        random_seed=random_seed,
        demand_history=demand_history,
        sampling_method=sampling_method,
        block_size=block_size,
        starting_inventory=starting_inventory,
        production_rate_per_day=production_rate_per_day,
    )
    inventory_paths = np.asarray(result["inventory_paths"], dtype=float)
    return float(result["stockout_probability"]), inventory_paths.tolist()
