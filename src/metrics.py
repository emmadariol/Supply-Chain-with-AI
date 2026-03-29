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
    perishability_base_weight: float = 30.0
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
    - perishability risk cost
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

    is_perishable = bool(row.get("perishable", False))
    shelf_life_days = row.get("shelf_life_days")
    excess_perishable_units = 0.0
    perishability_weight = 0.0
    perishability_risk_cost = 0.0

    if is_perishable and pd.notna(shelf_life_days) and float(shelf_life_days) > 0:
        saleable_units_before_expiry = avg_demand_qty * float(shelf_life_days)
        excess_perishable_units = max(avg_inventory_proxy_units - saleable_units_before_expiry, 0.0)
        perishability_weight = config.perishability_base_weight / float(shelf_life_days)
        perishability_risk_cost = excess_perishable_units * unit_cost_eur * perishability_weight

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

    total_cost_proxy = service_cost + holding_cost + perishability_risk_cost + redistribution_cost

    return {
        "service_cost": float(service_cost),
        "holding_cost": float(holding_cost),
        "perishability_risk_cost": float(perishability_risk_cost),
        "redistribution_cost": float(redistribution_cost),
        "total_cost_proxy": float(total_cost_proxy),
        "expected_shortage_units_per_cycle": float(shortage_per_cycle_units),
        "expected_replenishment_events": float(expected_replenishment_events),
        "avg_inventory_proxy_units": float(avg_inventory_proxy_units),
        "excess_perishable_units": float(excess_perishable_units),
        "perishability_weight": float(perishability_weight),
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


def run_monte_carlo_simulation(
    avg_demand: float,
    std_dev: float,
    r_point: float,
    s_stock: float,
    lead_time_days: float = 1.0,
    horizon_days: int = 14,
    iterations: int = 1000,
    random_seed: int = 42,
) -> tuple[float, list[float]]:
    """
    Lightweight Monte Carlo replay for a trigger-to-target inventory policy.

    Each iteration simulates a short daily inventory path with:
    - daily demand draws from a clipped Normal distribution
    - reorder trigger at `r_point`
    - replenishment target at `s_stock`
    - inbound orders arriving after `lead_time_days`

    Returns:
        prob_of_stockout:
            Share of simulated paths with at least one stockout day.
        ending_inventory_levels:
            Final inventory position of each simulated path, useful for a
            compact distribution chart in the app.
    """
    avg_demand = max(float(avg_demand), 0.0)
    std_dev = max(float(std_dev), 0.0)
    r_point = max(float(r_point), 0.0)
    s_stock = max(float(s_stock), r_point)
    lead_time_days = max(float(lead_time_days), 0.0)
    horizon_days = max(int(horizon_days), 1)
    iterations = max(int(iterations), 1)

    if avg_demand == 0 and std_dev == 0:
        return 0.0, [s_stock] * iterations

    rng = np.random.default_rng(random_seed)
    lead_time_steps = max(int(round(lead_time_days)), 0)
    stockout_count = 0
    ending_inventory_levels: list[float] = []

    for _ in range(iterations):
        inventory = s_stock
        has_stockout = False
        pending_orders: dict[int, float] = {}

        for day in range(horizon_days):
            inventory += pending_orders.pop(day, 0.0)

            daily_demand = max(float(rng.normal(avg_demand, std_dev)), 0.0)
            fulfilled_demand = min(inventory, daily_demand)
            inventory -= fulfilled_demand

            if daily_demand > fulfilled_demand:
                has_stockout = True

            if inventory <= r_point and not pending_orders:
                order_qty = max(s_stock - inventory, 0.0)
                arrival_day = day + lead_time_steps
                if arrival_day < horizon_days:
                    pending_orders[arrival_day] = order_qty

        if has_stockout:
            stockout_count += 1
        ending_inventory_levels.append(float(inventory))

    prob_of_stockout = stockout_count / iterations
    return float(prob_of_stockout), ending_inventory_levels
