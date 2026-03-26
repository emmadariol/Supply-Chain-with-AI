import pandas as pd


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

def calculate_service_level_gap(daily_demand: pd.DataFrame, target_service_level: float) -> float:
    """Objective: How far was the actual service from the target?"""
    if daily_demand.empty:
        return 0.0
    # Actual Service Level = 1 - Stockout Rate
    actual_service = 1.0 - daily_demand["stockout_flag"].mean()
    return float(actual_service - target_service_level)

def calculate_inventory_days_of_cover(avg_demand: float, safety_stock: float) -> float:
    """Objective: How many days of safety buffer are we holding?"""
    if avg_demand <= 0:
        return 0.0
    return float(safety_stock / avg_demand)

def calculate_policy_drift(baseline_value: float, recommended_value: float) -> float:
    """
    Measures the 'Structural Break' between the static baseline and 
    the current demand reality.
    """
    if baseline_value == 0:
        return 1.0 if recommended_value > 0 else 0.0
    return float((recommended_value - baseline_value) / baseline_value)

def get_drift_severity(drift_pct: float) -> str:
    """Categorizes the drift for the UI."""
    abs_drift = abs(drift_pct)
    if abs_drift < 0.10:
        return "Stable"
    elif abs_drift < 0.25:
        return "Drifting"
    else:
        return "Structural Break"