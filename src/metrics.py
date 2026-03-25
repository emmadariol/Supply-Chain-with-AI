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
