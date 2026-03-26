import pandas as pd
import numpy as np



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
    

def calculate_confidence_score(daily_demand: pd.DataFrame) -> tuple[float, str]:
    """
    Evaluates if the recommendation is based on enough data.
    Returns: (Score 0-1, Category Label)
    """
    days_of_data = len(daily_demand)
    
    if days_of_data < 14:
        return 0.3, "LOW (Insufficient History)"
    elif days_of_data < 30:
        return 0.7, "MEDIUM (Limited History)"
    else:
        # Check for 'zero-heavy' data which is harder to predict
        zero_rate = (daily_demand["demand_qty"] == 0).mean()
        if zero_rate > 0.8:
            return 0.6, "MEDIUM (Highly Intermittent)"
        return 1.0, "HIGH"
 


def run_monte_carlo_simulation(avg_demand, std_dev, r_point, s_stock, iterations=1000):
    """Simulates 1000 paths to find the probability of stockout."""
    # Generate 1000 random demand scenarios based on historical stats
    simulated_demand = np.random.normal(avg_demand, std_dev, iterations)
    
    # A stockout occurs if demand exceeds (Current Inventory + Safety Stock)
    # For a simple check, we compare against the Reorder Point logic
    stockouts = np.sum(simulated_demand > r_point)
    
    prob_of_stockout = (stockouts / iterations)
    conf_interval = np.percentile(simulated_demand, [5, 95])
    
    return prob_of_stockout, conf_interval