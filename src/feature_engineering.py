import pandas as pd


def compute_demand_features(daily_demand: pd.DataFrame) -> pd.DataFrame:
    """Aggregate demand features and handle missing data."""
    if daily_demand.empty:
        return pd.DataFrame([{
            "warehouse_id": None, 
            "sku_id": None,
            "avg_demand_qty": 0.0, 
            "demand_std_qty": 0.0,
            "total_demand_qty": 0.0, 
            "stockout_rate": 0.0,
            "unmet_demand_qty": 0.0
        }])

    grouped = daily_demand.groupby(["warehouse_id", "sku_id"], dropna=False)
    features = grouped.agg(
        avg_demand_qty=("demand_qty", "mean"),
        demand_std_qty=("demand_qty", "std"),
        total_demand_qty=("demand_qty", "sum"),
        stockout_rate=("stockout_flag", "mean"),
        unmet_demand_qty=("unmet_demand_qty", "sum"),
    ).reset_index()

    # Fill any remaining NaNs (like StdDev on a single data point) with 0
    return features.fillna(0)
