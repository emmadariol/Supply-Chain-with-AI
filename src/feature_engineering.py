import pandas as pd


def compute_demand_features(daily_demand: pd.DataFrame) -> pd.DataFrame:
    """Aggregate simple demand features at the warehouse-SKU level."""
    grouped = daily_demand.groupby(["warehouse_id", "sku_id"], dropna=False)
    features = grouped.agg(
        avg_demand_qty=("demand_qty", "mean"),
        demand_std_qty=("demand_qty", "std"),
        total_demand_qty=("demand_qty", "sum"),
        zero_demand_share=("demand_qty", lambda s: (s.fillna(0) == 0).mean()),
        stockout_rate=("stockout_flag", "mean"),
        unmet_demand_qty=("unmet_demand_qty", "sum"),
    )
    return features.reset_index()
