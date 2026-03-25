import numpy as np
import pandas as pd


SERVICE_LEVEL_TO_Z = {
    0.90: 1.28,
    0.95: 1.64,
    0.975: 1.96,
    0.99: 2.33,
}


def recommend_policy(
    demand_features: pd.DataFrame,
    lead_times: pd.DataFrame,
    service_level: float = 0.95,
) -> pd.DataFrame:
    """Compute a simple adaptive policy based on demand and lead time."""
    z_score = SERVICE_LEVEL_TO_Z.get(service_level, 1.64)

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
