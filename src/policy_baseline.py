from dataclasses import dataclass

import pandas as pd


@dataclass
class BaselinePolicy:
    warehouse_id: int | str
    sku_id: int | str
    safety_stock_units: float
    reorder_point_units: float
    initial_stock_units: float


def extract_baseline_policy(config_df: pd.DataFrame) -> pd.DataFrame:
    """Keep the current policy fields used as the benchmark configuration."""
    columns = [
        "warehouse_id",
        "sku_id",
        "safety_stock_units",
        "reorder_point_units",
        "initial_stock_units",
        "production_rate_per_day",
        "active_from_day",
        "active_to_day",
    ]
    return config_df.loc[:, columns].copy()
