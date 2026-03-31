import os
import pandas as pd
import numpy as np
from pathlib import Path

def generate_mock_datasets():
    """Generates minimal synthetic data for CI testing."""
    data_dir = Path("data")
    
    if os.getenv("GITHUB_ACTIONS") != "true" and (data_dir / "daily_demand.parquet").exists():
        print("Safety Catch: Real data detected. Skipping mock generation.")
        return

    data_dir.mkdir(exist_ok=True)
    
    # 1. daily_demand.parquet
    pd.DataFrame({
        'day_index': np.arange(30),
        'warehouse_id': ['WH_MOCK'] * 30,
        'sku_id': ['SKU_MOCK'] * 30,
        'demand_qty': np.random.poisson(5, 30).astype(float),
        'stock_qty': [20.0] * 30,
        'is_active': [True] * 30
    }).to_parquet(data_dir / "daily_demand.parquet")

    # 2. warehouse_product_config.parquet
    pd.DataFrame({
        'warehouse_id': ['WH_MOCK'],
        'sku_id': ['SKU_MOCK'],
        'reorder_point_units': [10.0],
        'safety_stock_units': [15.0],
        'active_from_day': [0],
        'active_to_day': [100],
        'production_rate_per_day': [0.0]
    }).to_parquet(data_dir / "warehouse_product_config.parquet")


    for name in ["warehouses", "products", "warehouse_distances"]:
        pd.DataFrame().to_parquet(data_dir / f"{name}.parquet")
    
    print("CI Synthetic data generated successfully.")

if __name__ == "__main__":
    generate_mock_datasets()