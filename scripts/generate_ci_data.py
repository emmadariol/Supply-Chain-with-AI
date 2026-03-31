import os
import pandas as pd
import numpy as np
from pathlib import Path

def generate_mock_datasets():
    """Generates all required synthetic datasets for the CI pipeline."""
    data_dir = Path("data")
    
    # List of all critical files required by the pipeline to run without KeyErrors
    critical_files = [
        "daily_demand.parquet",
        "warehouse_product_config.parquet",
        "products.parquet",
        "warehouses.parquet",
        "warehouse_distances.parquet"
    ]
    
    # Safety Check: If NOT in CI environment, abort if ANY real data file exists
    if os.getenv("GITHUB_ACTIONS") != "true":
        existing_files = [f for f in critical_files if (data_dir / f).exists()]
        if existing_files:
            print(f"SAFETY ABORT: Real data files found ({', '.join(existing_files)}).")
            print("Mock generation skipped to protect your local environment.")
            return

    # Ensure the data directory exists
    data_dir.mkdir(exist_ok=True)
    n_days = 30

    # 1. DAILY DEMAND: Required for cleaning and metrics
    pd.DataFrame({
        'day_index': np.arange(n_days),
        'warehouse_id': ['WH_MOCK'] * n_days,
        'sku_id': ['SKU_MOCK'] * n_days,
        'demand_qty': np.random.poisson(5, n_days).astype(float),
        'stock_qty': [20.0] * n_days,
        'unmet_demand_qty': [0.0] * n_days,
        'local_client_sales_qty': [5.0] * n_days,
        'stockout_flag': [0] * n_days,
        'production_qty': [0.0] * n_days,
        'received_qty': [0.0] * n_days,
        'shipped_to_network_qty': [0.0] * n_days,
        'promotion_active': [False] * n_days,
        'is_holiday': [False] * n_days,
        'is_active': [True] * n_days,
        'weather_goodness': [0.5] * n_days
    }).to_parquet(data_dir / "daily_demand.parquet", index=False)

    # 2. CONFIG: Parameters for baseline policy and backtest
    pd.DataFrame({
        'warehouse_id': ['WH_MOCK'],
        'sku_id': ['SKU_MOCK'],
        'reorder_point_units': [10.0],
        'safety_stock_units': [15.0],
        'initial_stock_units': [20.0], # Fixes the previous KeyError
        'active_from_day': [0],
        'active_to_day': [100],
        'production_rate_per_day': [0.0]
    }).to_parquet(data_dir / "warehouse_product_config.parquet", index=False)

    # 3. PRODUCTS: Required for cost and weight calculations
    pd.DataFrame({
        'sku_id': ['SKU_MOCK'], 
        'unit_cost_eur': [10.0], 
        'unit_weight_kg': [0.5]
    }).to_parquet(data_dir / "products.parquet", index=False)
    
    # 4. WAREHOUSES: Required for structural joins
    pd.DataFrame({
        'warehouse_id': ['WH_MOCK'], 
        'region': ['EUROPE']
    }).to_parquet(data_dir / "warehouses.parquet", index=False)
    
    # 5. DISTANCES: Required for lead-time and transport costs
    pd.DataFrame({
        'from_warehouse_id': ['WH_SOURCE'],
        'to_warehouse_id': ['WH_MOCK'],
        'distance_km': [100.0],
        'lead_time_days': [2.0]
    }).to_parquet(data_dir / "warehouse_distances.parquet", index=False)

    print("CI Mock data generated successfully. All required columns are present.")

if __name__ == "__main__":
    generate_mock_datasets()