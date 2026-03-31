import os
import pandas as pd
import numpy as np
from pathlib import Path

def generate_mock_datasets():
    data_dir = Path("data")
    
    if os.getenv("GITHUB_ACTIONS") != "true" and (data_dir / "daily_demand.parquet").exists():
        return 
    
    data_dir.mkdir(exist_ok=True)
    

    n_rows = 30
    pd.DataFrame({
        'day_index': np.arange(n_rows),
        'warehouse_id': ['WH_MOCK'] * n_rows,
        'sku_id': ['SKU_MOCK'] * n_rows,
        'demand_qty': np.random.poisson(5, n_rows).astype(float),
        'stock_qty': [20.0] * n_rows,
        'unmet_demand_qty': [0.0] * n_rows,
        'local_client_sales_qty': [5.0] * n_rows,
        'stockout_flag': [0] * n_rows,
        'production_qty': [0.0] * n_rows,
        'received_qty': [0.0] * n_rows,
        'shipped_to_network_qty': [0.0] * n_rows,
        'promotion_active': [False] * n_rows,
        'is_holiday': [False] * n_rows,
        'is_active': [True] * n_rows,
        'weather_goodness': [0.5] * n_rows
    }).to_parquet(data_dir / "daily_demand.parquet", index=False)

    
    pd.DataFrame({
        'warehouse_id': ['WH_MOCK'],
        'sku_id': ['SKU_MOCK'],
        'reorder_point_units': [10.0],
        'safety_stock_units': [15.0],
        'active_from_day': [0],
        'active_to_day': [100],
        'production_rate_per_day': [0.0]
    }).to_parquet(data_dir / "warehouse_product_config.parquet", index=False)

    
    pd.DataFrame({'sku_id': ['SKU_MOCK'], 'unit_cost_eur': [10.0]}).to_parquet(data_dir / "products.parquet")
    pd.DataFrame({'warehouse_id': ['WH_MOCK'], 'region': ['REGION_A']}).to_parquet(data_dir / "warehouses.parquet")
    
    
    pd.DataFrame({
        'from_warehouse_id': ['WH_SOURCE'],
        'to_warehouse_id': ['WH_MOCK'],
        'distance_km': [100.0],
        'lead_time_days': [2.0]
    }).to_parquet(data_dir / "warehouse_distances.parquet")
    
    print("CI Mock data generated with all required columns.")

if __name__ == "__main__":
    generate_mock_datasets()