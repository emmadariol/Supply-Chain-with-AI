from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

EXPECTED_DATASETS = {
    "warehouse_product_config": "warehouse_product_config.parquet",
    "daily_demand": "daily_demand.parquet",
    "warehouse_distances": "warehouse_distances.parquet",
    "products": "products.parquet",
    "warehouses": "warehouses.parquet",
    "inter_warehouse_shipments": "inter_warehouse_shipments.parquet",
}


def dataset_path(dataset_name: str) -> Path:
    """Resolve the local path for a named dataset."""
    try:
        filename = EXPECTED_DATASETS[dataset_name]
    except KeyError as exc:
        available = ", ".join(sorted(EXPECTED_DATASETS))
        raise KeyError(f"Unknown dataset '{dataset_name}'. Available: {available}") from exc
    return DATA_DIR / filename


def load_parquet_dataset(dataset_name: str) -> pd.DataFrame:
    path = dataset_path(dataset_name)
    df = pd.read_parquet(path)
    
    # Standardize IDs to strings and remove 'W' or 'A' prefixes if inconsistent
    for col in ["warehouse_id", "sku_id"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            
    return df

    # CRITICAL: Normalize IDs to strings to ensure 'W03' matches 'W03' 
    # and prevent 'nan' results in the UI due to type mismatch.
    if "warehouse_id" in df.columns:
        df["warehouse_id"] = df["warehouse_id"].astype(str)
    if "sku_id" in df.columns:
        df["sku_id"] = df["sku_id"].astype(str)
        
    return df


def dataset_availability() -> pd.DataFrame:
    """Report whether each expected dataset is present locally."""
    rows = []
    for dataset_name, filename in EXPECTED_DATASETS.items():
        path = DATA_DIR / filename
        rows.append(
            {
                "dataset_name": dataset_name,
                "filename": filename,
                "exists": path.exists(),
                "path": str(path),
            }
        )
    return pd.DataFrame(rows)
