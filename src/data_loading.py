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
    """Load a parquet dataset from the local data directory."""
    path = dataset_path(dataset_name)
    
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
        
    df = pd.read_parquet(path)
    
    # Standardize IDs to strings
    for col in ["warehouse_id", "sku_id"]:
        if col in df.columns:
            normalized = df[col].where(df[col].notna(), pd.NA).astype("string")
            df[col] = normalized.str.strip()
            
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
