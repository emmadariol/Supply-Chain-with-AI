import pandas as pd


def selector_options(policy_table: pd.DataFrame) -> tuple[list, list]:
    warehouses = sorted(policy_table["warehouse_id"].dropna().unique().tolist())
    skus = sorted(policy_table["sku_id"].dropna().unique().tolist())
    return warehouses, skus


def format_policy_view(policy_row: pd.Series) -> dict:
    return {
        "warehouse_id": policy_row["warehouse_id"],
        "sku_id": policy_row["sku_id"],
        "baseline_safety_stock_units": policy_row.get("safety_stock_units"),
        "baseline_reorder_point_units": policy_row.get("reorder_point_units"),
        "recommended_safety_stock_units": policy_row.get("recommended_safety_stock_units"),
        "recommended_reorder_point_units": policy_row.get("recommended_reorder_point_units"),
    }
