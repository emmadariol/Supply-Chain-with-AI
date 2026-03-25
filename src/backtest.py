import pandas as pd


def compare_policy_tables(
    baseline_policy: pd.DataFrame,
    adaptive_policy: pd.DataFrame,
) -> pd.DataFrame:
    """Join baseline and adaptive policies for downstream evaluation."""
    merged = baseline_policy.merge(adaptive_policy, on=["warehouse_id", "sku_id"], how="left")
    merged["delta_safety_stock_units"] = (
        merged["recommended_safety_stock_units"] - merged["safety_stock_units"]
    )
    merged["delta_reorder_point_units"] = (
        merged["recommended_reorder_point_units"] - merged["reorder_point_units"]
    )
    return merged
