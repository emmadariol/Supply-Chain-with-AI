from dataclasses import dataclass

import pandas as pd


@dataclass
class AuditFinding:
    check_name: str
    severity: str
    message: str


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing values by column."""
    summary = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_share": df.isna().mean(),
            "dtype": df.dtypes.astype(str),
        }
    )
    return summary.sort_values(["missing_count", "missing_share"], ascending=False)


def logical_stock_consistency(daily_demand: pd.DataFrame) -> pd.DataFrame:
    """Flag obvious stock and stockout inconsistencies for later audit review."""
    checks = daily_demand.copy()
    checks["stockout_without_unmet"] = (
        checks["stockout_flag"].fillna(0).astype(bool) & (checks["unmet_demand_qty"].fillna(0) <= 0)
    )
    checks["unmet_without_stockout"] = (
        checks["unmet_demand_qty"].fillna(0) > 0
    ) & (~checks["stockout_flag"].fillna(0).astype(bool))
    checks["negative_stock"] = checks["stock_qty"].fillna(0) < 0
    return checks[
        ["warehouse_id", "sku_id", "day_index", "stockout_without_unmet", "unmet_without_stockout", "negative_stock"]
    ]
