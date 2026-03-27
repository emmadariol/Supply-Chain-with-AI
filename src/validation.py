from dataclasses import dataclass

import pandas as pd


@dataclass
class AuditFinding:
    check_name: str
    severity: str
    message: str


def dataframe_overview(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Return a compact structural overview for a dataframe."""
    return pd.DataFrame(
        [
            {
                "dataset_name": dataset_name,
                "rows": len(df),
                "columns": df.shape[1],
                "duplicate_rows": int(df.duplicated().sum()),
            }
        ]
    )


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


def duplicate_key_rows(df: pd.DataFrame, key_columns: list[str]) -> pd.DataFrame:
    """Return duplicated rows for a candidate business key."""
    if any(column not in df.columns for column in key_columns):
        return pd.DataFrame(columns=df.columns)
    duplicated_mask = df.duplicated(subset=key_columns, keep=False)
    return df.loc[duplicated_mask].sort_values(key_columns).copy()


def non_negative_check(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return rows where numeric columns contain negative values."""
    present_columns = [column for column in columns if column in df.columns]
    if not present_columns:
        return pd.DataFrame(columns=df.columns)
    negative_mask = pd.Series(False, index=df.index)
    for column in present_columns:
        negative_mask = negative_mask | (df[column].fillna(0) < 0)
    return df.loc[negative_mask].copy()


def id_coverage_check(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    join_columns: list[str],
) -> pd.DataFrame:
    """Show keys present on the left but missing on the right."""
    if any(column not in left_df.columns for column in join_columns):
        return pd.DataFrame(columns=join_columns)
    if any(column not in right_df.columns for column in join_columns):
        return left_df.loc[:, join_columns].drop_duplicates().copy()

    left_keys = left_df.loc[:, join_columns].drop_duplicates()
    right_keys = right_df.loc[:, join_columns].drop_duplicates()

    return left_keys.merge(right_keys, on=join_columns, how="left", indicator=True).query("_merge == 'left_only'")


def active_window_consistency(config_df: pd.DataFrame) -> pd.DataFrame:
    """Flag invalid active windows in the policy configuration table."""
    required_columns = {"active_from_day", "active_to_day"}
    if not required_columns.issubset(config_df.columns):
        return pd.DataFrame(columns=config_df.columns)

    invalid_mask = config_df["active_from_day"] > config_df["active_to_day"]
    return config_df.loc[invalid_mask].copy()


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


def shipment_date_consistency(shipments_df: pd.DataFrame) -> pd.DataFrame:
    """Flag shipments whose arrival precedes dispatch."""
    required_columns = {"dispatch_day", "arrival_day"}
    if not required_columns.issubset(shipments_df.columns):
        return pd.DataFrame(columns=shipments_df.columns)

    invalid_mask = shipments_df["arrival_day"] < shipments_df["dispatch_day"]
    return shipments_df.loc[invalid_mask].copy()
