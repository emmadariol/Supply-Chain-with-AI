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


def simulate_inventory_path(daily_demand: pd.DataFrame, policy: pd.DataFrame) -> pd.DataFrame:
    """
    The core simulation engine.
    Calculates day-by-day stock levels based on a specific ROP and Safety Stock.
    """
    df = daily_demand.merge(policy, on=["warehouse_id", "sku_id"], how="left")
    df = df.sort_values(["warehouse_id", "sku_id", "day_index"])

    results = []

    for (wh_id, sku_id), group in df.groupby(["warehouse_id", "sku_id"]):
        current_inventory = group["initial_stock_units"].iloc[0]
        lead_time = int(group["lead_time_days"].iloc[0]) if "lead_time_days" in group.columns else 2

        pending_shipments = []

        for _, row in group.iterrows():
            day = row["day_index"]

            arrivals = [s for s in pending_shipments if s[0] == day]
            current_inventory += sum(q for _, q in arrivals)
            pending_shipments = [s for s in pending_shipments if s[0] > day]

            demand = row["demand_qty"] if pd.notna(row["demand_qty"]) else 0
            actual_sales = min(current_inventory, demand)
            unmet = demand - actual_sales
            current_inventory -= actual_sales

            reorder_point = (
                row["recommended_reorder_point_units"]
                if "recommended_reorder_point_units" in group.columns
                else row["reorder_point_units"]
            )
            target_safety_stock = (
                row["recommended_safety_stock_units"]
                if "recommended_safety_stock_units" in group.columns
                else row["safety_stock_units"]
            )

            order_qty = 0
            if current_inventory <= reorder_point and not pending_shipments:
                order_qty = max(target_safety_stock - current_inventory, 0)
                if order_qty > 0:
                    pending_shipments.append((day + lead_time, order_qty))

            results.append({
                "day_index": day,
                "warehouse_id": wh_id,
                "sku_id": sku_id,
                "sim_stock_qty": current_inventory,
                "sim_unmet_qty": unmet,
                "sim_stockout_flag": 1 if current_inventory <= 0 and demand > 0 else 0,
                "sim_reorder_point_units": reorder_point,
                "sim_target_safety_stock_units": target_safety_stock,
                "sim_order_qty": order_qty,
                "sim_replenishment_flag": 1 if order_qty > 0 else 0,
            })

    return pd.DataFrame(results)
