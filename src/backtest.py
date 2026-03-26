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
    # Merge demand with the policy being tested
    df = daily_demand.merge(policy, on=["warehouse_id", "sku_id"], how="left")
    df = df.sort_values(["warehouse_id", "sku_id", "day_index"])

    results = []

    for (wh_id, sku_id), group in df.groupby(["warehouse_id", "sku_id"]):
        # Start with the initial stock from the config
        current_inventory = group["initial_stock_units"].iloc[0]
        lead_time = int(group["lead_time_days"].iloc[0]) if "lead_time_days" in group.columns else 2
        
        # Track when orders will arrive (day_index, quantity)
        pending_shipments = []

        for _, row in group.iterrows():
            day = row["day_index"]
            
            # 1. Receive Shipments arriving today
            arrivals = [s for s in pending_shipments if s[0] == day]
            current_inventory += sum(q for _, q in arrivals)
            pending_shipments = [s for s in pending_shipments if s[0] > day]

            # 2. Fulfill Demand
            demand = row["demand_qty"]
            actual_sales = min(current_inventory, demand)
            unmet = demand - actual_sales
            current_inventory -= actual_sales

            # 3. Check Reorder Point (ROP)
            # If inventory is low and no order is already coming, place an order
            rop = row["reorder_point_units"] if "reorder_point_units" in row else row["recommended_reorder_point_units"]
            if current_inventory <= rop and not pending_shipments:
                # Order enough to get back to Safety Stock + ROP
                order_qty = rop + (row.get("safety_stock_units", 0) or row.get("recommended_safety_stock_units", 0))
                pending_shipments.append((day + lead_time, order_qty))

            results.append({
                "day_index": day,
                "warehouse_id": wh_id,
                "sku_id": sku_id,
                "sim_stock_qty": current_inventory,
                "sim_unmet_qty": unmet,
                "sim_stockout_flag": 1 if current_inventory <= 0 and demand > 0 else 0
            })

    return pd.DataFrame(results)