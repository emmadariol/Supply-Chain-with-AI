import pandas as pd
from src.metrics import pair_policy_cost_components, CostProxyConfig

def simulate_and_score_policies(
    pair_level_panel: pd.DataFrame, 
    cost_config: CostProxyConfig
) -> pd.DataFrame:
    """Calculates savings by comparing baseline vs adaptive costs."""
    results = []
    for _, row in pair_level_panel.iterrows():
        baseline_costs = pair_policy_cost_components(
            pair_row=row,
            reorder_point_units=row["reorder_point_units"],
            safety_stock_units=row["safety_stock_units"],
            config=cost_config
        )
        recommended_costs = pair_policy_cost_components(
            pair_row=row,
            reorder_point_units=row["recommended_reorder_point_units"],
            safety_stock_units=row["recommended_safety_stock_units"],
            config=cost_config
        )
        savings = baseline_costs["total_cost_proxy"] - recommended_costs["total_cost_proxy"]
        results.append({
            "warehouse_id": row["warehouse_id"],
            "sku_id": row["sku_id"],
            "baseline_total_cost": baseline_costs["total_cost_proxy"],
            "recommended_total_cost": recommended_costs["total_cost_proxy"],
            "realized_savings": savings
        })
    return pd.DataFrame(results)

def simulate_inventory_path(daily_demand: pd.DataFrame, policy: pd.DataFrame) -> pd.DataFrame:
    """Restored simulation engine for day-by-day inventory charts."""
    df = daily_demand.merge(policy, on=["warehouse_id", "sku_id"], how="left")
    df = df.sort_values(["warehouse_id", "sku_id", "day_index"])
    results = []

    for (wh_id, sku_id), group in df.groupby(["warehouse_id", "sku_id"]):
        current_inventory = group["initial_stock_units"].iloc[0]
        lead_time = int(group["lead_time_days"].iloc[0]) if "lead_time_days" in group.columns else 2
        pending_shipments = []

        for _, row in group.iterrows():
            day = row["day_index"]
            # Handle arrivals
            arrivals = [s for s in pending_shipments if s[0] == day]
            current_inventory += sum(q for _, q in arrivals)
            pending_shipments = [s for s in pending_shipments if s[0] > day]

            # Handle demand
            demand = row["demand_qty"] if pd.notna(row["demand_qty"]) else 0
            actual_sales = min(current_inventory, demand)
            unmet = demand - actual_sales
            current_inventory -= actual_sales

            # Reorder logic
            rop = row["reorder_point_units"]
            ss = row["safety_stock_units"]
            order_qty = 0
            if current_inventory <= rop and not pending_shipments:
                order_qty = max(ss - current_inventory, 0)
                if order_qty > 0:
                    pending_shipments.append((day + lead_time, order_qty))

            results.append({
                "day_index": day, "warehouse_id": wh_id, "sku_id": sku_id,
                "sim_stock_qty": current_inventory, "sim_unmet_qty": unmet,
                "sim_stockout_flag": 1 if current_inventory <= 0 and demand > 0 else 0
            })
    return pd.DataFrame(results)