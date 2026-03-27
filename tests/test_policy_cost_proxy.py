import pandas as pd

from src.metrics import CostProxyConfig, pair_policy_cost_components
from src.policy_adaptive import recommend_policy_by_cost_proxy


def test_pair_policy_cost_components_adds_perishability_only_for_perishable_items() -> None:
    pair_row = pd.Series(
        {
            "avg_demand_qty": 10.0,
            "demand_std_qty": 2.0,
            "total_demand_qty": 1000.0,
            "active_days": 100,
            "inbound_lead_time_days_median": 2.0,
            "inbound_distance_km_median": 120.0,
            "unit_cost_eur": 5.0,
            "unit_weight_kg": 1.0,
            "production_rate_per_day": 0.0,
            "perishable": True,
            "shelf_life_days": 3.0,
        }
    )

    costs = pair_policy_cost_components(pair_row, reorder_point_units=20, safety_stock_units=80)
    assert costs["perishability_risk_cost"] > 0
    assert costs["total_cost_proxy"] > costs["holding_cost"]


def test_recommend_policy_by_cost_proxy_returns_expected_columns() -> None:
    pair_panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "avg_demand_qty": 12.0,
                "demand_std_qty": 4.0,
                "total_demand_qty": 1200.0,
                "active_days": 100,
                "inbound_lead_time_days_median": 2.0,
                "inbound_distance_km_median": 100.0,
                "unit_cost_eur": 6.0,
                "unit_weight_kg": 1.5,
                "production_rate_per_day": 0.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "reorder_point_units": 15.0,
                "safety_stock_units": 25.0,
            }
        ]
    )

    recommendations = recommend_policy_by_cost_proxy(
        pair_level_panel=pair_panel,
        cost_config=CostProxyConfig(stockout_penalty_multiplier=5.0),
    )

    assert len(recommendations) == 1
    assert "recommended_total_cost_proxy" in recommendations.columns
    assert "recommended_reorder_point_units" in recommendations.columns
    assert "recommended_safety_stock_units" in recommendations.columns
    assert recommendations.loc[0, "recommended_safety_stock_units"] >= recommendations.loc[0, "recommended_reorder_point_units"]


def test_isolated_warehouse_has_higher_service_cost_for_same_policy() -> None:
    base_row = {
        "avg_demand_qty": 10.0,
        "demand_std_qty": 3.0,
        "total_demand_qty": 1000.0,
        "active_days": 100,
        "unit_cost_eur": 5.0,
        "unit_weight_kg": 1.0,
        "production_rate_per_day": 0.0,
        "perishable": False,
        "shelf_life_days": pd.NA,
    }
    central = pd.Series(
        {
            **base_row,
            "inbound_lead_time_days_median": 1.0,
            "inbound_distance_km_median": 50.0,
        }
    )
    isolated = pd.Series(
        {
            **base_row,
            "inbound_lead_time_days_median": 3.0,
            "inbound_distance_km_median": 500.0,
        }
    )

    central_costs = pair_policy_cost_components(central, reorder_point_units=15, safety_stock_units=30)
    isolated_costs = pair_policy_cost_components(isolated, reorder_point_units=15, safety_stock_units=30)

    assert isolated_costs["warehouse_isolation_factor"] > central_costs["warehouse_isolation_factor"]
    assert isolated_costs["service_cost"] > central_costs["service_cost"]
