import pandas as pd

from src.metrics import CostProxyConfig, pair_policy_cost_components, run_monte_carlo_simulation
from src.backtest import simulate_inventory_path
from src.policy_adaptive import (
    PolicySearchConfig,
    implied_cycle_service_level,
    recommend_production_posture,
    recommend_policy_by_cost_proxy,
    service_level_to_z,
)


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
    assert "selected_baseline_scale_factor" in recommendations.columns
    assert "recommended_implied_service_level" in recommendations.columns
    assert "meets_required_service_level" in recommendations.columns
    assert "production_posture" in recommendations.columns
    assert "recommended_production_rate_per_day" in recommendations.columns
    assert recommendations.loc[0, "recommended_safety_stock_units"] >= recommendations.loc[0, "recommended_reorder_point_units"]


def test_recommend_policy_by_cost_proxy_can_reduce_inventory_vs_baseline() -> None:
    pair_panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "avg_demand_qty": 1.0,
                "demand_std_qty": 0.1,
                "total_demand_qty": 100.0,
                "active_days": 100,
                "inbound_lead_time_days_median": 1.0,
                "inbound_distance_km_median": 20.0,
                "unit_cost_eur": 20.0,
                "unit_weight_kg": 1.0,
                "production_rate_per_day": 0.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "reorder_point_units": 40.0,
                "safety_stock_units": 70.0,
            }
        ]
    )

    recommendations = recommend_policy_by_cost_proxy(
        pair_level_panel=pair_panel,
        cost_config=CostProxyConfig(
            stockout_penalty_multiplier=1.0,
            holding_rate_per_day=0.01,
        ),
    )

    assert recommendations.loc[0, "recommended_reorder_point_units"] < recommendations.loc[0, "baseline_reorder_point_units"]
    assert recommendations.loc[0, "recommended_safety_stock_units"] < recommendations.loc[0, "baseline_safety_stock_units"]


def test_recommend_policy_by_cost_proxy_enforces_required_service_level_when_forced() -> None:
    pair_panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "avg_demand_qty": 10.0,
                "demand_std_qty": 3.0,
                "total_demand_qty": 1000.0,
                "active_days": 100,
                "inbound_lead_time_days_median": 2.0,
                "inbound_distance_km_median": 100.0,
                "unit_cost_eur": 10.0,
                "unit_weight_kg": 1.0,
                "production_rate_per_day": 0.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "reorder_point_units": 5.0,
                "safety_stock_units": 10.0,
            }
        ]
    )

    recommendations = recommend_policy_by_cost_proxy(
        pair_level_panel=pair_panel,
        search_config=PolicySearchConfig(service_levels=(0.99,)),
        cost_config=CostProxyConfig(stockout_penalty_multiplier=5.0),
    )

    assert recommendations.loc[0, "required_service_level"] == 0.99
    assert recommendations.loc[0, "meets_required_service_level"]
    assert recommendations.loc[0, "recommended_implied_service_level"] >= 0.99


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


def test_transfer_dependency_drops_to_zero_when_local_production_covers_demand() -> None:
    pair_row = pd.Series(
        {
            "avg_demand_qty": 5.0,
            "demand_std_qty": 1.0,
            "total_demand_qty": 500.0,
            "active_days": 100,
            "inbound_lead_time_days_median": 2.0,
            "inbound_distance_km_median": 100.0,
            "unit_cost_eur": 10.0,
            "unit_weight_kg": 2.0,
            "production_rate_per_day": 8.0,
            "perishable": False,
            "shelf_life_days": pd.NA,
        }
    )

    costs = pair_policy_cost_components(pair_row, reorder_point_units=10, safety_stock_units=20)

    assert costs["transfer_dependency_factor"] == 0.0
    assert costs["redistribution_cost"] == 0.0


def test_recommend_production_posture_can_pause_local_production() -> None:
    decision = recommend_production_posture(
        pair_row=pd.Series(
            {
                "avg_demand_qty": 5.0,
                "avg_stock_qty": 500.0,
                "avg_production_qty": 15.0,
                "production_rate_per_day": 15.0,
                "stockout_rate": 0.0,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 1500.0,
            }
        ),
        recommended_reorder_point_units=20.0,
        recommended_safety_stock_units=40.0,
    )

    assert decision["production_posture"] == "pause_local_production"
    assert decision["recommended_production_rate_per_day"] == 0.0


def test_recommend_production_posture_can_increase_local_production() -> None:
    decision = recommend_production_posture(
        pair_row=pd.Series(
            {
                "avg_demand_qty": 10.0,
                "avg_stock_qty": 5.0,
                "avg_production_qty": 4.0,
                "production_rate_per_day": 4.0,
                "stockout_rate": 0.2,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 400.0,
            }
        ),
        recommended_reorder_point_units=15.0,
        recommended_safety_stock_units=20.0,
    )

    assert decision["production_posture"] == "increase_local_production"
    assert decision["recommended_production_rate_per_day"] >= 10.0


def test_monte_carlo_rewards_higher_target_stock() -> None:
    low_target_prob, _ = run_monte_carlo_simulation(
        avg_demand=4.0,
        std_dev=1.0,
        r_point=5.0,
        s_stock=8.0,
        lead_time_days=1.0,
        horizon_days=14,
        iterations=400,
        random_seed=123,
    )
    high_target_prob, _ = run_monte_carlo_simulation(
        avg_demand=4.0,
        std_dev=1.0,
        r_point=5.0,
        s_stock=12.0,
        lead_time_days=1.0,
        horizon_days=14,
        iterations=400,
        random_seed=123,
    )

    assert high_target_prob < low_target_prob


def test_service_level_to_z_interpolates_between_supported_levels() -> None:
    z_975 = service_level_to_z(0.975)
    z_980 = service_level_to_z(0.98)
    z_990 = service_level_to_z(0.99)

    assert z_975 < z_980 < z_990


def test_implied_cycle_service_level_increases_with_reorder_point() -> None:
    low_service = implied_cycle_service_level(10.0, 3.0, 2.0, 8.0)
    high_service = implied_cycle_service_level(10.0, 3.0, 2.0, 20.0)

    assert high_service > low_service


def test_simulate_inventory_path_respects_local_production() -> None:
    daily_demand = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 1,
                "stock_qty": 0.0,
                "demand_qty": 4.0,
                "production_qty": 5.0,
                "shipped_to_network_qty": 0.0,
            }
        ]
    )
    policy = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "initial_stock_units": 0.0,
                "lead_time_days": 1,
                "reorder_point_units": 0.0,
                "safety_stock_units": 0.0,
            }
        ]
    )

    sim_df = simulate_inventory_path(daily_demand, policy)

    assert sim_df.loc[0, "sim_production_qty"] == 5.0
    assert sim_df.loc[0, "sim_unmet_qty"] == 0.0
    assert sim_df.loc[0, "sim_stock_qty"] == 1.0


def test_simulate_inventory_path_uses_observed_start_stock_and_network_outflows() -> None:
    daily_demand = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 1,
                "stock_qty": 10.0,
                "demand_qty": 3.0,
                "production_qty": 5.0,
                "shipped_to_network_qty": 4.0,
            }
        ]
    )
    policy = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "initial_stock_units": 1000.0,
                "lead_time_days": 1,
                "reorder_point_units": 0.0,
                "safety_stock_units": 0.0,
            }
        ]
    )

    sim_df = simulate_inventory_path(daily_demand, policy)

    assert sim_df.loc[0, "sim_shipped_to_network_qty"] == 4.0
    assert sim_df.loc[0, "sim_stock_qty"] == 8.0
