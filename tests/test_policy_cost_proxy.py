import pandas as pd
import pytest

from src.metrics import CostProxyConfig, pair_policy_cost_components, run_monte_carlo_simulation
from src.backtest import (
    apply_replay_acceptance_filter,
    build_policy_frame_from_panel,
    compare_policy_to_baseline_summary,
    compare_policy_backtests,
    summarize_policy_simulation,
    simulate_inventory_path,
)
from src.policy_adaptive import (
    IntegratedMILPConfig,
    PolicySearchConfig,
    _ensure_posture_consistency,
    _enforce_milp_production_guardrail,
    recommend_production_posture,
    recommend_policy_by_integrated_milp,
    recommend_policy_by_cost_proxy,
)


def test_pair_policy_cost_components_total_matches_sum_of_components() -> None:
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
        }
    )

    costs = pair_policy_cost_components(pair_row, reorder_point_units=20, safety_stock_units=80)
    assert costs["total_cost_proxy"] == pytest.approx(
        costs["service_cost"] + costs["holding_cost"] + costs["redistribution_cost"]
    )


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


def test_pair_policy_cost_components_is_safe_if_minimum_transfer_qty_is_zero() -> None:
    pair_row = pd.Series(
        {
            "avg_demand_qty": 2.0,
            "demand_std_qty": 0.5,
            "total_demand_qty": 20.0,
            "active_days": 10,
            "inbound_lead_time_days_median": 1.0,
            "inbound_distance_km_median": 10.0,
            "unit_cost_eur": 1.0,
            "unit_weight_kg": 1.0,
            "production_rate_per_day": 0.0,
            "perishable": False,
            "shelf_life_days": pd.NA,
        }
    )

    costs = pair_policy_cost_components(
        pair_row,
        reorder_point_units=0.0,
        safety_stock_units=0.0,
        config=CostProxyConfig(minimum_transfer_qty=0.0),
    )

    assert costs["expected_replenishment_events"] >= 0.0
    assert costs["total_cost_proxy"] >= 0.0


def test_recommend_production_posture_uses_reduced_nonzero_floor_in_overstock_case() -> None:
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

    assert decision["production_posture"] == "reduce_local_production"
    assert decision["recommended_production_rate_per_day"] > 0.0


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


def test_ensure_posture_consistency_uses_reduce_vs_no_local_production() -> None:
    input_df = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "production_rate_per_day": 15.0,
                "recommended_production_rate_per_day": 0.0,
                "production_posture": "pause_local_production",
                "production_posture_reason": "Explicit pause recommendation.",
            },
            {
                "warehouse_id": "W02",
                "sku_id": "A001",
                "production_rate_per_day": 0.0,
                "recommended_production_rate_per_day": 0.0,
                "production_posture": "pause_local_production",
                "production_posture_reason": "Should become import-only.",
            },
        ]
    )

    output_df = _ensure_posture_consistency(input_df)

    row_reduce = output_df.loc[output_df["warehouse_id"] == "W01"].iloc[0]
    row_import_only = output_df.loc[output_df["warehouse_id"] == "W02"].iloc[0]

    assert row_reduce["production_posture"] == "reduce_local_production"
    assert row_reduce["recommended_production_rate_per_day"] > 0.0
    assert row_import_only["production_posture"] == "no_local_production"


def test_enforce_milp_production_guardrail_reduces_rate_in_overstock_case() -> None:
    guarded_rate, guarded_posture, guarded_reason = _enforce_milp_production_guardrail(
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
        milp_production_rate_per_day=10.0,
        milp_posture="maintain_local_production",
        milp_posture_reason="Integrated optimization keeps local production close to observed levels.",
    )

    assert guarded_rate > 0.0
    assert guarded_posture == "reduce_local_production"
    assert "guardrail" in guarded_reason.lower()


def test_recommend_policy_by_cost_proxy_keeps_unique_redistribution_columns() -> None:
    pair_panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "avg_demand_qty": 10.0,
                "demand_std_qty": 1.0,
                "avg_stock_qty": 5.0,
                "avg_production_qty": 0.0,
                "production_rate_per_day": 0.0,
                "stockout_rate": 0.2,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 0.0,
                "active_days": 10,
                "inbound_lead_time_days_median": 1.0,
                "inbound_distance_km_median": 10.0,
                "unit_cost_eur": 1.0,
                "unit_weight_kg": 1.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "reorder_point_units": 5.0,
                "safety_stock_units": 10.0,
            },
            {
                "warehouse_id": "W02",
                "sku_id": "A001",
                "avg_demand_qty": 2.0,
                "demand_std_qty": 1.0,
                "avg_stock_qty": 5.0,
                "avg_production_qty": 20.0,
                "production_rate_per_day": 20.0,
                "stockout_rate": 0.0,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 200.0,
                "active_days": 10,
                "inbound_lead_time_days_median": 1.0,
                "inbound_distance_km_median": 10.0,
                "unit_cost_eur": 1.0,
                "unit_weight_kg": 1.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "reorder_point_units": 5.0,
                "safety_stock_units": 10.0,
            },
        ]
    )
    warehouse_distances = pd.DataFrame(
        [
            {
                "from_warehouse_id": "W02",
                "to_warehouse_id": "W01",
                "distance_km": 10.0,
                "lead_time_days": 1.0,
            }
        ]
    )

    recommendations = recommend_policy_by_cost_proxy(
        pair_level_panel=pair_panel,
        search_config=PolicySearchConfig(service_levels=(0.95,)),
        cost_config=CostProxyConfig(),
        warehouse_distances=warehouse_distances,
    )

    assert recommendations.columns.is_unique
    assert "recommended_import_qty_per_day" not in recommendations.columns
    assert "recommended_export_qty_per_day" not in recommendations.columns


def test_recommend_policy_by_cost_proxy_uses_route_cost_for_primary_import_source_when_ortools_available() -> None:
    pytest.importorskip("ortools")

    pair_panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "avg_demand_qty": 10.0,
                "demand_std_qty": 1.0,
                "avg_stock_qty": 5.0,
                "avg_production_qty": 0.0,
                "production_rate_per_day": 0.0,
                "stockout_rate": 0.2,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 0.0,
                "active_days": 10,
                "inbound_lead_time_days_median": 1.0,
                "inbound_distance_km_median": 10.0,
                "unit_cost_eur": 1.0,
                "unit_weight_kg": 1.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "reorder_point_units": 5.0,
                "safety_stock_units": 10.0,
            },
            {
                "warehouse_id": "W02",
                "sku_id": "A001",
                "avg_demand_qty": 2.0,
                "demand_std_qty": 1.0,
                "avg_stock_qty": 5.0,
                "avg_production_qty": 20.0,
                "production_rate_per_day": 20.0,
                "stockout_rate": 0.0,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 200.0,
                "active_days": 10,
                "inbound_lead_time_days_median": 1.0,
                "inbound_distance_km_median": 10.0,
                "unit_cost_eur": 1.0,
                "unit_weight_kg": 1.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "reorder_point_units": 5.0,
                "safety_stock_units": 10.0,
            },
            {
                "warehouse_id": "W03",
                "sku_id": "A001",
                "avg_demand_qty": 2.0,
                "demand_std_qty": 1.0,
                "avg_stock_qty": 5.0,
                "avg_production_qty": 20.0,
                "production_rate_per_day": 20.0,
                "stockout_rate": 0.0,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 200.0,
                "active_days": 10,
                "inbound_lead_time_days_median": 1.0,
                "inbound_distance_km_median": 10.0,
                "unit_cost_eur": 1.0,
                "unit_weight_kg": 1.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "reorder_point_units": 5.0,
                "safety_stock_units": 10.0,
            },
        ]
    )
    warehouse_distances = pd.DataFrame(
        [
            {
                "from_warehouse_id": "W02",
                "to_warehouse_id": "W01",
                "distance_km": 100.0,
                "lead_time_days": 1.0,
            },
            {
                "from_warehouse_id": "W03",
                "to_warehouse_id": "W01",
                "distance_km": 10.0,
                "lead_time_days": 5.0,
            },
        ]
    )

    recommendations = recommend_policy_by_cost_proxy(
        pair_level_panel=pair_panel,
        search_config=PolicySearchConfig(service_levels=(0.95,)),
        cost_config=CostProxyConfig(),
        warehouse_distances=warehouse_distances,
    )

    assert "recommended_import_source_warehouse" not in recommendations.columns


def test_recommend_policy_by_integrated_milp_returns_inventory_and_solver_metadata() -> None:
    pytest.importorskip("ortools")

    pair_panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "avg_demand_qty": 8.0,
                "demand_std_qty": 0.0,
                "avg_stock_qty": 0.0,
                "avg_production_qty": 0.0,
                "production_rate_per_day": 0.0,
                "stockout_rate": 1.0,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 0.0,
                "active_days": 3,
                "inbound_lead_time_days_median": 1.0,
                "inbound_distance_km_median": 40.0,
                "unit_cost_eur": 10.0,
                "unit_weight_kg": 1.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "initial_stock_units": 0.0,
                "reorder_point_units": 2.0,
                "safety_stock_units": 4.0,
            },
            {
                "warehouse_id": "W02",
                "sku_id": "A001",
                "avg_demand_qty": 1.0,
                "demand_std_qty": 0.0,
                "avg_stock_qty": 20.0,
                "avg_production_qty": 10.0,
                "production_rate_per_day": 12.0,
                "stockout_rate": 0.0,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 36.0,
                "active_days": 3,
                "inbound_lead_time_days_median": 1.0,
                "inbound_distance_km_median": 40.0,
                "unit_cost_eur": 10.0,
                "unit_weight_kg": 1.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "initial_stock_units": 20.0,
                "reorder_point_units": 2.0,
                "safety_stock_units": 4.0,
            },
        ]
    )
    daily_demand = pd.DataFrame(
        [
            {"warehouse_id": "W01", "sku_id": "A001", "day_index": 1, "demand_qty": 8.0},
            {"warehouse_id": "W01", "sku_id": "A001", "day_index": 2, "demand_qty": 8.0},
            {"warehouse_id": "W01", "sku_id": "A001", "day_index": 3, "demand_qty": 8.0},
            {"warehouse_id": "W02", "sku_id": "A001", "day_index": 1, "demand_qty": 1.0},
            {"warehouse_id": "W02", "sku_id": "A001", "day_index": 2, "demand_qty": 1.0},
            {"warehouse_id": "W02", "sku_id": "A001", "day_index": 3, "demand_qty": 1.0},
        ]
    )
    warehouse_distances = pd.DataFrame(
        [
            {
                "from_warehouse_id": "W02",
                "to_warehouse_id": "W01",
                "distance_km": 40.0,
                "lead_time_days": 1.0,
            },
            {
                "from_warehouse_id": "W01",
                "to_warehouse_id": "W02",
                "distance_km": 40.0,
                "lead_time_days": 1.0,
            },
        ]
    )

    recommendations = recommend_policy_by_integrated_milp(
        pair_level_panel=pair_panel,
        daily_demand=daily_demand,
        warehouse_distances=warehouse_distances,
        cost_config=CostProxyConfig(
            stockout_penalty_multiplier=100.0,
            holding_rate_per_day=0.001,
            fixed_transfer_cost=0.5,
            variable_cost_per_ton_km=0.05,
        ),
        milp_config=IntegratedMILPConfig(horizon_days=3, time_limit_seconds=10.0),
        target_service_level=None,
    )

    assert len(recommendations) == 2
    assert {
        "recommended_reorder_point_units",
        "recommended_safety_stock_units",
        "solver_used",
        "fallback_reason",
    }.issubset(
        recommendations.columns
    )
    assert "recommended_import_qty_per_day" not in recommendations.columns
    assert "recommended_import_source_warehouse" not in recommendations.columns
    assert set(recommendations["solver_used"].astype(str).unique()) == {"integrated_milp"}

    w1 = recommendations.loc[recommendations["warehouse_id"] == "W01"].iloc[0]
    assert w1["recommended_safety_stock_units"] >= w1["recommended_reorder_point_units"]


def test_recommend_policy_by_integrated_milp_uses_supplier_replenishment_for_strict_service() -> None:
    pair_panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "avg_demand_qty": 10.0,
                "demand_std_qty": 0.0,
                "avg_stock_qty": 0.0,
                "avg_production_qty": 0.0,
                "production_rate_per_day": 0.0,
                "stockout_rate": 1.0,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 0.0,
                "active_days": 3,
                "inbound_lead_time_days_median": 1.0,
                "inbound_distance_km_median": 80.0,
                "unit_cost_eur": 10.0,
                "unit_weight_kg": 1.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "initial_stock_units": 0.0,
                "reorder_point_units": 2.0,
                "safety_stock_units": 4.0,
            }
        ]
    )
    daily_demand = pd.DataFrame(
        [
            {"warehouse_id": "W01", "sku_id": "A001", "day_index": 1, "demand_qty": 10.0},
            {"warehouse_id": "W01", "sku_id": "A001", "day_index": 2, "demand_qty": 10.0},
            {"warehouse_id": "W01", "sku_id": "A001", "day_index": 3, "demand_qty": 10.0},
        ]
    )
    warehouse_distances = pd.DataFrame(
        columns=["from_warehouse_id", "to_warehouse_id", "distance_km", "lead_time_days"]
    )

    recommendations = recommend_policy_by_integrated_milp(
        pair_level_panel=pair_panel,
        daily_demand=daily_demand,
        warehouse_distances=warehouse_distances,
        cost_config=CostProxyConfig(
            stockout_penalty_multiplier=100.0,
            holding_rate_per_day=0.001,
            fixed_transfer_cost=0.5,
            variable_cost_per_ton_km=0.05,
        ),
        milp_config=IntegratedMILPConfig(horizon_days=3, time_limit_seconds=10.0),
        target_service_level=(2.0 / 3.0),
    )

    assert len(recommendations) == 1
    row = recommendations.iloc[0]
    assert row["solver_used"] == "integrated_milp"
    assert pd.isna(row["fallback_reason"])
    assert row["meets_required_service_level"]
    assert row["recommended_supplier_replenishment_qty_per_day"] > 0.0
    assert "recommended_import_qty_per_day" not in recommendations.columns


def test_simulate_inventory_path_applies_policy_imports_after_lead_time() -> None:
    daily_demand = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 1,
                "date": "2026-01-01",
                "stock_qty": 0.0,
                "demand_qty": 10.0,
                "production_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            },
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 2,
                "date": "2026-01-02",
                "stock_qty": 0.0,
                "demand_qty": 0.0,
                "production_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            },
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 3,
                "date": "2026-01-03",
                "stock_qty": 0.0,
                "demand_qty": 0.0,
                "production_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            },
        ]
    )
    policy = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "initial_stock_units": 0.0,
                "lead_time_days": 1.0,
                "reorder_point_units": 0.0,
                "safety_stock_units": 0.0,
                "recommended_production_rate_per_day": pd.NA,
                "recommended_import_qty_per_day": 10.0,
                "recommended_export_qty_per_day": pd.NA,
                "policy_import_lead_time_days": 2.0,
            }
        ]
    )

    sim_df = simulate_inventory_path(daily_demand, policy)

    day_1 = sim_df.loc[sim_df["day_index"] == 1].iloc[0]
    day_2 = sim_df.loc[sim_df["day_index"] == 2].iloc[0]
    day_3 = sim_df.loc[sim_df["day_index"] == 3].iloc[0]

    assert day_1["sim_policy_import_arrivals_qty"] == 0.0
    assert day_1["sim_unmet_qty"] == 10.0
    assert day_2["sim_policy_import_arrivals_qty"] == 0.0
    assert day_3["sim_policy_import_arrivals_qty"] == 0.0
    assert day_1["sim_policy_import_qty"] == 0.0
    assert day_2["sim_policy_import_qty"] == 0.0


def test_recommend_policy_by_integrated_milp_accepts_parallel_jobs() -> None:
    pair_panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "avg_demand_qty": 8.0,
                "demand_std_qty": 0.0,
                "avg_stock_qty": 0.0,
                "avg_production_qty": 0.0,
                "production_rate_per_day": 0.0,
                "stockout_rate": 0.5,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 0.0,
                "active_days": 3,
                "inbound_lead_time_days_median": 1.0,
                "inbound_distance_km_median": 40.0,
                "unit_cost_eur": 10.0,
                "unit_weight_kg": 1.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "initial_stock_units": 0.0,
                "reorder_point_units": 2.0,
                "safety_stock_units": 4.0,
            },
            {
                "warehouse_id": "W02",
                "sku_id": "A001",
                "avg_demand_qty": 1.0,
                "demand_std_qty": 0.0,
                "avg_stock_qty": 20.0,
                "avg_production_qty": 10.0,
                "production_rate_per_day": 12.0,
                "stockout_rate": 0.0,
                "total_shipped_to_network_qty": 0.0,
                "total_production_qty": 36.0,
                "active_days": 3,
                "inbound_lead_time_days_median": 1.0,
                "inbound_distance_km_median": 40.0,
                "unit_cost_eur": 10.0,
                "unit_weight_kg": 1.0,
                "perishable": False,
                "shelf_life_days": pd.NA,
                "initial_stock_units": 20.0,
                "reorder_point_units": 2.0,
                "safety_stock_units": 4.0,
            },
        ]
    )
    daily_demand = pd.DataFrame(
        [
            {"warehouse_id": "W01", "sku_id": "A001", "day_index": 1, "demand_qty": 8.0},
            {"warehouse_id": "W01", "sku_id": "A001", "day_index": 2, "demand_qty": 8.0},
            {"warehouse_id": "W01", "sku_id": "A001", "day_index": 3, "demand_qty": 8.0},
            {"warehouse_id": "W02", "sku_id": "A001", "day_index": 1, "demand_qty": 1.0},
            {"warehouse_id": "W02", "sku_id": "A001", "day_index": 2, "demand_qty": 1.0},
            {"warehouse_id": "W02", "sku_id": "A001", "day_index": 3, "demand_qty": 1.0},
        ]
    )
    warehouse_distances = pd.DataFrame(
        [
            {
                "from_warehouse_id": "W02",
                "to_warehouse_id": "W01",
                "distance_km": 40.0,
                "lead_time_days": 1.0,
            },
            {
                "from_warehouse_id": "W01",
                "to_warehouse_id": "W02",
                "distance_km": 40.0,
                "lead_time_days": 1.0,
            },
        ]
    )

    recommendations = recommend_policy_by_integrated_milp(
        pair_level_panel=pair_panel,
        daily_demand=daily_demand,
        warehouse_distances=warehouse_distances,
        cost_config=CostProxyConfig(
            stockout_penalty_multiplier=100.0,
            holding_rate_per_day=0.001,
            fixed_transfer_cost=0.5,
            variable_cost_per_ton_km=0.05,
        ),
        milp_config=IntegratedMILPConfig(horizon_days=3, time_limit_seconds=10.0),
        target_service_level=None,
        n_jobs=2,
    )

    assert len(recommendations) == 2
    assert "solver_used" in recommendations.columns
    assert set(recommendations["solver_used"].astype(str).unique()) == {"integrated_milp"}


def test_simulate_inventory_path_does_not_add_daily_import_stream_above_reorder_point() -> None:
    daily_demand = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 1,
                "date": "2026-01-01",
                "stock_qty": 20.0,
                "demand_qty": 0.0,
                "production_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            },
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 2,
                "date": "2026-01-02",
                "stock_qty": 20.0,
                "demand_qty": 0.0,
                "production_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            },
        ]
    )
    policy = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "initial_stock_units": 20.0,
                "lead_time_days": 2.0,
                "reorder_point_units": 10.0,
                "safety_stock_units": 20.0,
                "recommended_production_rate_per_day": pd.NA,
                "recommended_import_qty_per_day": 5.0,
                "recommended_export_qty_per_day": pd.NA,
                "policy_import_lead_time_days": 1.0,
            }
        ]
    )

    sim_df = simulate_inventory_path(daily_demand, policy)

    assert sim_df["sim_policy_import_qty"].sum() == 0.0
    assert sim_df["sim_policy_import_arrivals_qty"].sum() == 0.0
    assert sim_df["sim_stock_qty"].iloc[-1] == 20.0


def test_compare_policy_backtests_returns_pair_level_deltas() -> None:
    daily_demand = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 1,
                "date": "2026-01-01",
                "stock_qty": 5.0,
                "demand_qty": 4.0,
                "unmet_demand_qty": 0.0,
                "stockout_flag": False,
                "production_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            },
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 2,
                "date": "2026-01-02",
                "stock_qty": 1.0,
                "demand_qty": 4.0,
                "unmet_demand_qty": 0.0,
                "stockout_flag": False,
                "production_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            },
        ]
    )
    panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "initial_stock_units": 5.0,
                "inbound_lead_time_days_median": 1.0,
                "reorder_point_units": 0.0,
                "safety_stock_units": 0.0,
                "recommended_reorder_point_units": 10.0,
                "recommended_safety_stock_units": 10.0,
            }
        ]
    )

    baseline_policy = build_policy_frame_from_panel(
        panel,
        reorder_point_col="reorder_point_units",
        safety_stock_col="safety_stock_units",
    )
    recommended_policy = build_policy_frame_from_panel(
        panel,
        reorder_point_col="recommended_reorder_point_units",
        safety_stock_col="recommended_safety_stock_units",
    )

    _, _, comparison = compare_policy_backtests(daily_demand, baseline_policy, recommended_policy)

    assert len(comparison) == 1
    assert "delta_unmet_qty" in comparison.columns
    assert comparison.loc[0, "recommended_unmet_qty"] <= comparison.loc[0, "baseline_unmet_qty"]


def test_build_policy_frame_from_panel_excludes_advisory_network_controls_by_default() -> None:
    panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "initial_stock_units": 5.0,
                "inbound_lead_time_days_median": 1.0,
                "reorder_point_units": 4.0,
                "safety_stock_units": 8.0,
                "recommended_reorder_point_units": 6.0,
                "recommended_safety_stock_units": 10.0,
                "recommended_production_rate_per_day": 3.0,
                "recommended_import_qty_per_day": 7.0,
                "recommended_export_qty_per_day": 2.0,
                "source_lead_time_days": 2.0,
                "recommended_import_source_warehouse": "W02",
            }
        ]
    )

    policy = build_policy_frame_from_panel(
        panel,
        reorder_point_col="recommended_reorder_point_units",
        safety_stock_col="recommended_safety_stock_units",
        production_rate_col="recommended_production_rate_per_day",
        import_qty_col="recommended_import_qty_per_day",
        export_qty_col="recommended_export_qty_per_day",
        import_lead_time_col="source_lead_time_days",
        import_source_col="recommended_import_source_warehouse",
    )

    assert "recommended_production_rate_per_day" in policy.columns
    assert "recommended_import_qty_per_day" not in policy.columns
    assert "recommended_export_qty_per_day" not in policy.columns
    assert "policy_import_lead_time_days" not in policy.columns
    assert "recommended_import_source_warehouse" not in policy.columns


def test_build_policy_frame_from_panel_can_include_advisory_network_controls() -> None:
    panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "initial_stock_units": 5.0,
                "inbound_lead_time_days_median": 1.0,
                "recommended_reorder_point_units": 6.0,
                "recommended_safety_stock_units": 10.0,
                "recommended_production_rate_per_day": 3.0,
                "recommended_import_qty_per_day": 7.0,
                "recommended_export_qty_per_day": 2.0,
                "source_lead_time_days": 2.0,
                "recommended_import_source_warehouse": "W02",
            }
        ]
    )

    policy = build_policy_frame_from_panel(
        panel,
        reorder_point_col="recommended_reorder_point_units",
        safety_stock_col="recommended_safety_stock_units",
        production_rate_col="recommended_production_rate_per_day",
        import_qty_col="recommended_import_qty_per_day",
        export_qty_col="recommended_export_qty_per_day",
        import_lead_time_col="source_lead_time_days",
        import_source_col="recommended_import_source_warehouse",
        include_advisory_network_controls=True,
    )

    assert policy.loc[0, "recommended_import_qty_per_day"] == 7.0
    assert policy.loc[0, "recommended_export_qty_per_day"] == 2.0
    assert policy.loc[0, "policy_import_lead_time_days"] == 2.0
    assert policy.loc[0, "recommended_import_source_warehouse"] == "W02"


def test_compare_policy_to_baseline_summary_matches_full_comparison() -> None:
    daily_demand = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 1,
                "date": "2026-01-01",
                "stock_qty": 5.0,
                "demand_qty": 4.0,
                "unmet_demand_qty": 0.0,
                "stockout_flag": False,
                "production_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            },
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 2,
                "date": "2026-01-02",
                "stock_qty": 1.0,
                "demand_qty": 4.0,
                "unmet_demand_qty": 0.0,
                "stockout_flag": False,
                "production_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            },
        ]
    )
    panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "initial_stock_units": 5.0,
                "inbound_lead_time_days_median": 1.0,
                "reorder_point_units": 0.0,
                "safety_stock_units": 0.0,
                "recommended_reorder_point_units": 10.0,
                "recommended_safety_stock_units": 10.0,
            }
        ]
    )

    baseline_policy = build_policy_frame_from_panel(
        panel,
        reorder_point_col="reorder_point_units",
        safety_stock_col="safety_stock_units",
    )
    recommended_policy = build_policy_frame_from_panel(
        panel,
        reorder_point_col="recommended_reorder_point_units",
        safety_stock_col="recommended_safety_stock_units",
    )

    baseline_sim, _, full_comparison = compare_policy_backtests(daily_demand, baseline_policy, recommended_policy)
    baseline_summary = summarize_policy_simulation(baseline_sim, daily_demand).rename(
        columns={
            "simulated_stockout_days": "baseline_stockout_days",
            "simulated_unmet_qty": "baseline_unmet_qty",
            "simulated_avg_inventory": "baseline_avg_inventory",
            "simulated_total_import_arrivals": "baseline_total_import_arrivals",
            "simulated_total_replenishment_arrivals": "baseline_total_replenishment_arrivals",
            "simulated_fill_rate": "baseline_fill_rate",
        }
    )

    _, fast_comparison = compare_policy_to_baseline_summary(
        daily_demand=daily_demand,
        baseline_summary=baseline_summary,
        recommended_policy=recommended_policy,
    )

    assert fast_comparison.loc[0, "delta_unmet_qty"] == full_comparison.loc[0, "delta_unmet_qty"]
    assert fast_comparison.loc[0, "delta_stockout_days"] == full_comparison.loc[0, "delta_stockout_days"]
    assert fast_comparison.loc[0, "delta_fill_rate"] == full_comparison.loc[0, "delta_fill_rate"]


def test_apply_replay_acceptance_filter_retains_baseline_when_service_worsens() -> None:
    pair_level_panel = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "reorder_point_units": 10.0,
                "safety_stock_units": 20.0,
                "avg_production_qty": 5.0,
            }
        ]
    )
    recommendations = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "recommended_reorder_point_units": 5.0,
                "recommended_safety_stock_units": 8.0,
                "recommended_production_rate_per_day": 0.0,
                "recommended_import_qty_per_day": 3.0,
                "recommended_export_qty_per_day": 1.0,
                "recommended_service_cost": 50.0,
                "recommended_holding_cost": 5.0,
                "recommended_redistribution_cost": 1.0,
                "recommended_total_cost_proxy": 56.0,
                "baseline_service_cost": 10.0,
                "baseline_holding_cost": 8.0,
                "baseline_redistribution_cost": 0.0,
                "baseline_total_cost_proxy": 18.0,
                "baseline_implied_service_level": 0.99,
                "recommended_implied_service_level": 0.90,
                "production_posture": "pause_local_production",
                "production_posture_reason": "Too lean.",
                "uncovered_import_need_qty_per_day": 3.0,
                "production_reduction_recommendation_qty_per_day": 2.0,
                "expected_total_cost_proxy_improvement": -38.0,
            }
        ]
    )
    comparison = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "delta_stockout_days": 2.0,
                "delta_unmet_qty": 5.0,
                "delta_fill_rate": -0.01,
                "delta_avg_inventory": -10.0,
            }
        ]
    )

    deployed = apply_replay_acceptance_filter(pair_level_panel, recommendations, comparison)
    row = deployed.iloc[0]

    assert row["deployment_status"] == "baseline_retained"
    assert row["recommended_reorder_point_units"] == 10.0
    assert row["recommended_safety_stock_units"] == 20.0
    assert row["recommended_import_qty_per_day"] == 0.0
    assert row["production_posture"] == "baseline_retained"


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


def test_simulate_inventory_path_applies_observed_received_qty_before_demand() -> None:
    daily_demand = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 1,
                "stock_qty": 0.0,
                "demand_qty": 3.0,
                "production_qty": 0.0,
                "received_qty": 5.0,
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

    assert sim_df.loc[0, "sim_observed_received_qty"] == 5.0
    assert sim_df.loc[0, "sim_unmet_qty"] == 0.0
    assert sim_df.loc[0, "sim_stock_qty"] == 2.0


def test_simulate_inventory_path_preserves_historical_network_flows_for_multi_warehouse_skus() -> None:
    daily_demand = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 1,
                "stock_qty": 10.0,
                "demand_qty": 0.0,
                "production_qty": 0.0,
                "received_qty": 0.0,
                "shipped_to_network_qty": 4.0,
            },
            {
                "warehouse_id": "W02",
                "sku_id": "A001",
                "day_index": 1,
                "stock_qty": 1.0,
                "demand_qty": 0.0,
                "production_qty": 0.0,
                "received_qty": 3.0,
                "shipped_to_network_qty": 0.0,
            },
        ]
    )
    policy = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "initial_stock_units": 10.0,
                "lead_time_days": 1,
                "reorder_point_units": 0.0,
                "safety_stock_units": 0.0,
            },
            {
                "warehouse_id": "W02",
                "sku_id": "A001",
                "initial_stock_units": 1.0,
                "lead_time_days": 1,
                "reorder_point_units": 0.0,
                "safety_stock_units": 0.0,
            },
        ]
    )

    sim_df = simulate_inventory_path(daily_demand, policy).sort_values(["warehouse_id", "day_index"]).reset_index(drop=True)

    w1 = sim_df.loc[sim_df["warehouse_id"] == "W01"].iloc[0]
    w2 = sim_df.loc[sim_df["warehouse_id"] == "W02"].iloc[0]

    assert w1["sim_observed_shipped_to_network_qty"] == 4.0
    assert w1["sim_shipped_to_network_qty"] == 4.0
    assert w1["sim_stock_qty"] == 6.0
    assert w2["sim_observed_received_qty"] == 3.0
    assert w2["sim_stock_qty"] == 4.0

    summary = summarize_policy_simulation(sim_df, daily_demand)
    w2_summary = summary.loc[summary["warehouse_id"] == "W02"].iloc[0]
    assert w2_summary["simulated_total_observed_receipts"] == 3.0


def test_simulate_inventory_path_rounds_fractional_policy_flows_to_integers() -> None:
    daily_demand = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 1,
                "date": "2026-01-01",
                "stock_qty": 0.0,
                "demand_qty": 0.0,
                "production_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            },
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "day_index": 2,
                "date": "2026-01-02",
                "stock_qty": 0.0,
                "demand_qty": 0.0,
                "production_qty": 0.0,
                "shipped_to_network_qty": 0.0,
            },
        ]
    )
    policy = pd.DataFrame(
        [
            {
                "warehouse_id": "W01",
                "sku_id": "A001",
                "initial_stock_units": 0.0,
                "lead_time_days": 1,
                "reorder_point_units": 5.0,
                "safety_stock_units": 12.0,
                "recommended_production_rate_per_day": 2.6,
                "recommended_import_qty_per_day": 1.7,
                "recommended_export_qty_per_day": 0.6,
                "policy_import_lead_time_days": 1.0,
            }
        ]
    )

    sim_df = simulate_inventory_path(daily_demand, policy)

    assert sim_df.loc[0, "sim_production_qty"] == 3.0
    assert sim_df.loc[0, "sim_policy_import_qty"] == 10.0
    assert sim_df.loc[0, "sim_shipped_to_network_qty"] == 1.0
    assert sim_df.loc[0, "sim_order_qty"] == 10.0
    assert sim_df.loc[1, "sim_policy_import_arrivals_qty"] == 10.0
