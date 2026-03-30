from types import SimpleNamespace

import pandas as pd

import src.policy_adaptive as policy_adaptive_module
from src.metrics import CostProxyConfig
from src.policy_adaptive import IntegratedMILPConfig, recommend_policy_by_integrated_milp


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
    assert row["recommended_import_qty_per_day"] == 0.0


def test_solve_single_sku_integrated_policy_records_exact_strict_and_relaxed_statuses(monkeypatch) -> None:
    calls: list[float | None] = []

    def fake_integrated_milp_rows_for_sku(**kwargs):
        calls.append(kwargs["target_service_level"])
        if kwargs["target_service_level"] is not None:
            raise policy_adaptive_module.IntegratedMILPSolveError(
                sku_id="A001",
                status_name="NOT_SOLVED",
                status_code=6,
                wall_time_ms=20000,
            )
        return ([{"warehouse_id": "W01", "sku_id": "A001"}], "OPTIMAL", 1200)

    monkeypatch.setattr(
        policy_adaptive_module,
        "_integrated_milp_rows_for_sku",
        fake_integrated_milp_rows_for_sku,
    )

    result = policy_adaptive_module._solve_single_sku_integrated_policy(
        sku_panel=pd.DataFrame([{"warehouse_id": "W01", "sku_id": "A001"}]),
        sku_demand=pd.DataFrame([{"warehouse_id": "W01", "sku_id": "A001", "day_index": 1, "demand_qty": 1.0}]),
        route_df=pd.DataFrame(),
        warehouse_distances=pd.DataFrame(),
        cost_config=CostProxyConfig(),
        milp_config=IntegratedMILPConfig(),
        target_service_level=0.98,
        pywraplp=SimpleNamespace(Solver=SimpleNamespace()),
    )

    assert calls == [0.98, None]
    row = result.iloc[0]
    assert row["solver_used"] == "integrated_milp"
    assert row["solver_status"] == "OPTIMAL"
    assert row["strict_solver_status"] == "NOT_SOLVED"
    assert row["relaxed_solver_status"] == "OPTIMAL"
    assert row["strict_solver_wall_time_ms"] == 20000
    assert row["relaxed_solver_wall_time_ms"] == 1200
    assert row["fallback_reason"] == "strict_service_level_status=NOT_SOLVED_relaxed_to_objective_penalty_only"
