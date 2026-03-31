from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import build_policy_frame_from_panel, simulate_inventory_path


def compute_replay_cost_components(
    sim_df: pd.DataFrame,
    *,
    unit_cost_eur: float,
    unit_weight_kg: float,
    stockout_penalty_multiplier: float,
    holding_rate_per_day: float,
    fixed_transfer_cost: float,
    variable_cost_per_ton_km: float,
    distance_km: float,
    isolation_factor: float,
) -> dict[str, float]:
    unmet_qty = float(pd.to_numeric(sim_df.get("sim_unmet_qty", 0.0), errors="coerce").fillna(0.0).sum())
    service_cost = (
        unmet_qty
        * max(float(unit_cost_eur), 0.0)
        * max(float(stockout_penalty_multiplier), 0.0)
        * max(float(isolation_factor), 1.0)
    )

    stock_units_days = float(pd.to_numeric(sim_df.get("sim_stock_qty", 0.0), errors="coerce").fillna(0.0).sum())
    holding_cost = (
        stock_units_days
        * max(float(unit_cost_eur), 0.0)
        * max(float(holding_rate_per_day), 0.0)
    )

    outbound = pd.to_numeric(sim_df.get("sim_shipped_to_network_qty", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    policy_inbound = pd.to_numeric(
        sim_df.get("sim_policy_import_arrivals_qty", 0.0),
        errors="coerce",
    ).fillna(0.0).clip(lower=0.0)
    observed_inbound = pd.to_numeric(
        sim_df.get("sim_observed_received_qty", 0.0),
        errors="coerce",
    ).fillna(0.0).clip(lower=0.0)
    inbound = policy_inbound + observed_inbound
    transfer_units = float(outbound.sum() + inbound.sum())
    transfer_events = float(outbound.gt(0.0).sum() + inbound.gt(0.0).sum())
    variable_cost = (
        transfer_units
        * max(float(unit_weight_kg), 0.0)
        / 1000.0
        * max(float(distance_km), 0.0)
        * max(float(variable_cost_per_ton_km), 0.0)
    )
    redistribution_cost = transfer_events * max(float(fixed_transfer_cost), 0.0) + variable_cost

    return {
        "service": float(service_cost),
        "holding": float(holding_cost),
        "redistribution": float(redistribution_cost),
        "total": float(service_cost + holding_cost + redistribution_cost),
    }


def build_warehouse_summary_artifacts(
    *,
    suggested_panel: pd.DataFrame,
    deployed_panel: pd.DataFrame,
    daily_demand: pd.DataFrame,
    stockout_penalty_multiplier: float,
    holding_rate_per_day: float,
    fixed_transfer_cost: float,
    variable_cost_per_ton_km: float,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline_policy = build_policy_frame_from_panel(
        suggested_panel,
        reorder_point_col="reorder_point_units",
        safety_stock_col="safety_stock_units",
        production_rate_col="production_rate_per_day",
    )
    deployed_policy = build_policy_frame_from_panel(
        deployed_panel,
        reorder_point_col="recommended_reorder_point_units",
        safety_stock_col="recommended_safety_stock_units",
        production_rate_col="recommended_production_rate_per_day",
    )

    baseline_sim = simulate_inventory_path(daily_demand, baseline_policy, n_jobs=n_jobs)
    deployed_sim = simulate_inventory_path(daily_demand, deployed_policy, n_jobs=n_jobs)

    replay_rows: list[dict[str, object]] = []
    for _, deployed_row in deployed_panel.iterrows():
        warehouse_id = str(deployed_row["warehouse_id"])
        sku_id = str(deployed_row["sku_id"])
        baseline_pair_sim = baseline_sim.loc[
            baseline_sim["warehouse_id"].astype(str).eq(warehouse_id)
            & baseline_sim["sku_id"].astype(str).eq(sku_id)
        ].copy()
        deployed_pair_sim = deployed_sim.loc[
            deployed_sim["warehouse_id"].astype(str).eq(warehouse_id)
            & deployed_sim["sku_id"].astype(str).eq(sku_id)
        ].copy()

        unit_cost = float(pd.to_numeric(pd.Series([deployed_row.get("unit_cost_eur", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
        unit_weight = float(pd.to_numeric(pd.Series([deployed_row.get("unit_weight_kg", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
        distance_km = float(pd.to_numeric(pd.Series([deployed_row.get("inbound_distance_km_median", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
        baseline_isolation = max(
            float(pd.to_numeric(pd.Series([deployed_row.get("baseline_warehouse_isolation_factor", 1.0)]), errors="coerce").fillna(1.0).iloc[0]),
            1.0,
        )
        deployment_status = str(deployed_row.get("deployment_status", "accepted"))
        deployed_isolation = (
            baseline_isolation
            if deployment_status == "baseline_retained"
            else max(
                float(pd.to_numeric(pd.Series([deployed_row.get("recommended_warehouse_isolation_factor", baseline_isolation)]), errors="coerce").fillna(baseline_isolation).iloc[0]),
                1.0,
            )
        )

        baseline_replay = compute_replay_cost_components(
            baseline_pair_sim,
            unit_cost_eur=unit_cost,
            unit_weight_kg=unit_weight,
            stockout_penalty_multiplier=stockout_penalty_multiplier,
            holding_rate_per_day=holding_rate_per_day,
            fixed_transfer_cost=fixed_transfer_cost,
            variable_cost_per_ton_km=variable_cost_per_ton_km,
            distance_km=distance_km,
            isolation_factor=baseline_isolation,
        )
        deployed_replay = compute_replay_cost_components(
            deployed_pair_sim,
            unit_cost_eur=unit_cost,
            unit_weight_kg=unit_weight,
            stockout_penalty_multiplier=stockout_penalty_multiplier,
            holding_rate_per_day=holding_rate_per_day,
            fixed_transfer_cost=fixed_transfer_cost,
            variable_cost_per_ton_km=variable_cost_per_ton_km,
            distance_km=distance_km,
            isolation_factor=deployed_isolation,
        )

        baseline_proxy_total = float(pd.to_numeric(pd.Series([deployed_row.get("baseline_total_cost_proxy", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
        recommended_proxy_total = float(pd.to_numeric(pd.Series([deployed_row.get("recommended_total_cost_proxy", baseline_proxy_total)]), errors="coerce").fillna(baseline_proxy_total).iloc[0])

        replay_rows.append(
            {
                "warehouse_id": warehouse_id,
                "sku_id": sku_id,
                "deployment_status": deployment_status,
                "baseline_replay_service_cost": baseline_replay["service"],
                "baseline_replay_holding_cost": baseline_replay["holding"],
                "baseline_replay_redistribution_cost": baseline_replay["redistribution"],
                "baseline_replay_total": baseline_replay["total"],
                "deployed_replay_service_cost": deployed_replay["service"],
                "deployed_replay_holding_cost": deployed_replay["holding"],
                "deployed_replay_redistribution_cost": deployed_replay["redistribution"],
                "deployed_replay_total": deployed_replay["total"],
                "baseline_proxy_service_cost": float(pd.to_numeric(pd.Series([deployed_row.get("baseline_service_cost", 0.0)]), errors="coerce").fillna(0.0).iloc[0]),
                "baseline_proxy_holding_cost": float(pd.to_numeric(pd.Series([deployed_row.get("baseline_holding_cost", 0.0)]), errors="coerce").fillna(0.0).iloc[0]),
                "baseline_proxy_redistribution_cost": float(pd.to_numeric(pd.Series([deployed_row.get("baseline_redistribution_cost", 0.0)]), errors="coerce").fillna(0.0).iloc[0]),
                "baseline_proxy_total": baseline_proxy_total,
                "deployed_proxy_service_cost": float(
                    pd.to_numeric(
                        pd.Series(
                            [
                                deployed_row.get("baseline_service_cost", 0.0)
                                if deployment_status == "baseline_retained"
                                else deployed_row.get("recommended_service_cost", 0.0)
                            ]
                        ),
                        errors="coerce",
                    ).fillna(0.0).iloc[0]
                ),
                "deployed_proxy_holding_cost": float(
                    pd.to_numeric(
                        pd.Series(
                            [
                                deployed_row.get("baseline_holding_cost", 0.0)
                                if deployment_status == "baseline_retained"
                                else deployed_row.get("recommended_holding_cost", 0.0)
                            ]
                        ),
                        errors="coerce",
                    ).fillna(0.0).iloc[0]
                ),
                "deployed_proxy_redistribution_cost": float(
                    pd.to_numeric(
                        pd.Series(
                            [
                                deployed_row.get("baseline_redistribution_cost", 0.0)
                                if deployment_status == "baseline_retained"
                                else deployed_row.get("recommended_redistribution_cost", 0.0)
                            ]
                        ),
                        errors="coerce",
                    ).fillna(0.0).iloc[0]
                ),
                "deployed_proxy_total": baseline_proxy_total if deployment_status == "baseline_retained" else recommended_proxy_total,
            }
        )

    pair_costs = pd.DataFrame(replay_rows)
    if pair_costs.empty:
        return pd.DataFrame(), pd.DataFrame()

    retained_mask = pair_costs["deployment_status"].astype(str).eq("baseline_retained")
    summary = (
        pair_costs.groupby("warehouse_id", dropna=False)
        .agg(
            active_pairs=("sku_id", "count"),
            retained_pairs=("deployment_status", lambda s: s.astype(str).eq("baseline_retained").sum()),
            accepted_pairs=("deployment_status", lambda s: (~s.astype(str).eq("baseline_retained")).sum()),
            baseline_replay_service_cost=("baseline_replay_service_cost", "sum"),
            baseline_replay_holding_cost=("baseline_replay_holding_cost", "sum"),
            baseline_replay_redistribution_cost=("baseline_replay_redistribution_cost", "sum"),
            baseline_replay_total=("baseline_replay_total", "sum"),
            deployed_replay_service_cost=("deployed_replay_service_cost", "sum"),
            deployed_replay_holding_cost=("deployed_replay_holding_cost", "sum"),
            deployed_replay_redistribution_cost=("deployed_replay_redistribution_cost", "sum"),
            deployed_replay_total=("deployed_replay_total", "sum"),
            baseline_proxy_service_cost=("baseline_proxy_service_cost", "sum"),
            baseline_proxy_holding_cost=("baseline_proxy_holding_cost", "sum"),
            baseline_proxy_redistribution_cost=("baseline_proxy_redistribution_cost", "sum"),
            baseline_proxy_total=("baseline_proxy_total", "sum"),
            deployed_proxy_service_cost=("deployed_proxy_service_cost", "sum"),
            deployed_proxy_holding_cost=("deployed_proxy_holding_cost", "sum"),
            deployed_proxy_redistribution_cost=("deployed_proxy_redistribution_cost", "sum"),
            deployed_proxy_total=("deployed_proxy_total", "sum"),
        )
        .reset_index()
    )
    summary["acceptance_rate"] = np.where(
        summary["active_pairs"] > 0,
        summary["accepted_pairs"] / summary["active_pairs"],
        0.0,
    )

    top_pairs = pair_costs.copy()
    top_pairs["proxy_delta"] = top_pairs["deployed_proxy_total"] - top_pairs["baseline_proxy_total"]
    top_pairs = top_pairs.sort_values(["warehouse_id", "proxy_delta"], ascending=[True, True]).reset_index(drop=True)

    return summary, top_pairs
