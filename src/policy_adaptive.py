from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.metrics import CostProxyConfig, pair_policy_cost_components


SERVICE_LEVEL_TO_Z = {
    0.90: 1.28,
    0.95: 1.64,
    0.975: 1.96,
    0.99: 2.33,
}


@dataclass(frozen=True)
class PolicySearchConfig:
    service_levels: tuple[float, ...] = (0.90, 0.95, 0.975, 0.99)
    restore_gap_days: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0)
    minimum_reorder_point_units: int = 1
    minimum_safety_stock_units: int = 1


def recommend_policy(
    demand_features: pd.DataFrame,
    lead_times: pd.DataFrame,
    service_level: float = 0.95,
) -> pd.DataFrame:
    """Compute a simple adaptive policy based on demand and lead time."""
    z_score = SERVICE_LEVEL_TO_Z.get(service_level, 1.64)

    lead_time_lookup = (
        lead_times.groupby("to_warehouse_id", dropna=False)["lead_time_days"]
        .median()
        .rename("lead_time_days")
        .reset_index()
        .rename(columns={"to_warehouse_id": "warehouse_id"})
    )

    policy = demand_features.merge(lead_time_lookup, on="warehouse_id", how="left")
    policy["lead_time_days"] = policy["lead_time_days"].fillna(1).clip(lower=1)
    policy["avg_demand_qty"] = policy["avg_demand_qty"].fillna(0)
    policy["demand_std_qty"] = policy["demand_std_qty"].fillna(0)

    policy["recommended_safety_stock_units"] = np.ceil(
        z_score * policy["demand_std_qty"] * np.sqrt(policy["lead_time_days"])
    )
    policy["recommended_reorder_point_units"] = np.ceil(
        policy["avg_demand_qty"] * policy["lead_time_days"] + policy["recommended_safety_stock_units"]
    )

    return policy[
        [
            "warehouse_id",
            "sku_id",
            "lead_time_days",
            "recommended_safety_stock_units",
            "recommended_reorder_point_units",
        ]
    ].copy()


def _build_candidate_policy(
    pair_row: pd.Series,
    service_level: float,
    restore_gap_days: float,
    search_config: PolicySearchConfig,
) -> dict[str, float]:
    avg_demand_qty = max(float(pair_row.get("avg_demand_qty", 0.0) or 0.0), 0.0)
    demand_std_qty = max(float(pair_row.get("demand_std_qty", 0.0) or 0.0), 0.0)
    lead_time_days = max(float(pair_row.get("inbound_lead_time_days_median", 1.0) or 1.0), 1.0)

    z_score = SERVICE_LEVEL_TO_Z.get(service_level, 1.64)
    reorder_point_units = np.ceil(
        avg_demand_qty * lead_time_days + z_score * demand_std_qty * np.sqrt(lead_time_days)
    )
    reorder_point_units = max(reorder_point_units, search_config.minimum_reorder_point_units)

    safety_stock_units = np.ceil(reorder_point_units + avg_demand_qty * restore_gap_days)
    safety_stock_units = max(safety_stock_units, reorder_point_units, search_config.minimum_safety_stock_units)

    shelf_life_days = pair_row.get("shelf_life_days")
    is_perishable = bool(pair_row.get("perishable", False))
    if is_perishable and pd.notna(shelf_life_days) and float(shelf_life_days) > 0 and avg_demand_qty > 0:
        perishable_cap = np.ceil(avg_demand_qty * float(shelf_life_days))
        safety_stock_units = min(safety_stock_units, max(perishable_cap, reorder_point_units))

    return {
        "candidate_service_level": float(service_level),
        "candidate_restore_gap_days": float(restore_gap_days),
        "recommended_reorder_point_units": float(reorder_point_units),
        "recommended_safety_stock_units": float(safety_stock_units),
    }


def recommend_policy_by_cost_proxy(
    pair_level_panel: pd.DataFrame,
    search_config: PolicySearchConfig | None = None,
    cost_config: CostProxyConfig | None = None,
) -> pd.DataFrame:
    """
    Search candidate trigger-to-target inventory policies and keep the one that minimizes
    the hybrid total-cost proxy.
    """
    if search_config is None:
        search_config = PolicySearchConfig()
    if cost_config is None:
        cost_config = CostProxyConfig()

    recommendations: list[dict[str, float | str]] = []

    for _, pair_row in pair_level_panel.iterrows():
        baseline_costs = pair_policy_cost_components(
            pair_row=pair_row,
            reorder_point_units=float(pair_row.get("reorder_point_units", 0.0) or 0.0),
            safety_stock_units=float(pair_row.get("safety_stock_units", 0.0) or 0.0),
            config=cost_config,
        )

        candidates = [
            {
                "candidate_service_level": np.nan,
                "candidate_restore_gap_days": np.nan,
                "recommended_reorder_point_units": float(pair_row.get("reorder_point_units", 0.0) or 0.0),
                "recommended_safety_stock_units": float(pair_row.get("safety_stock_units", 0.0) or 0.0),
            }
        ]

        for service_level in search_config.service_levels:
            for restore_gap_days in search_config.restore_gap_days:
                candidates.append(
                    _build_candidate_policy(
                        pair_row=pair_row,
                        service_level=service_level,
                        restore_gap_days=restore_gap_days,
                        search_config=search_config,
                    )
                )

        candidate_df = pd.DataFrame(candidates).drop_duplicates(
            subset=["recommended_reorder_point_units", "recommended_safety_stock_units"]
        )

        scored_candidates: list[dict[str, float | str]] = []
        for candidate in candidate_df.to_dict("records"):
            cost_breakdown = pair_policy_cost_components(
                pair_row=pair_row,
                reorder_point_units=float(candidate["recommended_reorder_point_units"]),
                safety_stock_units=float(candidate["recommended_safety_stock_units"]),
                config=cost_config,
            )
            scored_candidates.append({**candidate, **cost_breakdown})

        best_candidate = min(scored_candidates, key=lambda item: item["total_cost_proxy"])

        recommendations.append(
            {
                "warehouse_id": pair_row["warehouse_id"],
                "sku_id": pair_row["sku_id"],
                "baseline_reorder_point_units": float(pair_row.get("reorder_point_units", 0.0) or 0.0),
                "baseline_safety_stock_units": float(pair_row.get("safety_stock_units", 0.0) or 0.0),
                "recommended_reorder_point_units": float(best_candidate["recommended_reorder_point_units"]),
                "recommended_safety_stock_units": float(best_candidate["recommended_safety_stock_units"]),
                "selected_service_level": best_candidate["candidate_service_level"],
                "selected_restore_gap_days": best_candidate["candidate_restore_gap_days"],
                "baseline_service_cost": float(baseline_costs["service_cost"]),
                "baseline_holding_cost": float(baseline_costs["holding_cost"]),
                "baseline_perishability_risk_cost": float(baseline_costs["perishability_risk_cost"]),
                "baseline_redistribution_cost": float(baseline_costs["redistribution_cost"]),
                "baseline_warehouse_isolation_factor": float(baseline_costs["warehouse_isolation_factor"]),
                "baseline_total_cost_proxy": float(baseline_costs["total_cost_proxy"]),
                "recommended_total_cost_proxy": float(best_candidate["total_cost_proxy"]),
                "expected_total_cost_proxy_improvement": float(
                    baseline_costs["total_cost_proxy"] - best_candidate["total_cost_proxy"]
                ),
                "recommended_service_cost": float(best_candidate["service_cost"]),
                "recommended_holding_cost": float(best_candidate["holding_cost"]),
                "recommended_perishability_risk_cost": float(best_candidate["perishability_risk_cost"]),
                "recommended_redistribution_cost": float(best_candidate["redistribution_cost"]),
                "recommended_warehouse_isolation_factor": float(best_candidate["warehouse_isolation_factor"]),
            }
        )

    return pd.DataFrame(recommendations)
