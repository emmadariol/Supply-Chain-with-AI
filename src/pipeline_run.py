from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.backtest import (
    apply_replay_acceptance_filter,
    build_policy_frame_from_panel,
    compare_policy_to_baseline_summary,
    simulate_inventory_path,
    summarize_policy_simulation,
)
from src.data_loading import load_parquet_dataset
from src.metrics import CostProxyConfig
from src.policy_adaptive import IntegratedMILPConfig, recommend_policy_by_integrated_milp
from src.preprocessing import (
    build_pair_level_panel,
    clean_daily_demand,
    normalize_policy_config,
    write_local_preprocessing_outputs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables"


@dataclass(frozen=True)
class PipelineRunConfig:
    target_service_level: float | None = 0.95
    stockout_penalty_multiplier: float = 50.0
    holding_rate_per_day: float = 0.02
    fixed_transfer_cost: float = 0.2
    variable_cost_per_ton_km: float = 0.1
    minimum_transfer_qty: float = 1.0
    isolation_penalty_weight: float = 0.1
    lead_time_normalizer_days: float = 3.0
    distance_normalizer_km: float = 400.0
    milp_horizon_days: int = 62
    milp_time_limit_seconds: float = 60.0
    milp_relative_gap: float = 0.01
    n_jobs: int = 1
    run_full_network: bool = True
    max_sample_skus: int = 5
    force_rebuild_clean_artifacts: bool = False


_RUN_START = perf_counter()


def _elapsed_seconds() -> float:
    return perf_counter() - _RUN_START


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[pipeline {timestamp} +{_elapsed_seconds():.1f}s] {message}", flush=True)


def _build_baseline_summary(
    pair_panel: pd.DataFrame,
    daily_demand_clean: pd.DataFrame,
    *,
    n_jobs: int,
) -> pd.DataFrame:
    baseline_policy = build_policy_frame_from_panel(
        pair_panel,
        reorder_point_col="reorder_point_units",
        safety_stock_col="safety_stock_units",
    )
    baseline_sim = simulate_inventory_path(
        daily_demand_clean,
        baseline_policy,
        n_jobs=n_jobs,
    )
    return summarize_policy_simulation(baseline_sim, daily_demand_clean).rename(
        columns={
            "simulated_stockout_days": "baseline_stockout_days",
            "simulated_unmet_qty": "baseline_unmet_qty",
            "simulated_avg_inventory": "baseline_avg_inventory",
            "simulated_total_import_arrivals": "baseline_total_import_arrivals",
            "simulated_total_observed_receipts": "baseline_total_observed_receipts",
            "simulated_total_network_shipments": "baseline_total_network_shipments",
            "simulated_total_replenishment_arrivals": "baseline_total_replenishment_arrivals",
            "simulated_fill_rate": "baseline_fill_rate",
        }
    )


def _select_execution_scope(
    pair_panel: pd.DataFrame,
    daily_demand_clean: pd.DataFrame,
    *,
    run_full_network: bool,
    max_sample_skus: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if run_full_network:
        return pair_panel, daily_demand_clean

    sample_size = max(int(max_sample_skus), 1)
    top_skus = (
        pair_panel.groupby("sku_id", dropna=False)["total_demand_qty"]
        .sum()
        .sort_values(ascending=False)
        .head(sample_size)
        .index.astype(str)
        .tolist()
    )
    filtered_panel = pair_panel.loc[pair_panel["sku_id"].astype(str).isin(top_skus)].copy()
    filtered_daily = daily_demand_clean.loc[daily_demand_clean["sku_id"].astype(str).isin(top_skus)].copy()
    return filtered_panel, filtered_daily


def _load_or_build_modeling_tables(
    *,
    output_dir: Path,
    force_rebuild: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily_path = output_dir / "daily_demand_clean.parquet"
    pair_path = output_dir / "pair_level_panel.parquet"

    warehouse_distances = load_parquet_dataset("warehouse_distances")

    if (not force_rebuild) and daily_path.exists() and pair_path.exists():
        _log("Using existing clean artifacts")
        daily_demand_clean = pd.read_parquet(daily_path)
        pair_panel = pd.read_parquet(pair_path)
        _log(
            f"Loaded clean artifacts: daily_demand_clean={len(daily_demand_clean)}, "
            f"pair_level_panel={len(pair_panel)}"
        )
        return daily_demand_clean, pair_panel, warehouse_distances

    _log("Clean artifacts not found or rebuild forced; loading raw datasets")
    raw_demand = load_parquet_dataset("daily_demand")
    config_raw = load_parquet_dataset("warehouse_product_config")
    products = load_parquet_dataset("products")
    warehouses = load_parquet_dataset("warehouses")
    _log(
        "Loaded datasets: "
        f"daily_demand={len(raw_demand)}, "
        f"warehouse_distances={len(warehouse_distances)}, "
        f"warehouse_product_config={len(config_raw)}, "
        f"products={len(products)}, warehouses={len(warehouses)}"
    )

    _log("Running preprocessing")
    daily_demand_clean = clean_daily_demand(raw_demand)
    normalized_config = normalize_policy_config(
        config_raw,
        horizon_end_day=int(pd.to_numeric(raw_demand["day_index"], errors="coerce").dropna().max()),
    )
    pair_panel = build_pair_level_panel(
        daily_demand_clean=daily_demand_clean,
        config_df=normalized_config,
        products_df=products,
        warehouses_df=warehouses,
        warehouse_distances=warehouse_distances,
    )
    _log(
        f"Built modeling tables: daily_demand_clean={len(daily_demand_clean)}, "
        f"pair_level_panel={len(pair_panel)}"
    )
    return daily_demand_clean, pair_panel, warehouse_distances


def run_pipeline(config: PipelineRunConfig, *, output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Path]:
    _log(f"Starting pipeline. Output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    daily_demand_clean, pair_panel, warehouse_distances = _load_or_build_modeling_tables(
        output_dir=output_dir,
        force_rebuild=bool(config.force_rebuild_clean_artifacts),
    )

    pair_panel, daily_demand_clean = _select_execution_scope(
        pair_panel,
        daily_demand_clean,
        run_full_network=bool(config.run_full_network),
        max_sample_skus=int(config.max_sample_skus),
    )
    if config.run_full_network:
        _log(
            f"Execution scope: full network, pair_rows={len(pair_panel)}, "
            f"daily_rows={len(daily_demand_clean)}"
        )
    else:
        _log(
            f"Execution scope: sample network, max_sample_skus={config.max_sample_skus}, "
            f"filtered_pair_rows={len(pair_panel)}, filtered_daily_rows={len(daily_demand_clean)}"
        )

    daily_path = output_dir / "daily_demand_clean.parquet"
    pair_path = output_dir / "pair_level_panel.parquet"
    if (
        bool(config.force_rebuild_clean_artifacts)
        or not daily_path.exists()
        or not pair_path.exists()
        or not config.run_full_network
    ):
        _log("Writing preprocessing artifacts")
        written_outputs = write_local_preprocessing_outputs(
            daily_demand_clean=daily_demand_clean,
            pair_panel=pair_panel,
            output_dir=output_dir,
        )
        _log("Preprocessing artifacts written")
    else:
        written_outputs = {
            "daily_demand_clean": daily_path,
            "pair_level_panel": pair_path,
        }
        _log("Keeping existing preprocessing artifacts")

    _log("Building baseline replay summary")
    baseline_summary = _build_baseline_summary(
        pair_panel=pair_panel,
        daily_demand_clean=daily_demand_clean,
        n_jobs=config.n_jobs,
    )
    _log(f"Baseline summary ready: rows={len(baseline_summary)}")

    cost_config = CostProxyConfig(
        stockout_penalty_multiplier=float(config.stockout_penalty_multiplier),
        holding_rate_per_day=float(config.holding_rate_per_day),
        fixed_transfer_cost=float(config.fixed_transfer_cost),
        variable_cost_per_ton_km=float(config.variable_cost_per_ton_km),
        minimum_transfer_qty=float(config.minimum_transfer_qty),
        isolation_penalty_weight=float(config.isolation_penalty_weight),
        lead_time_normalizer_days=float(config.lead_time_normalizer_days),
        distance_normalizer_km=float(config.distance_normalizer_km),
    )
    milp_config = IntegratedMILPConfig(
        horizon_days=int(config.milp_horizon_days),
        time_limit_seconds=float(config.milp_time_limit_seconds),
        mip_relative_gap=float(config.milp_relative_gap),
    )

    _log("Running integrated MILP recommendations")
    recommendations = recommend_policy_by_integrated_milp(
        pair_level_panel=pair_panel,
        daily_demand=daily_demand_clean,
        warehouse_distances=warehouse_distances,
        cost_config=cost_config,
        milp_config=milp_config,
        target_service_level=config.target_service_level,
        n_jobs=config.n_jobs,
    )
    _log(f"Integrated MILP recommendations ready: rows={len(recommendations)}")

    _log("Running raw replay comparison")
    raw_panel = pair_panel.merge(recommendations, on=["warehouse_id", "sku_id"], how="left")
    raw_policy = build_policy_frame_from_panel(
        raw_panel,
        reorder_point_col="recommended_reorder_point_units",
        safety_stock_col="recommended_safety_stock_units",
        production_rate_col="recommended_production_rate_per_day",
    )
    _, raw_comparison = compare_policy_to_baseline_summary(
        daily_demand=daily_demand_clean,
        baseline_summary=baseline_summary,
        recommended_policy=raw_policy,
        n_jobs=config.n_jobs,
    )
    _log(f"Raw replay comparison ready: rows={len(raw_comparison)}")

    _log("Applying deployment acceptance filter")
    deployed_recommendations = apply_replay_acceptance_filter(
        pair_level_panel=pair_panel,
        recommendations=recommendations,
        comparison=raw_comparison,
    )
    _log(f"Deployed recommendations ready: rows={len(deployed_recommendations)}")

    _log("Running deployed replay comparison")
    deployed_panel = pair_panel.merge(deployed_recommendations, on=["warehouse_id", "sku_id"], how="left")
    deployed_policy = build_policy_frame_from_panel(
        deployed_panel,
        reorder_point_col="recommended_reorder_point_units",
        safety_stock_col="recommended_safety_stock_units",
        production_rate_col="recommended_production_rate_per_day",
    )
    _, deployed_comparison = compare_policy_to_baseline_summary(
        daily_demand=daily_demand_clean,
        baseline_summary=baseline_summary,
        recommended_policy=deployed_policy,
        n_jobs=config.n_jobs,
    )
    _log(f"Deployed replay comparison ready: rows={len(deployed_comparison)}")

    raw_recommendations_path = output_dir / "integrated_milp_recommendations.parquet"
    deployed_recommendations_path = output_dir / "integrated_milp_deployed_recommendations.parquet"
    raw_comparison_path = output_dir / "integrated_milp_raw_backtest_comparison.parquet"
    deployed_comparison_path = output_dir / "integrated_milp_backtest_comparison.parquet"
    baseline_summary_path = output_dir / "integrated_milp_baseline_summary.parquet"
    selected_config_path = output_dir / "integrated_milp_selected_config.json"

    _log("Writing final artifacts")
    recommendations.to_parquet(raw_recommendations_path, index=False)
    deployed_recommendations.to_parquet(deployed_recommendations_path, index=False)
    raw_comparison.to_parquet(raw_comparison_path, index=False)
    deployed_comparison.to_parquet(deployed_comparison_path, index=False)
    baseline_summary.to_parquet(baseline_summary_path, index=False)

    selected_config = {
        "policy_mode": "integrated_milp_precomputed",
        "target_service_level": config.target_service_level,
        "stockout_penalty_multiplier": config.stockout_penalty_multiplier,
        "holding_rate_per_day": config.holding_rate_per_day,
        "fixed_transfer_cost": config.fixed_transfer_cost,
        "variable_cost_per_ton_km": config.variable_cost_per_ton_km,
        "minimum_transfer_qty": config.minimum_transfer_qty,
        "isolation_penalty_weight": config.isolation_penalty_weight,
        "lead_time_normalizer_days": config.lead_time_normalizer_days,
        "distance_normalizer_km": config.distance_normalizer_km,
        "milp_horizon_days": config.milp_horizon_days,
        "milp_time_limit_seconds": config.milp_time_limit_seconds,
        "milp_relative_gap": config.milp_relative_gap,
        "n_jobs": config.n_jobs,
        "run_full_network": config.run_full_network,
        "max_sample_skus": config.max_sample_skus,
    }
    selected_config_path.write_text(json.dumps(selected_config, indent=2))
    _log("Final artifacts written")

    outputs = {
        **written_outputs,
        "integrated_milp_recommendations": raw_recommendations_path,
        "integrated_milp_deployed_recommendations": deployed_recommendations_path,
        "integrated_milp_raw_backtest_comparison": raw_comparison_path,
        "integrated_milp_backtest_comparison": deployed_comparison_path,
        "integrated_milp_baseline_summary": baseline_summary_path,
        "integrated_milp_selected_config": selected_config_path,
    }
    _log("Pipeline completed successfully")
    return outputs


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full preprocessing, recommendation, replay, and artifact generation pipeline.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--target-service-level", type=float, default=0.95)
    parser.add_argument("--disable-service-constraint", action="store_true")
    parser.add_argument("--stockout-penalty-multiplier", type=float, default=50.0)
    parser.add_argument("--holding-rate-per-day", type=float, default=0.02)
    parser.add_argument("--fixed-transfer-cost", type=float, default=0.2)
    parser.add_argument("--variable-cost-per-ton-km", type=float, default=0.1)
    parser.add_argument("--minimum-transfer-qty", type=float, default=1.0)
    parser.add_argument("--isolation-penalty-weight", type=float, default=0.1)
    parser.add_argument("--lead-time-normalizer-days", type=float, default=3.0)
    parser.add_argument("--distance-normalizer-km", type=float, default=400.0)
    parser.add_argument("--milp-horizon-days", type=int, default=62)
    parser.add_argument("--milp-time-limit-seconds", type=float, default=60.0)
    parser.add_argument("--milp-relative-gap", type=float, default=0.01)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--sample-network", action="store_true")
    parser.add_argument("--max-sample-skus", type=int, default=5)
    parser.add_argument("--force-rebuild-clean-artifacts", action="store_true")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    config = PipelineRunConfig(
        target_service_level=None if args.disable_service_constraint else float(args.target_service_level),
        stockout_penalty_multiplier=float(args.stockout_penalty_multiplier),
        holding_rate_per_day=float(args.holding_rate_per_day),
        fixed_transfer_cost=float(args.fixed_transfer_cost),
        variable_cost_per_ton_km=float(args.variable_cost_per_ton_km),
        minimum_transfer_qty=float(args.minimum_transfer_qty),
        isolation_penalty_weight=float(args.isolation_penalty_weight),
        lead_time_normalizer_days=float(args.lead_time_normalizer_days),
        distance_normalizer_km=float(args.distance_normalizer_km),
        milp_horizon_days=int(args.milp_horizon_days),
        milp_time_limit_seconds=float(args.milp_time_limit_seconds),
        milp_relative_gap=float(args.milp_relative_gap),
        n_jobs=int(args.n_jobs),
        run_full_network=not bool(args.sample_network),
        max_sample_skus=int(args.max_sample_skus),
        force_rebuild_clean_artifacts=bool(args.force_rebuild_clean_artifacts),
    )

    outputs = run_pipeline(
        config=config,
        output_dir=Path(args.output_dir).expanduser().resolve(),
    )

    print("Pipeline completed.")
    print(json.dumps({key: str(path) for key, path in outputs.items()}, indent=2))
    print(json.dumps(asdict(config), indent=2))


if __name__ == "__main__":
    main()
