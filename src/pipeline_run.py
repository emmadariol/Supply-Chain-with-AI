from __future__ import annotations

import argparse
import json
import os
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
from src.warehouse_summary import build_warehouse_summary_artifacts


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables"
FULL_PREPROCESSING_SCOPE_PATH = DEFAULT_OUTPUT_DIR / "preprocessing_scope.json"


@dataclass(frozen=True)
class PipelineRunConfig:
    target_service_level: float | None = 0.97
    stockout_penalty_multiplier: float = 5.0
    holding_rate_per_day: float = 0.0005
    fixed_transfer_cost: float = 150.0
    variable_cost_per_ton_km: float = 0.5
    minimum_transfer_qty: float = 1.0
    isolation_penalty_weight: float = 0.5
    lead_time_normalizer_days: float = 3.0
    distance_normalizer_km: float = 400.0
    milp_horizon_days: int = 62
    milp_time_limit_seconds: float = 60.0
    n_jobs: int = max((os.cpu_count() or 1) - 1, 1)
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
    preprocessing_scope_path = output_dir / "preprocessing_scope.json"

    warehouse_distances = load_parquet_dataset("warehouse_distances")

    full_scope_available = False
    if preprocessing_scope_path.exists():
        try:
            preprocessing_scope = json.loads(preprocessing_scope_path.read_text())
            full_scope_available = bool(preprocessing_scope.get("run_full_network"))
        except json.JSONDecodeError:
            full_scope_available = False

    if (not force_rebuild) and daily_path.exists() and pair_path.exists() and full_scope_available:
        _log("Using existing full-network clean artifacts")
        daily_demand_clean = pd.read_parquet(daily_path)
        pair_panel = pd.read_parquet(pair_path)
        _log(
            f"Loaded clean artifacts: daily_demand_clean={len(daily_demand_clean)}, "
            f"pair_level_panel={len(pair_panel)}"
        )
        return daily_demand_clean, pair_panel, warehouse_distances

    _log("Full-network clean artifacts not found, not trusted, or rebuild forced; loading raw datasets")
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


def _write_preprocessing_scope_metadata(
    *,
    output_dir: Path,
    run_full_network: bool,
    daily_rows: int,
    pair_rows: int,
) -> Path:
    metadata_path = output_dir / "preprocessing_scope.json"
    metadata = {
        "run_full_network": bool(run_full_network),
        "daily_rows": int(daily_rows),
        "pair_rows": int(pair_rows),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return metadata_path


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
    if config.run_full_network and (
        bool(config.force_rebuild_clean_artifacts)
        or not daily_path.exists()
        or not pair_path.exists()
    ):
        _log("Writing canonical full-network preprocessing artifacts")
        written_outputs = write_local_preprocessing_outputs(
            daily_demand_clean=daily_demand_clean,
            pair_panel=pair_panel,
            output_dir=output_dir,
        )
        written_outputs["preprocessing_scope"] = _write_preprocessing_scope_metadata(
            output_dir=output_dir,
            run_full_network=True,
            daily_rows=len(daily_demand_clean),
            pair_rows=len(pair_panel),
        )
        _log("Canonical full-network preprocessing artifacts written")
    elif config.run_full_network:
        written_outputs = {
            "daily_demand_clean": daily_path,
            "pair_level_panel": pair_path,
            "preprocessing_scope": output_dir / "preprocessing_scope.json",
        }
        _log("Keeping existing canonical full-network preprocessing artifacts")
    else:
        sample_daily_path = output_dir / "daily_demand_clean_sample.parquet"
        sample_pair_path = output_dir / "pair_level_panel_sample.parquet"
        sample_scope_path = output_dir / "preprocessing_scope_sample.json"
        _log("Writing sample-scoped preprocessing artifacts without overwriting canonical full-network inputs")
        daily_demand_clean.to_parquet(sample_daily_path, index=False)
        pair_panel.to_parquet(sample_pair_path, index=False)
        sample_scope_path.write_text(
            json.dumps(
                {
                    "run_full_network": False,
                    "daily_rows": int(len(daily_demand_clean)),
                    "pair_rows": int(len(pair_panel)),
                    "max_sample_skus": int(config.max_sample_skus),
                },
                indent=2,
            )
        )
        written_outputs = {
            "daily_demand_clean": sample_daily_path,
            "pair_level_panel": sample_pair_path,
            "preprocessing_scope": sample_scope_path,
        }
        _log("Sample-scoped preprocessing artifacts written")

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

    artifact_suffix = "" if config.run_full_network else "_sample"
    raw_recommendations_path = output_dir / f"integrated_milp_recommendations{artifact_suffix}.parquet"
    deployed_recommendations_path = output_dir / f"integrated_milp_deployed_recommendations{artifact_suffix}.parquet"
    raw_comparison_path = output_dir / f"integrated_milp_raw_backtest_comparison{artifact_suffix}.parquet"
    deployed_comparison_path = output_dir / f"integrated_milp_backtest_comparison{artifact_suffix}.parquet"
    baseline_summary_path = output_dir / f"integrated_milp_baseline_summary{artifact_suffix}.parquet"
    warehouse_summary_path = output_dir / f"integrated_milp_warehouse_summary{artifact_suffix}.parquet"
    warehouse_top_pairs_path = output_dir / f"integrated_milp_warehouse_top_pairs{artifact_suffix}.parquet"
    selected_config_path = output_dir / f"integrated_milp_selected_config{artifact_suffix}.json"

    _log("Building warehouse summary artifacts")
    warehouse_summary, warehouse_top_pairs = build_warehouse_summary_artifacts(
        suggested_panel=raw_panel,
        deployed_panel=deployed_panel,
        daily_demand=daily_demand_clean,
        stockout_penalty_multiplier=float(config.stockout_penalty_multiplier),
        holding_rate_per_day=float(config.holding_rate_per_day),
        fixed_transfer_cost=float(config.fixed_transfer_cost),
        variable_cost_per_ton_km=float(config.variable_cost_per_ton_km),
        n_jobs=config.n_jobs,
    )
    _log(
        f"Warehouse summary artifacts ready: warehouses={len(warehouse_summary)}, "
        f"top_pair_rows={len(warehouse_top_pairs)}"
    )

    _log("Writing final artifacts")
    recommendations.to_parquet(raw_recommendations_path, index=False)
    deployed_recommendations.to_parquet(deployed_recommendations_path, index=False)
    raw_comparison.to_parquet(raw_comparison_path, index=False)
    deployed_comparison.to_parquet(deployed_comparison_path, index=False)
    baseline_summary.to_parquet(baseline_summary_path, index=False)
    warehouse_summary.to_parquet(warehouse_summary_path, index=False)
    warehouse_top_pairs.to_parquet(warehouse_top_pairs_path, index=False)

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
        "integrated_milp_warehouse_summary": warehouse_summary_path,
        "integrated_milp_warehouse_top_pairs": warehouse_top_pairs_path,
        "integrated_milp_selected_config": selected_config_path,
    }
    _log("Pipeline completed successfully")
    return outputs


def _build_arg_parser() -> argparse.ArgumentParser:
    default_config = PipelineRunConfig()
    parser = argparse.ArgumentParser(
        description="Run the full preprocessing, recommendation, replay, and artifact generation pipeline.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--target-service-level", type=float, default=default_config.target_service_level)
    parser.add_argument("--disable-service-constraint", action="store_true")
    parser.add_argument(
        "--stockout-penalty-multiplier",
        type=float,
        default=default_config.stockout_penalty_multiplier,
    )
    parser.add_argument(
        "--holding-rate-per-day",
        type=float,
        default=default_config.holding_rate_per_day,
    )
    parser.add_argument(
        "--fixed-transfer-cost",
        type=float,
        default=default_config.fixed_transfer_cost,
    )
    parser.add_argument(
        "--variable-cost-per-ton-km",
        type=float,
        default=default_config.variable_cost_per_ton_km,
    )
    parser.add_argument(
        "--minimum-transfer-qty",
        type=float,
        default=default_config.minimum_transfer_qty,
    )
    parser.add_argument(
        "--isolation-penalty-weight",
        type=float,
        default=default_config.isolation_penalty_weight,
    )
    parser.add_argument(
        "--lead-time-normalizer-days",
        type=float,
        default=default_config.lead_time_normalizer_days,
    )
    parser.add_argument(
        "--distance-normalizer-km",
        type=float,
        default=default_config.distance_normalizer_km,
    )
    parser.add_argument("--milp-horizon-days", type=int, default=default_config.milp_horizon_days)
    parser.add_argument(
        "--milp-time-limit-seconds",
        type=float,
        default=default_config.milp_time_limit_seconds,
    )
    parser.add_argument("--n-jobs", type=int, default=default_config.n_jobs)
    parser.add_argument("--sample-network", action="store_true")
    parser.add_argument("--max-sample-skus", type=int, default=default_config.max_sample_skus)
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
