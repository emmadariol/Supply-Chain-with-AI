# Supply Chain 

A decision-support system for multi-warehouse inventory policy design.

## Important Before Running

- Required datasets are not included in this repository and cannot be published online.
- Before running the pipeline or app, manually place the required parquet files in the `data/` folder.
- The integrated MILP optimizer typically needs at least 20 minutes to find a good solution.
- As a consequence, full pipeline execution can take some time.

This project helps supply chain teams redesign `(warehouse, SKU)` policies using historical operational data, optimization, and replay-based validation. The system recommends how much stock to protect, when to reorder, and how much to produce locally, then shows the business impact through an interactive demo.

## The Pitch

Supply chains rarely fail because teams lack data. They fail because turning raw operational history into reliable daily decisions is slow, fragmented, and hard to validate.

This project closes that gap by combining:

- clean operational data pipelines
- optimization-driven inventory policy design
- replay-based policy validation on historical demand
- an interactive Streamlit interface for scenario exploration

The result is a system that can move from raw parquet files to actionable warehouse-SKU recommendations with clear service, inventory, and cost implications.

## What The System Delivers

For each warehouse-SKU pair, the system produces:

- recommended reorder point
- recommended safety stock
- recommended production rate

These recommendations are designed to improve service resilience while controlling inventory exposure and replenishment cost.

## How It Works

### 1. Data Preparation

The pipeline loads local parquet datasets and builds a modeling-ready view of the network:

- demand history
- stock evolution
- production
- receipts and outbound network movement
- warehouse and product attributes
- inbound distance and lead-time proxies

### 2. Policy Optimization

The optimization layer designs inventory policies using:

- demand behavior
- lead times
- distance-driven replenishment exposure
- stockout penalties
- holding cost assumptions
- local production capacity

The core optimizer is an integrated MILP that recommends reorder point, safety stock, and production policy for each pair.

### 3. Replay Validation

Recommended policies are replayed on historical daily demand to measure:

- stockout reduction
- unmet demand reduction
- fill-rate improvement
- inventory impact
- replenishment behavior

This creates a practical bridge between optimization output and operational realism.

### 4. Monte Carlo Risk Validation

The Streamlit app also includes Monte Carlo uncertainty testing for deployed pair policies.

It simulates demand paths over a planning horizon using deterministic lead time and policy-consistent inventory dynamics, then reports:

- horizon stockout risk
- expected fill rate
- expected unmet quantity
- expected total demand
- average replenishment orders
- 95% confidence intervals for the main aggregate metrics

In the Streamlit Monte Carlo section, confidence intervals are shown directly with the metric cards to make uncertainty interpretation immediate.

### 5. Deployment Filter

Only recommendations that hold up in replay are retained as deployed recommendations, creating a safer path from model output to decision support.

## Demo Experience

The Streamlit app provides:

- a saved recommendation experience backed by precomputed artifacts
- warehouse-level summary views
- pair-level policy comparison
- replay-based cost views
- Monte Carlo KPI summary with confidence intervals for deployed policies
- interactive warehouse / SKU exploration

This makes the project suitable both for technical review and for business-facing demo sessions.

## Repo Structure

```text
.
├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── docker-entrypoint.sh
├── app/
│   └── streamlit_app.py
├── data/
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_integrated_milp_policy.ipynb
│   ├── 03_backtest_and_demo.ipynb
│   ├── 04_location.ipynb
│   └── 05_optimal_distribution.ipynb
├── outputs/
│   └── tables/
├── src/
│   ├── backtest.py
│   ├── data_loading.py
│   ├── metrics.py
│   ├── policy_adaptive.py
│   ├── preprocessing.py
│   └── ...
└── tests/
```

## Main Workflow

The main project flow is:

1. Audit and prepare the data in `notebooks/01_data_audit.ipynb`
2. Generate recommendations in `notebooks/02_integrated_milp_policy.ipynb`
3. Validate and compare policies in `notebooks/03_backtest_and_demo.ipynb`
4. Explore outcomes in `app/streamlit_app.py`

## Data Inputs

Expected local datasets:

- `warehouse_product_config.parquet`
- `daily_demand.parquet`
- `warehouse_distances.parquet`
- `products.parquet`
- `warehouses.parquet`
- `inter_warehouse_shipments.parquet`

## Saved Outputs

The project can materialize reusable artifacts under `outputs/tables/`, including:

- `daily_demand_clean.parquet`
- `pair_level_panel.parquet`
- `integrated_milp_recommendations.parquet`
- `integrated_milp_deployed_recommendations.parquet`
- `integrated_milp_backtest_comparison.parquet`
- `integrated_milp_warehouse_summary.parquet`
- `integrated_milp_warehouse_top_pairs.parquet`
- `integrated_milp_selected_config.json`
- `preprocessing_scope.json`

These artifacts support fast iteration and demo-ready execution.

## Required App Artifacts

The Streamlit app and Docker entrypoint expect the following files under `outputs/tables/`:

- `daily_demand_clean.parquet`
- `pair_level_panel.parquet`
- `integrated_milp_recommendations.parquet`
- `integrated_milp_deployed_recommendations.parquet`
- `integrated_milp_backtest_comparison.parquet`
- `integrated_milp_warehouse_summary.parquet`
- `integrated_milp_warehouse_top_pairs.parquet`
- `integrated_milp_selected_config.json`
- `preprocessing_scope.json`

If one or more of these artifacts are missing, the Docker entrypoint automatically runs the full pipeline before launching Streamlit.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline_run
streamlit run app/streamlit_app.py
```

The pipeline command regenerates the clean modeling tables, integrated MILP recommendations, deployed recommendations, replay comparison tables, warehouse summary artifacts, and the saved config used by the app.
By default, it uses the current notebook `02_integrated_milp_policy.ipynb` parameter set.

Runtime note:

- Ensure datasets are manually available in `data/` before execution.
- The optimizer phase usually takes at least 20 minutes, so end-to-end pipeline runtime may be longer.

## Docker

The repository includes a Docker setup for running the Streamlit application in a reproducible containerized environment.

### Included Docker Files

- `Dockerfile`
  Builds a Python 3.11 slim image, installs system and Python dependencies, copies the project, exposes port `8501`, and launches the entrypoint script.
- `docker-compose.yml`
  Starts the application container, maps port `8501`, mounts local `data/` and `outputs/` into the container, and sets `PYTHONPATH=/app`.
- `docker-entrypoint.sh`
  Checks whether the required Streamlit artifacts are already present in `outputs/tables/`. If any are missing, it runs `python -m src.pipeline_run` before starting Streamlit.
- `.dockerignore`
  Prevents unnecessary local files and large parquet artifacts from being copied into the Docker build context.

### Docker Behavior

- The container serves the Streamlit app on port `8501`.
- Local `data/` is mounted to `/app/data` inside the container.
- Local `outputs/` is mounted to `/app/outputs` inside the container.
- This means datasets and generated artifacts remain on your machine and persist across container restarts.
- If all 9 required app artifacts already exist, Docker skips the pipeline and starts the dashboard immediately.
- If artifacts are missing, Docker runs the full optimization pipeline first. This can take 30 to 40 minutes depending on the machine and data size.

### Run With Docker Compose

```bash
docker compose up --build
```

If your environment uses the legacy Compose command, you can also run:

```bash
docker-compose up --build
```

### Docker Prerequisites

- Docker Desktop or a compatible Docker Engine installation
- Required parquet datasets placed in `data/`
- Enough time and memory for the optimization pipeline if artifacts are not already present

### Recommended Docker Usage

- If you already generated the artifacts from notebook `02` or `python -m src.pipeline_run`, Docker will launch the app quickly.
- If you want a clean enterprise demo flow, pre-generate the artifacts first, then start the container so the app opens immediately.

## Continuous Integration (CI)

The repository includes a GitHub Actions CI pipeline in `.github/workflows/ci.yml`.

On pushes and pull requests to the main branches, CI runs:

- Ruff lint checks on `src/` and `app/`
- mock data generation for test execution
- full pytest suite
- sample-network pipeline smoke test

Local pre-check command (recommended before pushing changes):

```bash
ruff check src app && pytest tests/ && python -m src.pipeline_run --sample-network
```

Execution scope options:

- full network
  `python -m src.pipeline_run`
- sample network
  `python -m src.pipeline_run --sample-network --max-sample-skus 5`

## Why It Matters

This project is not just a forecasting or dashboard exercise. It is a decision system.

It connects:

- historical operational reality
- optimization-based policy design
- simulation-style validation
- a user-facing interface for decision makers

That combination makes it valuable for supply chain teams that want better inventory decisions without relying on static rules or opaque black-box outputs.

## Scope Note on Monte Carlo

The Monte Carlo component is designed for pair-level uncertainty validation. It stress-tests deployed warehouse-SKU policies under uncertain demand.

It is not a full network stochastic MILP validation layer. Cross-warehouse flow re-optimization under uncertainty is outside the current scope.

## Transparency

Computational resources beyond the free tier:

- ChatGPT Pro was used during code development.
- No paid cloud GPU instances, university clusters, or dedicated external hardware were used for the project workflow.
