# Adaptive Inventory Policy Optimization for Multi-Warehouse Supply Chains

Repository scaffold for a hackathon project focused on improving `(warehouse, SKU)` inventory policies through adaptive safety stock and reorder point recommendations.

## Project goal

We treat the existing configuration in `warehouse_product_config.parquet` as the incumbent policy baseline, redesign policy parameters using historical operational behavior, and backtest the new policy against the baseline.

Primary evaluation targets:

- lower stockout rate
- lower unmet demand
- similar or lower average inventory
- transparent, reproducible policy recommendations

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── README.md
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_policy_design.ipynb
│   └── 03_backtest_and_demo.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loading.py
│   ├── validation.py
│   ├── feature_engineering.py
│   ├── policy_baseline.py
│   ├── policy_adaptive.py
│   ├── backtest.py
│   ├── metrics.py
│   └── demo_helpers.py
├── app/
│   └── streamlit_app.py
└── outputs/
    ├── README.md
    ├── figures/
    └── tables/
```

## Data policy

Datasets must stay local and must not be committed to the repository.

- Put raw parquet files under [data/]
- The root [`.gitignore`] excludes datasets and generated outputs.
- Keep only lightweight documentation and placeholders tracked in Git.

Expected local files:

- `warehouse_product_config.parquet`
- `daily_demand.parquet`
- `warehouse_distances.parquet`
- `products.parquet`
- `warehouses.parquet`
- `inter_warehouse_shipments.parquet`

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

### CUDA-auto environment (optional)

Use this when you want CUDA-capable dependencies where available, with CPU fallback on machines without GPU support.

```bash
conda env create -f environment.cuda-auto.yml
conda activate supply-chain-ai-cuda-auto
streamlit run app/streamlit_app.py
```

## Planned workflow

1. Audit dataset quality and logical consistency.
2. Characterize demand by warehouse and SKU.
3. Define the incumbent baseline policy.
4. Compute adaptive safety stock and reorder point recommendations.
5. Backtest baseline versus adaptive policy on a holdout window.
6. Expose results in a lightweight demo.

## Current status

This scaffold provides the initial repo basis only:

- project directories
- starter notebooks
- minimal source module stubs
- a Streamlit placeholder app
- ignore rules for local data and generated artifacts
