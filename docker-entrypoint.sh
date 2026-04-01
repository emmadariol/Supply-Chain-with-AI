#!/bin/bash
set -e

# 9 required artifacts for the Streamlit app
REQUIRED_FILES=(
    "outputs/tables/daily_demand_clean.parquet"
    "outputs/tables/pair_level_panel.parquet"
    "outputs/tables/integrated_milp_recommendations.parquet"
    "outputs/tables/integrated_milp_deployed_recommendations.parquet"
    "outputs/tables/integrated_milp_backtest_comparison.parquet"
    "outputs/tables/integrated_milp_warehouse_summary.parquet"
    "outputs/tables/integrated_milp_warehouse_top_pairs.parquet"
    "outputs/tables/integrated_milp_selected_config.json"
    "outputs/tables/preprocessing_scope.json"
)

MISSING=false

echo "--------------------------------------------------------"
echo "Checking for required artifacts in outputs/tables/..."

# Check each file in the required list
for FILE in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$FILE" ]; then
        echo "MISSING: $FILE"
        MISSING=true
    fi
done

if [ "$MISSING" = true ]; then
    echo "--------------------------------------------------------"
    echo "Status: Some artifacts are missing."
    echo "Action: Running the full optimization pipeline."
    echo "Note: This process may take 30-40 minutes."
    echo "--------------------------------------------------------"
    
    # Run the full pipeline
    python -m src.pipeline_run
    
    echo "--------------------------------------------------------"
    echo "Pipeline execution finished successfully."
else
    echo "--------------------------------------------------------"
    echo "Status: All 9 required artifacts found."
    echo "Action: Skipping pipeline and launching the application."
    echo "--------------------------------------------------------"
fi

echo "Starting Streamlit dashboard..."
# Execute the Streamlit app
exec streamlit run app/streamlit_app.py --server.port=8501 --server.address=0.0.0.0