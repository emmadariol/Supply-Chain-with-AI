import pandas as pd
import plotly.graph_objects as go


def selector_options(policy_table: pd.DataFrame) -> tuple[list, list]:
    warehouses = sorted(policy_table["warehouse_id"].dropna().unique().tolist())
    skus = sorted(policy_table["sku_id"].dropna().unique().tolist())
    return warehouses, skus


def format_policy_view(policy_row: pd.Series) -> dict:
    return {
        "warehouse_id": policy_row["warehouse_id"],
        "sku_id": policy_row["sku_id"],
        "baseline_safety_stock_units": policy_row.get("safety_stock_units"),
        "baseline_reorder_point_units": policy_row.get("reorder_point_units"),
        "recommended_safety_stock_units": policy_row.get("recommended_safety_stock_units"),
        "recommended_reorder_point_units": policy_row.get("recommended_reorder_point_units"),
    }

def plot_policy_comparison(baseline_val, adaptive_val, label):
    """Vertical bar chart comparing a single metric like ROP or Safety Stock."""
    fig = go.Figure(data=[
        go.Bar(name='Baseline', x=[label], y=[baseline_val], marker_color='#EF553B'),
        go.Bar(name='Adaptive', x=[label], y=[adaptive_val], marker_color='#00CC96')
    ])
    fig.update_layout(barmode='group', height=300, margin=dict(l=20, r=20, t=20, b=20))
    return fig

def plot_inventory_simulation(df):
    """Time-series showing how stock levels would have behaved."""
    fig = go.Figure()
    
    # Demand Area
    fig.add_trace(go.Scatter(x=df['date'], y=df['demand_qty'], name='Demand',
                             fill='tozeroy', line_color='gray', opacity=0.3))
    
    # Inventory Line
    fig.add_trace(go.Scatter(x=df['date'], y=df['sim_inventory'], 
                             name='Projected Inventory', line_color='#636EFA'))
    
    # Stockout Markers
    stockouts = df[df['sim_stockout'] == 1]
    fig.add_trace(go.Scatter(x=stockouts['date'], y=stockouts['sim_inventory'],
                             mode='markers', name='Stockout Event', 
                             marker=dict(color='red', size=10, symbol='x')))

    fig.update_layout(title="Inventory Replay", hovermode="x unified", height=400)
    return fig