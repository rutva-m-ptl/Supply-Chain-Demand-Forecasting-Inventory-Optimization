import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Supply Chain Optimization Dashboard", layout="wide")
st.title("📦 Supply Chain & Inventory Optimization Dashboard")

# Load processed data
df = pd.read_csv('data/processed/cleaned_supply_chain.csv')
supplier_df = pd.read_csv('data/processed/supplier_performance.csv')
ts_df = pd.read_csv('data/processed/daily_demand_timeseries.csv')

# Sidebar filter
category = st.sidebar.multiselect("Filter by Product Type", df['product_type'].unique(), default=df['product_type'].unique())
filtered_df = df[df['product_type'].isin(category)]

# Top KPI Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Revenue", f"${filtered_df['revenue_generated'].sum():,.0f}")
col2.metric("Total Units Sold", f"{filtered_df['number_of_products_sold'].sum():,}")
col3.metric("High Stockout Risk SKUs", int(filtered_df['predicted_stockout_risk'].sum()))
col4.metric("Avg Defect Rate", f"{filtered_df['defect_rates'].mean():.2f}%")

st.markdown("---")

# Row 1 Charts
c1, c2 = st.columns(2)
with c1:
    st.subheader("Daily Demand Trend (90-Day Series)")
    fig_ts = px.line(ts_df, x='ds', y='y', labels={'ds': 'Date', 'y': 'Units Sold'})
    st.plotly_chart(fig_ts, use_container_width=True)

with c2:
    st.subheader("Supplier Overall Performance Score")
    fig_sup = px.bar(supplier_df, x='supplier_name', y='overall_score', color='supplier_name', text='overall_score')
    st.plotly_chart(fig_sup, use_container_width=True)

# Row 2: Actionable Reorder Table
st.subheader("🚨 SKUs Flagged for Immediate Reorder")
reorder_table = filtered_df[filtered_df['needs_reorder'] == 'Yes'][
    ['sku', 'product_type', 'supplier_name', 'stock_levels', 'safety_stock', 'reorder_point', 'predicted_stockout_risk']
]
st.dataframe(reorder_table, use_container_width=True)