import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor, XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_percentage_error,
    mean_squared_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & CUSTOM STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Supply Chain Analytics & Inventory Optimization",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: #f8f9fa;
        border: 1px solid #e0e4e8;
        padding: 12px 16px;
        border-radius: 6px;
    }
    h1, h2, h3 {
        color: #1f2937;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. DATA LOADING & CACHING
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/cleaned_supply_chain.csv")
    supplier_df = pd.read_csv("data/processed/supplier_performance.csv")
    ts_df = pd.read_csv("data/processed/daily_demand_timeseries.csv")
    ts_df["ds"] = pd.to_datetime(ts_df["ds"])
    return df, supplier_df, ts_df

try:
    df, supplier_df, ts_df = load_data()
except FileNotFoundError as e:
    st.error(f"Required processed dataset not found: {e}. Run the data preparation notebooks first.")
    st.stop()

# Ensure stockout_risk target exists for live ML training
if "stockout_risk" not in df.columns:
    df["stockout_risk"] = np.where(df["stock_levels"] < (df["daily_demand"] * 2.5 + 15), 1, 0)

# -----------------------------------------------------------------------------
# 3. LIVE MACHINE LEARNING MODEL TRAINING (CACHED)
# -----------------------------------------------------------------------------
@st.cache_resource
def train_stockout_models(data):
    features = [
        "price", "availability", "number_of_products_sold", "stock_levels",
        "supplier_lead_time", "order_quantities", "shipping_times", "defect_rates"
    ]
    X = data[features]
    y = data["stockout_risk"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    xgb = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)
    xgb.fit(X_train, y_train)
    xgb_preds = xgb.predict(X_test)

    metrics = {
        "rf_acc": accuracy_score(y_test, rf_preds) * 100,
        "rf_prec": precision_score(y_test, rf_preds) * 100,
        "rf_rec": recall_score(y_test, rf_preds) * 100,
        "rf_f1": f1_score(y_test, rf_preds) * 100,
        "xgb_acc": accuracy_score(y_test, xgb_preds) * 100,
        "xgb_prec": precision_score(y_test, xgb_preds) * 100,
        "xgb_rec": recall_score(y_test, xgb_preds) * 100,
        "xgb_f1": f1_score(y_test, xgb_preds) * 100,
    }
    return rf, xgb, features, metrics

rf_model, xgb_model, ml_features, ml_metrics = train_stockout_models(df)

# -----------------------------------------------------------------------------
# 4. SIDEBAR CONTROLS & GLOBAL FILTERS
# -----------------------------------------------------------------------------
st.sidebar.title("Control Panel")
st.sidebar.markdown("Filter operational scope across all modules.")

selected_categories = st.sidebar.multiselect(
    "Product Category",
    options=sorted(df["product_type"].unique()),
    default=sorted(df["product_type"].unique())
)

selected_locations = st.sidebar.multiselect(
    "Warehouse / Location",
    options=sorted(df["location"].unique()),
    default=sorted(df["location"].unique())
)

selected_suppliers = st.sidebar.multiselect(
    "Supplier",
    options=sorted(df["supplier_name"].unique()),
    default=sorted(df["supplier_name"].unique())
)

st.sidebar.markdown("---")
st.sidebar.subheader("Inventory Policy Parameters")
service_level_label = st.sidebar.selectbox(
    "Target Service Level",
    options=["90% (Z = 1.28)", "95% (Z = 1.65)", "98% (Z = 2.05)", "99% (Z = 2.33)"],
    index=1
)
z_map = {
    "90% (Z = 1.28)": 1.28,
    "95% (Z = 1.65)": 1.65,
    "98% (Z = 2.05)": 2.05,
    "99% (Z = 2.33)": 2.33
}
z_score = z_map[service_level_label]

# Apply filters
filtered_df = df[
    (df["product_type"].isin(selected_categories)) &
    (df["location"].isin(selected_locations)) &
    (df["supplier_name"].isin(selected_suppliers))
].copy()

if filtered_df.empty:
    st.warning("No records match the current filter selection. Adjust sidebar filters to view data.")
    st.stop()

# Dynamic recalculation of Safety Stock & Reorder Point based on chosen Service Level
demand_std = df["daily_demand"].std()
lead_time_std = df["supplier_lead_time"].std()

filtered_df["dynamic_safety_stock"] = np.ceil(
    z_score * np.sqrt(
        (filtered_df["supplier_lead_time"] * (demand_std ** 2)) +
        ((filtered_df["daily_demand"] ** 2) * (lead_time_std ** 2))
    )
)
filtered_df["dynamic_reorder_point"] = np.ceil(
    (filtered_df["daily_demand"] * filtered_df["supplier_lead_time"]) + filtered_df["dynamic_safety_stock"]
)
filtered_df["dynamic_reorder_status"] = np.where(
    filtered_df["stock_levels"] <= filtered_df["dynamic_reorder_point"], "Reorder Required", "Optimal"
)

# -----------------------------------------------------------------------------
# 5. HEADER & EXECUTIVE KPI SUMMARY
# -----------------------------------------------------------------------------
st.title("Supply Chain Analytics & Inventory Optimization")
st.caption("End-to-End Demand Forecasting, Stockout Risk Modeling, and Supplier Scorecard (INR)")

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

total_rev = filtered_df["revenue_generated"].sum()
total_profit = filtered_df["profit_margin"].sum()
margin_pct = (total_profit / total_rev * 100) if total_rev > 0 else 0
high_risk_count = int(filtered_df["predicted_stockout_risk"].sum())
reorder_count = int((filtered_df["dynamic_reorder_status"] == "Reorder Required").sum())
avg_defect = filtered_df["defect_rates"].mean()

kpi1.metric("Total Revenue", f"₹{total_rev:,.2f}")
kpi2.metric("Net Margin", f"₹{total_profit:,.2f}", f"{margin_pct:.1f}% Margin")
kpi3.metric("Units Sold", f"{filtered_df['number_of_products_sold'].sum():,}")
kpi4.metric("High Stockout Risk SKUs", f"{high_risk_count} / {len(filtered_df)}")
kpi5.metric("Immediate Reorders", f"{reorder_count} SKUs", f"Avg Defect: {avg_defect:.2f}%")

st.markdown("---")

# -----------------------------------------------------------------------------
# 6. NAVIGATION TABS
# -----------------------------------------------------------------------------
tab_overview, tab_forecast, tab_inventory, tab_supplier = st.tabs([
    "Executive Overview",
    "Demand Forecasting (ARIMA / Holt-Winters / XGBoost)",
    "Inventory & Stockout Optimization",
    "Supplier & Logistics Performance"
])

# =============================================================================
# TAB 1: EXECUTIVE OVERVIEW
# =============================================================================
with tab_overview:
    st.subheader("Revenue, Cost, and Profitability Breakdown")
    col_a, col_b = st.columns(2)

    with col_a:
        cat_summary = filtered_df.groupby("product_type", as_index=False).agg(
            Revenue=("revenue_generated", "sum"),
            Total_Cost=("costs", "sum"),
            Units_Sold=("number_of_products_sold", "sum")
        )
        fig_cat = go.Figure(data=[
            go.Bar(name="Revenue", x=cat_summary["product_type"], y=cat_summary["Revenue"], marker_color="#1f4e78"),
            go.Bar(name="Operational Costs", x=cat_summary["product_type"], y=cat_summary["Total_Cost"], marker_color="#8faadc")
        ])
        fig_cat.update_layout(
            title="Revenue vs. Operational Costs by Product Category",
            barmode="group",
            xaxis_title="Product Category",
            yaxis_title="Amount (₹)",
            height=380,
            margin=dict(l=20, r=20, t=45, b=20)
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_b:
        loc_summary = filtered_df.groupby("location", as_index=False).agg(
            Revenue=("revenue_generated", "sum"),
            Units_Sold=("number_of_products_sold", "sum")
        ).sort_values("Revenue", ascending=True)

        fig_loc = px.bar(
            loc_summary,
            x="Revenue",
            y="location",
            orientation="h",
            text_auto="₹.2s",
            title="Revenue Contribution by Location",
            color_discrete_sequence=["#2e6b9e"]
        )
        fig_loc.update_layout(
            xaxis_title="Revenue (₹)",
            yaxis_title="Location",
            height=380,
            margin=dict(l=20, r=20, t=45, b=20)
        )
        st.plotly_chart(fig_loc, use_container_width=True)

    st.subheader("SKU-Level Financial & Operational Registry")
    display_cols = [
        "sku", "product_type", "location", "supplier_name", "price",
        "number_of_products_sold", "revenue_generated", "costs", "profit_margin"
    ]
    st.dataframe(
        filtered_df[display_cols].sort_values("revenue_generated", ascending=False),
        use_container_width=True,
        height=320
    )

# =============================================================================
# TAB 2: DEMAND FORECASTING
# =============================================================================
with tab_forecast:
    st.subheader("Multi-Model Time-Series Demand Forecasting")
    st.markdown(
        "Comparison of **ARIMA (2,1,2)**, **Holt-Winters Exponential Smoothing**, and **XGBoost Regressor** "
        "evaluated on an 80/20 train-test split of daily demand."
    )

    split_idx = int(len(ts_df) * 0.8)
    train_ts = ts_df.iloc[:split_idx].copy()
    test_ts = ts_df.iloc[split_idx:].copy()

    # Model 1: ARIMA
    arima_fit = ARIMA(train_ts["y"], order=(2, 1, 2)).fit()
    arima_pred = arima_fit.forecast(steps=len(test_ts)).values
    arima_acc = (1 - mean_absolute_percentage_error(test_ts["y"], arima_pred)) * 100
    arima_rmse = np.sqrt(mean_squared_error(test_ts["y"], arima_pred))

    # Model 2: Holt-Winters
    hw_fit = ExponentialSmoothing(train_ts["y"], trend="add", seasonal="add", seasonal_periods=7).fit()
    hw_pred = hw_fit.forecast(steps=len(test_ts)).values
    hw_acc = (1 - mean_absolute_percentage_error(test_ts["y"], hw_pred)) * 100
    hw_rmse = np.sqrt(mean_squared_error(test_ts["y"], hw_pred))

    # Model 3: XGBoost
    def build_ts_features(data):
        d = data.copy()
        d["day_of_week"] = d["ds"].dt.dayofweek
        d["day_of_month"] = d["ds"].dt.day
        d["time_idx"] = np.arange(len(d))
        return d

    feat_df = build_ts_features(ts_df)
    feature_cols = ["day_of_week", "day_of_month", "time_idx"]
    xgb_reg = XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)
    xgb_reg.fit(feat_df.iloc[:split_idx][feature_cols], feat_df.iloc[:split_idx]["y"])
    xgb_pred = xgb_reg.predict(feat_df.iloc[split_idx:][feature_cols])
    xgb_acc = (1 - mean_absolute_percentage_error(test_ts["y"], xgb_pred)) * 100
    xgb_rmse = np.sqrt(mean_squared_error(test_ts["y"], xgb_pred))

    # Model Performance Cards
    m1, m2, m3 = st.columns(3)
    m1.metric("ARIMA Accuracy (1 - MAPE)", f"{arima_acc:.2f}%", f"RMSE: {arima_rmse:.2f} units")
    m2.metric("Holt-Winters Accuracy (1 - MAPE)", f"{hw_acc:.2f}%", f"RMSE: {hw_rmse:.2f} units")
    m3.metric("XGBoost Accuracy (1 - MAPE)", f"{xgb_acc:.2f}%", f"RMSE: {xgb_rmse:.2f} units")

    # Forecast Comparison Chart
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=train_ts["ds"], y=train_ts["y"], mode="lines", name="Historical Training Demand",
        line=dict(color="#6b7280", width=2)
    ))
    fig_fc.add_trace(go.Scatter(
        x=test_ts["ds"], y=test_ts["y"], mode="lines+markers", name="Actual Test Demand",
        line=dict(color="#111827", width=2.5)
    ))
    fig_fc.add_trace(go.Scatter(
        x=test_ts["ds"], y=arima_pred, mode="lines", name="ARIMA Forecast",
        line=dict(color="#1f4e78", dash="dash")
    ))
    fig_fc.add_trace(go.Scatter(
        x=test_ts["ds"], y=hw_pred, mode="lines", name="Holt-Winters Forecast",
        line=dict(color="#0d9488", dash="dot")
    ))
    fig_fc.add_trace(go.Scatter(
        x=test_ts["ds"], y=xgb_pred, mode="lines", name="XGBoost Forecast",
        line=dict(color="#b45309", dash="dashdot")
    ))
    fig_fc.update_layout(
        title="Actual vs. Forecasted Daily Demand (Test Validation Window)",
        xaxis_title="Date",
        yaxis_title="Daily Units Demanded",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    # Forecast Data Table
    eval_table = pd.DataFrame({
        "Date": test_ts["ds"].dt.strftime("%Y-%m-%d"),
        "Actual Demand": test_ts["y"].values,
        "ARIMA Forecast": np.round(arima_pred, 2),
        "Holt-Winters Forecast": np.round(hw_pred, 2),
        "XGBoost Forecast": np.round(xgb_pred, 2)
    })
    st.dataframe(eval_table, use_container_width=True, height=250)

# =============================================================================
# TAB 3: INVENTORY & STOCKOUT OPTIMIZATION
# =============================================================================
with tab_inventory:
    st.subheader(f"Inventory Policy & Stockout Risk Analysis ({service_level_label})")

    inv1, inv2 = st.columns(2)

    with inv1:
        risk_counts = filtered_df["predicted_stockout_risk"].map({1: "High Risk", 0: "Low Risk"}).value_counts().reset_index()
        risk_counts.columns = ["Risk Classification", "SKU Count"]
        fig_risk = px.pie(
            risk_counts,
            names="Risk Classification",
            values="SKU Count",
            hole=0.45,
            title="ML Stockout Risk Distribution",
            color="Risk Classification",
            color_discrete_map={"High Risk": "#b91c1c", "Low Risk": "#1f4e78"}
        )
        fig_risk.update_layout(height=360)
        st.plotly_chart(fig_risk, use_container_width=True)

    with inv2:
        top_gap = filtered_df.copy()
        top_gap["stock_deficit"] = top_gap["dynamic_reorder_point"] - top_gap["stock_levels"]
        top_gap = top_gap.sort_values("stock_deficit", ascending=False).head(15)

        fig_gap = go.Figure(data=[
            go.Bar(name="Current Stock", x=top_gap["sku"], y=top_gap["stock_levels"], marker_color="#1f4e78"),
            go.Bar(name="Reorder Point (ROP)", x=top_gap["sku"], y=top_gap["dynamic_reorder_point"], marker_color="#b91c1c")
        ])
        fig_gap.update_layout(
            title="Top 15 SKUs by Reorder Deficit (Current Stock vs. ROP)",
            barmode="group",
            xaxis_title="SKU",
            yaxis_title="Units",
            height=360
        )
        st.plotly_chart(fig_gap, use_container_width=True)

    # Machine Learning Classification Diagnostics & Live Simulator
    st.markdown("---")
    st.subheader("Stockout Classification Model Performance & Live Simulator")

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Random Forest Accuracy", f"{ml_metrics['rf_acc']:.1f}%", f"F1-Score: {ml_metrics['rf_f1']:.1f}%")
    m_col2.metric("Random Forest Precision", f"{ml_metrics['rf_prec']:.1f}%", f"Recall: {ml_metrics['rf_rec']:.1f}%")
    m_col3.metric("XGBoost Accuracy", f"{ml_metrics['xgb_acc']:.1f}%", f"F1-Score: {ml_metrics['xgb_f1']:.1f}%")
    m_col4.metric("XGBoost Precision", f"{ml_metrics['xgb_prec']:.1f}%", f"Recall: {ml_metrics['xgb_rec']:.1f}%")

    diag_col1, diag_col2 = st.columns([1.2, 1])

    with diag_col1:
        imp_df = pd.DataFrame({
            "Feature": ml_features,
            "Importance": rf_model.feature_importances_
        }).sort_values("Importance", ascending=True)

        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Random Forest Feature Importance",
            color_discrete_sequence=["#1f4e78"]
        )
        fig_imp.update_layout(
            xaxis_title="Relative Importance",
            yaxis_title="Feature",
            height=340,
            margin=dict(l=20, r=20, t=45, b=20)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with diag_col2:
        st.markdown("**Interactive SKU Stockout Risk Simulator**")
        st.caption("Adjust operational parameters below to test real-time stockout risk classification.")

        sim_stock = st.number_input("Current Stock Level (Units)", min_value=0, max_value=200, value=25)
        sim_sold = st.number_input("30-Day Units Sold", min_value=1, max_value=1500, value=600)
        sim_lead = st.number_input("Supplier Lead Time (Days)", min_value=1, max_value=60, value=18)
        sim_defect = st.number_input("Defect Rate (%)", min_value=0.0, max_value=10.0, value=2.5, step=0.1)

        sample_input = pd.DataFrame([{
            "price": df["price"].mean(),
            "availability": df["availability"].mean(),
            "number_of_products_sold": sim_sold,
            "stock_levels": sim_stock,
            "supplier_lead_time": sim_lead,
            "order_quantities": df["order_quantities"].mean(),
            "shipping_times": df["shipping_times"].mean(),
            "defect_rates": sim_defect
        }])

        pred_class = rf_model.predict(sample_input)[0]
        pred_prob = rf_model.predict_proba(sample_input)[0][1] * 100

        if pred_class == 1:
            st.error(f"Classification Result: HIGH STOCKOUT RISK ({pred_prob:.1f}% risk probability)")
        else:
            st.success(f"Classification Result: LOW STOCKOUT RISK ({pred_prob:.1f}% risk probability)")

    st.markdown("---")
    st.subheader("Actionable Replenishment Schedule")
    status_filter = st.radio(
        "Filter Replenishment Table:",
        options=["Reorder Required Only", "All Filtered SKUs"],
        horizontal=True
    )

    rep_df = filtered_df.copy()
    if status_filter == "Reorder Required Only":
        rep_df = rep_df[rep_df["dynamic_reorder_status"] == "Reorder Required"]

    rep_cols = [
        "sku", "product_type", "supplier_name", "stock_levels", "daily_demand",
        "supplier_lead_time", "dynamic_safety_stock", "dynamic_reorder_point",
        "order_quantities", "dynamic_reorder_status", "predicted_stockout_risk"
    ]
    rep_display = rep_df[rep_cols].rename(columns={
        "dynamic_safety_stock": "safety_stock",
        "dynamic_reorder_point": "reorder_point",
        "dynamic_reorder_status": "status"
    })
    st.dataframe(rep_display, use_container_width=True, height=320)

    csv_export = rep_display.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Replenishment Schedule (CSV)",
        data=csv_export,
        file_name="replenishment_schedule.csv",
        mime="text/csv"
    )

# =============================================================================
# TAB 4: SUPPLIER & LOGISTICS PERFORMANCE
# =============================================================================
with tab_supplier:
    st.subheader("Supplier Composite Scorecard & Risk Matrix")

    sup_filtered = supplier_df[supplier_df["supplier_name"].isin(selected_suppliers)].sort_values(
        "overall_score", ascending=False
    )

    s1, s2 = st.columns(2)

    with s1:
        fig_score = px.bar(
            sup_filtered,
            x="supplier_name",
            y="overall_score",
            text="overall_score",
            title="Composite Supplier Performance Score (0 - 100 Scale)",
            color="overall_score",
            color_continuous_scale="Blues"
        )
        fig_score.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig_score.update_layout(
            xaxis_title="Supplier",
            yaxis_title="Composite Score",
            yaxis_range=[0, 100],
            height=380,
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_score, use_container_width=True)

    with s2:
        fig_scatter = px.scatter(
            sup_filtered,
            x="avg_lead_time",
            y="avg_defect_rate",
            size="total_revenue",
            color="supplier_name",
            hover_name="supplier_name",
            title="Lead Time vs. Defect Rate (Bubble Size = Total Revenue in ₹)",
            labels={
                "avg_lead_time": "Average Lead Time (Days)",
                "avg_defect_rate": "Average Defect Rate (%)"
            }
        )
        fig_scatter.update_layout(height=380)
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.subheader("Supplier Evaluation Table")
    sup_table = sup_filtered[[
        "supplier_name", "total_skus", "total_units_sold", "total_revenue",
        "avg_lead_time", "avg_defect_rate", "avg_mfg_cost", "overall_score"
    ]].copy()
    st.dataframe(sup_table.round(2), use_container_width=True)

    st.subheader("Logistics & Carrier Efficiency")
    l1, l2 = st.columns(2)
    with l1:
        carrier_df = filtered_df.groupby("shipping_carriers", as_index=False).agg(
            Avg_Shipping_Cost=("shipping_costs", "mean"),
            Avg_Shipping_Time=("shipping_times", "mean"),
            Shipments=("sku", "count")
        )
        fig_car = px.bar(
            carrier_df,
            x="shipping_carriers",
            y="Avg_Shipping_Cost",
            text_auto="₹.2f",
            title="Average Shipping Cost by Carrier",
            color_discrete_sequence=["#1f4e78"]
        )
        fig_car.update_layout(xaxis_title="Shipping Carrier", yaxis_title="Avg Cost (₹)", height=320)
        st.plotly_chart(fig_car, use_container_width=True)

    with l2:
        mode_df = filtered_df.groupby("transportation_modes", as_index=False).agg(
            Total_Costs=("costs", "sum"),
            Avg_Defect=("defect_rates", "mean")
        )
        fig_mode = px.bar(
            mode_df,
            x="transportation_modes",
            y="Total_Costs",
            text_auto="₹.2s",
            title="Total Logistics Costs by Transportation Mode",
            color_discrete_sequence=["#2e6b9e"]
        )
        fig_mode.update_layout(xaxis_title="Transportation Mode", yaxis_title="Total Cost (₹)", height=320)
        st.plotly_chart(fig_mode, use_container_width=True)