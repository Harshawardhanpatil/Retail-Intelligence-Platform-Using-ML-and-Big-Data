# ==========================================================
# RETAIL DEMAND FORECASTING DASHBOARD
# app.py
# COMPLETE CODE WITH FIXED CACHING - FINAL VERSION
# ==========================================================

import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

from feature_engineering import FeatureEngineering

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Retail Demand Forecasting Dashboard",
    page_icon="📈",
    layout="wide"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.15);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f77b4;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #666;
        margin-top: 0.3rem;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #999;
        margin-top: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# TITLE
# ==========================================================

st.markdown('<div class="main-header">📈 Retail Demand Forecasting Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Category-wise 12-Week Sales Forecast & Revenue Projection</div>', unsafe_allow_html=True)

st.divider()

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.header("⚙️ Configuration")

data_source = st.sidebar.radio(
    "📊 Dataset Source",
    ("Historical Parquet", "Upload CSV"),
    help="Select the source of your historical sales data"
)

# ==========================================================
# PARQUET PATH
# ==========================================================

DEFAULT_PARQUET_PATH = st.sidebar.text_input(
    "📁 Parquet Folder Path",
    value="/kaggle/input/datasets/abhijeet5372/streamlit/daily_sales_by_category"
)

uploaded_csv = None

if data_source == "Upload CSV":
    uploaded_csv = st.sidebar.file_uploader(
        "📤 Upload CSV File",
        type=["csv"],
        help="Upload a CSV file with daily sales data"
    )

# ==========================================================
# MODEL
# ==========================================================

MODEL_PATH = st.sidebar.text_input(
    "🤖 XGBoost Model Path",
    value="/kaggle/input/datasets/abhijeet5372/streamlit/xgboost.pkl"
)

# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_model(path):
    """Load the trained XGBoost model."""
    try:
        return joblib.load(path)
    except Exception as e:
        st.error(f"❌ Model not found at the specified path: {path}")
        st.exception(e)
        st.stop()

model = load_model(MODEL_PATH)
st.sidebar.success("✅ Model loaded successfully")

# ==========================================================
# CACHE DATA LOADING - FIXED: Use _ prefix for unhashable objects
# ==========================================================

@st.cache_data
def load_and_process_data(parquet_path=None, csv_path=None):
    """Load and process data with caching."""
    fe_temp = FeatureEngineering()
    
    if parquet_path:
        fe_temp.load_data(parquet_path=parquet_path)
    elif csv_path:
        fe_temp.load_data(csv_path=csv_path)
    
    fe_temp.clean_data()
    fe_temp.create_weekly_features()
    
    return fe_temp

# ==========================================================
# CACHE FORECAST GENERATION - FIXED: Use _ prefix for unhashable objects
# ==========================================================

@st.cache_data
def generate_forecast(_feature_engineered_df, _model):
    """
    Generate forecast with caching.
    _feature_engineered_df and _model are excluded from hashing.
    """
    return _feature_engineered_df.predict_next_12_weeks(_model)

# ==========================================================
# AUTO-LOAD DATA AND GENERATE PREDICTIONS - FIXED: Use _ prefix
# ==========================================================

@st.cache_data
def get_forecast_data(_model, parquet_path=None, csv_path=None):
    """
    Main function to load data and generate forecast.
    _model is excluded from hashing.
    """
    try:
        # Load and process data
        fe_temp = load_and_process_data(parquet_path=parquet_path, csv_path=csv_path)
        
        # Generate forecast - passing both as underscore params
        forecast_df = generate_forecast(fe_temp, _model)
        
        if not isinstance(forecast_df, pd.DataFrame):
            forecast_df = pd.DataFrame(forecast_df)
        
        if len(forecast_df) == 0:
            return None, None, "No predictions generated."
        
        # Rename columns - using consistent naming from feature_engineering.py
        if "Predicted_Quantity" in forecast_df.columns:
            forecast_df.rename(columns={"Predicted_Quantity": "Predicted_Quantity"}, inplace=True)
        
        # Add date formatting (week_start is already from feature_engineering.py)
        forecast_df["Month"] = forecast_df["week_start"].dt.strftime("%B")
        forecast_df["Year"] = forecast_df["week_start"].dt.year
        forecast_df["Month_Year"] = forecast_df["week_start"].dt.strftime("%b %Y")
        
        return forecast_df, fe_temp, "Success"
    
    except Exception as e:
        return None, None, f"Error: {str(e)}"

# ==========================================================
# MAIN APPLICATION - AUTO-LOAD ON START
# ==========================================================

# Check if we should load data
should_load = True
csv_path = None

if data_source == "Historical Parquet":
    # Check if path exists
    if not os.path.exists(DEFAULT_PARQUET_PATH):
        # Try Kaggle path
        kaggle_path = "/kaggle/input/datasets/abhijeet5372/streamlit/daily_sales_by_category"
        if os.path.exists(kaggle_path):
            DEFAULT_PARQUET_PATH = kaggle_path
        else:
            st.error(f"❌ Parquet folder not found: {DEFAULT_PARQUET_PATH}")
            should_load = False
else:
    # Upload CSV mode
    if uploaded_csv is None:
        st.info("📤 Please upload a CSV file in the sidebar to generate predictions.")
        should_load = False
    else:
        csv_path = "uploaded_sales.csv"
        with open(csv_path, "wb") as f:
            f.write(uploaded_csv.getbuffer())

# Load data and generate predictions
if should_load:
    with st.spinner("🔄 Loading data and generating forecasts..."):
        if data_source == "Historical Parquet":
            forecast_df, fe_temp, status = get_forecast_data(
                _model=model,
                parquet_path=DEFAULT_PARQUET_PATH
            )
        else:
            forecast_df, fe_temp, status = get_forecast_data(
                _model=model,
                csv_path=csv_path
            )
        
        # Check if forecast was generated successfully
        if status != "Success" or forecast_df is None:
            st.error(f"❌ Failed to generate forecast: {status}")
            st.stop()
        
        # Store in session state
        st.session_state['forecast_df'] = forecast_df
        st.session_state['fe_temp'] = fe_temp

# ==========================================================
# DISPLAY FORECAST RESULTS
# ==========================================================

if 'forecast_df' in st.session_state:
    forecast_df = st.session_state['forecast_df']
    fe_temp = st.session_state['fe_temp']
    
    # ==========================================================
    # GET CATEGORIES
    # ==========================================================
    
    categories = sorted(forecast_df["product_category"].unique().tolist())
    
    # ==========================================================
    # CATEGORY SELECTION DROPDOWN
    # ==========================================================
    
    st.sidebar.divider()
    st.sidebar.markdown("### 🎯 Select Category")
    
    selected_category = st.sidebar.selectbox(
        "Choose Product Category",
        ["All Categories (Overall Sales)"] + categories,
        help="Select a specific category or view overall sales across all categories"
    )
    
    # ==========================================================
    # FILTER DATA BASED ON SELECTION
    # ==========================================================
    
    if selected_category == "All Categories (Overall Sales)":
        forecast_filtered = forecast_df.copy()
        title_suffix = "All Categories"
        is_overall = True
    else:
        forecast_filtered = forecast_df[forecast_df["product_category"] == selected_category].copy()
        title_suffix = selected_category
        is_overall = False
    
    # ==========================================================
    # CALCULATE ADDITIONAL METRICS
    # ==========================================================
    
    if len(forecast_filtered) > 0:
        total_demand = forecast_filtered["Predicted_Quantity"].sum()
        avg_weekly_demand = forecast_filtered["Predicted_Quantity"].mean()
        max_weekly_demand = forecast_filtered["Predicted_Quantity"].max()
        min_weekly_demand = forecast_filtered["Predicted_Quantity"].min()
        
        # Calculate week-over-week growth
        if len(forecast_filtered) > 1:
            first_week = forecast_filtered.iloc[0]["Predicted_Quantity"]
            last_week = forecast_filtered.iloc[-1]["Predicted_Quantity"]
            growth_pct = ((last_week - first_week) / first_week * 100) if first_week > 0 else 0
            growth_trend = "Increasing" if growth_pct > 0 else "Decreasing" if growth_pct < 0 else "Stable"
        else:
            growth_pct = 0
            growth_trend = "Stable"
        
        # Calculate peak week
        peak_week_row = forecast_filtered.loc[forecast_filtered["Predicted_Quantity"].idxmax()]
        peak_week = peak_week_row["forecast_week_num"]
        peak_month = peak_week_row["Month"]
        
        # Calculate total revenue (using historical average price from feature_df)
        if fe_temp is not None and fe_temp.feature_df is not None:
            avg_price = fe_temp.feature_df["unit_price"].mean()
        else:
            avg_price = 100  # Default fallback
        
        total_revenue = total_demand * avg_price
        
        # Get unique categories count
        unique_categories = forecast_filtered["product_category"].nunique()
        
    else:
        st.warning("⚠️ No data available for the selected category.")
        st.stop()
    
    # ==========================================================
    # SECTION 1: KEY METRICS
    # ==========================================================
    
    st.markdown(f"## 📊 Sales Forecast: {title_suffix}")
    
    if is_overall:
        st.markdown(f"*Showing combined sales forecast for all {unique_categories} categories*")
    else:
        st.markdown(f"*Showing detailed sales forecast for {selected_category} category*")
    
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_demand:,.0f}</div>
            <div class="metric-label">Total 12-Week Demand</div>
            <div class="metric-sub">Units</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${total_revenue:,.0f}</div>
            <div class="metric-label">Total Revenue</div>
            <div class="metric-sub">Estimated</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{avg_weekly_demand:,.0f}</div>
            <div class="metric-label">Avg Weekly Demand</div>
            <div class="metric-sub">Units/week</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{max_weekly_demand:,.0f}</div>
            <div class="metric-label">Peak Weekly Demand</div>
            <div class="metric-sub">Week {peak_week} ({peak_month})</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col5:
        growth_color = "#28a745" if growth_pct >= 0 else "#dc3545"
        growth_icon = "📈" if growth_pct >= 0 else "📉"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:{growth_color}">{growth_icon} {growth_pct:+.1f}%</div>
            <div class="metric-label">Growth Trend</div>
            <div class="metric-sub">{growth_trend}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col6:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{unique_categories}</div>
            <div class="metric-label">Categories</div>
            <div class="metric-sub">Included</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    # ==========================================================
    # SECTION 2: 12-WEEK FORECAST CHART
    # ==========================================================
    
    st.markdown(f"## 📈 12-Week Sales Trend{f' - {selected_category}' if not is_overall else ''}")
    
    # Create figure with line chart showing sales trend
    fig = go.Figure()
    
    # Add area chart for better visualization
    fig.add_trace(go.Scatter(
        x=forecast_filtered["forecast_week_num"],
        y=forecast_filtered["Predicted_Quantity"],
        mode="lines+markers",
        name="Demand Forecast",
        line=dict(color="#1f77b4", width=3),
        fill="tozeroy",
        fillcolor="rgba(31, 119, 180, 0.2)",
        marker=dict(
            size=14,
            color=forecast_filtered["Predicted_Quantity"],
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title="Demand", x=1.02),
            line=dict(color="white", width=2)
        ),
        text=forecast_filtered["Month_Year"],
        hovertemplate="<b>Week %{x}</b><br>" +
                      "Month: %{text}<br>" +
                      "Predicted Demand: %{y:,.0f} units<br>" +
                      "<extra></extra>"
    ))
    
    # Add bar chart for demand volume
    fig.add_trace(go.Bar(
        x=forecast_filtered["forecast_week_num"],
        y=forecast_filtered["Predicted_Quantity"],
        name="Demand Volume",
        marker_color="rgba(31, 119, 180, 0.15)",
        opacity=0.5,
        yaxis="y",
        text=forecast_filtered["Month_Year"],
        hovertemplate="<b>Week %{x}</b><br>" +
                      "Month: %{text}<br>" +
                      "Demand: %{y:,.0f} units<br>" +
                      "<extra></extra>"
    ))
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=f"12-Week Demand Forecast{f' - {selected_category}' if not is_overall else ''}",
            font=dict(size=20)
        ),
        xaxis=dict(
            title="Week Number",
            tickmode="linear",
            tick0=1,
            dtick=1,
            range=[0.5, 12.5],
            gridcolor="lightgray",
            showgrid=True
        ),
        yaxis=dict(
            title="Predicted Demand (Units)",
            gridcolor="lightgray",
            showgrid=True
        ),
        hovermode="x unified",
        height=500,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        barmode="overlay",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    
    # Add month/year annotations
    month_positions = {}
    for idx, row in forecast_filtered.iterrows():
        month_year = row["Month_Year"]
        week = row["forecast_week_num"]
        if month_year not in month_positions:
            month_positions[month_year] = week
    
    # Add month annotations at top of chart
    y_max = forecast_filtered["Predicted_Quantity"].max()
    y_range = forecast_filtered["Predicted_Quantity"].max() - forecast_filtered["Predicted_Quantity"].min()
    y_range = y_range if y_range > 0 else 100
    y_position = y_max + (y_range * 0.08)
    
    for month, week in month_positions.items():
        fig.add_annotation(
            x=week,
            y=y_position,
            text=month,
            showarrow=False,
            font=dict(size=11, color="#444", weight="bold"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#ddd",
            borderwidth=1,
            borderpad=4
        )
    
    # Add vertical lines for month boundaries
    month_weeks = list(month_positions.values())
    for week in month_weeks[1:]:
        fig.add_vline(
            x=week - 0.5,
            line_width=1,
            line_dash="dash",
            line_color="rgba(128, 128, 128, 0.3)"
        )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # ==========================================================
    # SECTION 3: WEEKLY FORECAST TABLE
    # ==========================================================
    
    st.markdown("## 📋 Weekly Forecast Details")
    
    # Create display table
    display_table = forecast_filtered.copy()
    display_table = display_table.sort_values(["product_category", "forecast_week_num"])
    display_table["Week"] = display_table["forecast_week_num"]
    display_table["Month"] = display_table["week_start"].dt.strftime("%B")
    display_table["Year"] = display_table["week_start"].dt.year
    display_table["Week Start"] = display_table["week_start"].dt.strftime("%Y-%m-%d")
    display_table["Predicted Demand"] = display_table["Predicted_Quantity"]
    
    # Add revenue column (using average price)
    display_table["Estimated Revenue"] = display_table["Predicted_Quantity"] * avg_price
    
    # Select columns to display
    display_cols = ["Week", "Month", "Year", "Week Start", "Predicted Demand", "Estimated Revenue"]
    if is_overall:
        display_cols = ["product_category"] + display_cols
    
    # Format currency
    display_table["Estimated Revenue"] = display_table["Estimated Revenue"].apply(lambda x: f"${x:,.0f}")
    
    st.dataframe(
        display_table[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Predicted Demand": st.column_config.NumberColumn(
                "Predicted Demand",
                help="Forecasted demand in units",
                format="%d"
            ),
            "Estimated Revenue": st.column_config.TextColumn(
                "Estimated Revenue",
                help="Estimated revenue based on average price"
            )
        }
    )
    
    st.divider()
    
    # ==========================================================
    # SECTION 4: 3-MONTH REQUIREMENT
    # ==========================================================
    
    st.markdown("## 📦 Next 3-Month Quantity Requirement")
    
    # Create month mapping
    def get_month_name(week):
        if week <= 4:
            return "Month 1 (Weeks 1-4)"
        elif week <= 8:
            return "Month 2 (Weeks 5-8)"
        else:
            return "Month 3 (Weeks 9-12)"
    
    # Add month columns
    forecast_filtered["Month Group"] = forecast_filtered["forecast_week_num"].apply(get_month_name)
    
    # Aggregate by month
    monthly_requirement = (
        forecast_filtered
        .groupby(["product_category", "Month Group"])["Predicted_Quantity"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )
    
    # Ensure all month columns exist
    for month in ["Month 1 (Weeks 1-4)", "Month 2 (Weeks 5-8)", "Month 3 (Weeks 9-12)"]:
        if month not in monthly_requirement.columns:
            monthly_requirement[month] = 0
    
    monthly_requirement["Total Requirement"] = (
        monthly_requirement["Month 1 (Weeks 1-4)"] + 
        monthly_requirement["Month 2 (Weeks 5-8)"] + 
        monthly_requirement["Month 3 (Weeks 9-12)"]
    )
    
    # ==========================================================
    # 3-MONTH METRICS
    # ==========================================================
    
    col1, col2, col3, col4 = st.columns(4)
    
    total_month1 = monthly_requirement["Month 1 (Weeks 1-4)"].sum()
    total_month2 = monthly_requirement["Month 2 (Weeks 5-8)"].sum()
    total_month3 = monthly_requirement["Month 3 (Weeks 9-12)"].sum()
    total_all = monthly_requirement["Total Requirement"].sum()
    total_revenue_all = total_all * avg_price
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_month1:,.0f}</div>
            <div class="metric-label">Month 1 Requirement</div>
            <div class="metric-sub">Weeks 1-4</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_month2:,.0f}</div>
            <div class="metric-label">Month 2 Requirement</div>
            <div class="metric-sub">Weeks 5-8</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_month3:,.0f}</div>
            <div class="metric-label">Month 3 Requirement</div>
            <div class="metric-sub">Weeks 9-12</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${total_revenue_all:,.0f}</div>
            <div class="metric-label">Total Revenue</div>
            <div class="metric-sub">3-Month Total</div>
        </div>
        """, unsafe_allow_html=True)
    
    # ==========================================================
    # 3-MONTH CHART
    # ==========================================================
    
    # Prepare data for chart
    chart_data_3m = monthly_requirement.melt(
        id_vars=["product_category"],
        value_vars=["Month 1 (Weeks 1-4)", "Month 2 (Weeks 5-8)", "Month 3 (Weeks 9-12)"],
        var_name="Month Period",
        value_name="Demand"
    )
    
    fig3 = px.bar(
        chart_data_3m,
        x="product_category",
        y="Demand",
        color="Month Period",
        title=f"3-Month Demand Requirement{f' - {selected_category}' if not is_overall else ''}",
        labels={
            "product_category": "Category",
            "Demand": "Required Quantity (Units)",
            "Month Period": "Period"
        },
        barmode="group",
        height=450,
        color_discrete_sequence=["#1f77b4", "#ff7f0e", "#2ca02c"],
        text_auto=True
    )
    
    fig3.update_layout(
        hovermode="x unified",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        title=dict(font=dict(size=18))
    )
    
    st.plotly_chart(fig3, use_container_width=True)
    
    # ==========================================================
    # 3-MONTH TABLE
    # ==========================================================
    
    st.markdown("### 📋 Detailed Monthly Requirement")
    
    # Format table for display
    display_3m = monthly_requirement.copy()
    for col in ["Month 1 (Weeks 1-4)", "Month 2 (Weeks 5-8)", "Month 3 (Weeks 9-12)", "Total Requirement"]:
        if col in display_3m.columns:
            display_3m[col] = display_3m[col].apply(lambda x: f"{x:,.0f}")
    
    st.dataframe(
        display_3m,
        use_container_width=True,
        hide_index=True
    )
    
    st.divider()
    
    # ==========================================================
    # SECTION 5: DOWNLOAD OPTIONS
    # ==========================================================
    
    st.markdown("## 📥 Download Reports")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Add revenue to forecast for download
        download_forecast = forecast_filtered.copy()
        download_forecast["Estimated Revenue"] = download_forecast["Predicted_Quantity"] * avg_price
        forecast_csv = download_forecast.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download 12-Week Forecast",
            forecast_csv,
            f"12_week_forecast_{selected_category.replace(' ', '_') if not is_overall else 'all_categories'}.csv",
            "text/csv",
            use_container_width=True
        )
    
    with col2:
        monthly_csv = monthly_requirement.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download 3-Month Requirement",
            monthly_csv,
            f"3_month_requirement_{selected_category.replace(' ', '_') if not is_overall else 'all_categories'}.csv",
            "text/csv",
            use_container_width=True
        )
    
    # ==========================================================
    # SECTION 6: DATA SUMMARY
    # ==========================================================
    
    with st.expander("📋 Data Summary & Feature Details", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Historical Data")
            if fe_temp is not None and hasattr(fe_temp, 'df') and fe_temp.df is not None:
                st.metric("Total Rows", f"{len(fe_temp.df):,}")
                st.metric("Unique Categories", len(fe_temp.df["product_category"].unique()))
                st.metric("Date Range", f"{fe_temp.df['purchase_date'].min().date()} to {fe_temp.df['purchase_date'].max().date()}")
            else:
                st.info("No historical data available")
        
        with col2:
            st.markdown("#### 🔮 Forecast Data")
            st.metric("Forecast Weeks", "12")
            st.metric("Total Forecast Demand", f"{forecast_filtered['Predicted_Quantity'].sum():,.0f}")
            if is_overall:
                st.metric("Categories Forecasted", unique_categories)
            else:
                st.metric("Category", selected_category)
        
        st.markdown("#### 🛠️ Features Used in Model")
        st.markdown("""
        | Feature Type | Features |
        |--------------|----------|
        | **Time Features** | year, week_of_year, month, quarter |
        | **Lag Features** | lag_qty_1, lag_qty_2, lag_qty_3, lag_qty_4, lag_qty_8, lag_qty_12 |
        | **Rolling Statistics** | rolling_mean_4, rolling_mean_12, rolling_std_4, rolling_std_12 |
        | **Price Features** | unit_price, lag_price_1, lag_price_2 |
        | **Derived Features** | price_change, qty_growth |
        """)