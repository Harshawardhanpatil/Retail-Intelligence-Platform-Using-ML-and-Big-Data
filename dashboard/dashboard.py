import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
from datetime import datetime, timedelta
from collections import Counter

# --------------- CONFIG ---------------
API_BASE = "http://192.168.56.101:8000"

# --------------- PAGE SETUP ---------------
st.set_page_config(
    page_title="Retail Intelligence Platform",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------- CUSTOM CSS ---------------
st.markdown("""
<style>
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border-radius: 12px;
        padding: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 4px rgba(0,0,0,0.04);
    }
    div[data-testid="stMetric"] label {
        color: #1e293b !important;
        font-weight: 600;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-size: 1.8rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# --------------- SIDEBAR ---------------
st.sidebar.title("🛒 Retail Intelligence")
page = st.sidebar.radio(
    "Navigation",
    ["📊 Sales Overview", "📈 Demand Forecast", "🚨 Live Alerts",
     "📋 Live Metrics", "🚚 Delay Prediction"]
)

# ================================================================
# PAGE 1 – SALES OVERVIEW
# ================================================================
if page == "📊 Sales Overview":
    st.title("Daily Sales Overview")
    st.markdown("The platform contains historical data (2016‑2020) and live streaming data (2026‑present).")

    col1, col2, col3 = st.columns(3)
    with col1:
        preset = st.selectbox("Quick Range", [
            "Last 7 days (streaming)",
            "Last 30 days (streaming)",
            "Historical 2016", "Historical 2017", "Historical 2018",
            "Historical 2019", "Historical 2020",
            "All streaming data (2026)", "Custom"
        ])
    with col2:
        if preset == "Custom":
            start_date = st.date_input("Start date", value=datetime.today() - timedelta(days=30))
            end_date = st.date_input("End date", value=datetime.today())
        else:
            start_date = None
            end_date = None
    with col3:
        category = st.text_input("Category (optional)", placeholder="e.g. electronics")

    params = {}
    if preset == "Last 7 days (streaming)":
        params["days"] = 7
    elif preset == "Last 30 days (streaming)":
        params["days"] = 30
    elif preset.startswith("Historical"):
        year = preset.split()[-1]
        params["start_date"] = f"{year}-01-01"
        params["end_date"] = f"{year}-12-31"
    elif preset == "All streaming data (2026)":
        params["start_date"] = "2026-06-01"
        params["end_date"] = datetime.today().strftime("%Y-%m-%d")
    elif preset == "Custom" and start_date and end_date:
        params["start_date"] = start_date.strftime("%Y-%m-%d")
        params["end_date"] = end_date.strftime("%Y-%m-%d")
    else:
        params["days"] = 30
    if category:
        params["category"] = category

    with st.spinner("Loading sales data…"):
        resp = requests.get(f"{API_BASE}/api/sales/overview", params=params)

    if resp.status_code == 200 and resp.json():
        df = pd.DataFrame(resp.json())
        if not df.empty:
            df["sale_date"] = pd.to_datetime(df["sale_date"])
            df = df.sort_values("sale_date")
            df = df.rename(columns={"sum(total_revenue)": "total_revenue", "sum(num_orders)": "num_orders"})

            total_revenue = df["total_revenue"].sum()
            total_orders = int(df["num_orders"].sum())
            avg_daily_rev = df["total_revenue"].mean()

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Revenue", f"${total_revenue:,.0f}")
            c2.metric("Total Orders", f"{total_orders:,}")
            c3.metric("Avg Daily Revenue", f"${avg_daily_rev:,.0f}")

            fig_rev = px.line(df, x="sale_date", y="total_revenue", title="Daily Revenue", markers=True)
            fig_rev.update_layout(template="plotly_white", hovermode="x unified")
            st.plotly_chart(fig_rev, use_container_width=True)

            fig_ord = px.bar(df, x="sale_date", y="num_orders", title="Daily Orders")
            fig_ord.update_layout(template="plotly_white")
            st.plotly_chart(fig_ord, use_container_width=True)

            with st.expander("View raw data"):
                st.dataframe(df, use_container_width=True)
        else:
            st.info("No data found for the selected period.")
    else:
        st.error("Could not load sales data. Is the backend running?")

# ================================================================
# PAGE 2 – DEMAND FORECAST
# ================================================================
elif page == "📈 Demand Forecast":
    st.title("12‑Week Demand Forecast")
    st.markdown("Per‑category weekly predictions with confidence bands.")

    with st.spinner("Loading forecast…"):
        resp = requests.get(f"{API_BASE}/api/forecast/demand")
    if resp.status_code == 200 and resp.json():
        df = pd.DataFrame(resp.json())
        if not df.empty and "error" not in df.columns:
            df["ds"] = pd.to_datetime(df["ds"])
            categories = sorted(df["category_english"].unique())
            selected_cat = st.selectbox("Choose a product category", categories)
            cat_df = df[df["category_english"] == selected_cat].copy()

            st.metric("Total Predicted Quantity (12 weeks)", f"{cat_df['yhat'].sum():,.0f}")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=cat_df["ds"], y=cat_df["yhat"], mode="lines+markers",
                                     name="Predicted", line=dict(width=3)))
            fig.add_trace(go.Scatter(
                x=pd.concat([cat_df["ds"], cat_df["ds"][::-1]]),
                y=pd.concat([cat_df["yhat_lower"], cat_df["yhat_upper"][::-1]]),
                fill="toself", fillcolor="rgba(99, 102, 241, 0.15)",
                line=dict(color="rgba(0,0,0,0)"), name="Confidence Band"
            ))
            fig.update_layout(title=f"Demand Forecast – {selected_cat}", xaxis_title="Week",
                              yaxis_title="Predicted Quantity", template="plotly_white", hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("View raw forecast data"):
                st.dataframe(cat_df, use_container_width=True)
        else:
            st.info("Forecast file is empty or an error occurred.")
    else:
        st.warning("Forecast file not yet generated. Run the Prophet notebook first.")

# ================================================================
# PAGE 3 – LIVE ALERTS (interactive filtering + auto‑refresh)
# ================================================================
elif page == "🚨 Live Alerts":
    st.title("Live Anomaly Alerts")
    st.markdown("Real‑time alerts from the streaming pipeline.")

    auto_refresh = st.checkbox("Auto‑refresh every 10 seconds", value=True)

    # Initialize session state for filter
    if "selected_alert_type" not in st.session_state:
        st.session_state.selected_alert_type = "All"

    def fetch_and_display():
        resp = requests.get(f"{API_BASE}/api/alerts", params={"limit": 100})
        if resp.status_code == 200:
            alerts = resp.json()
            if alerts:
                type_counts = Counter(a.get("type", "unknown") for a in alerts)

                st.markdown("### Alert Type Summary (click to filter)")
                cols = st.columns(len(type_counts) + 1)
                if cols[0].button("ALL", use_container_width=True):
                    st.session_state.selected_alert_type = "All"

                colors_map = {"amount": "#ef4444", "first_order_high_value": "#f59e0b",
                              "velocity": "#3b82f6", "geo_velocity": "#8b5cf6",
                              "off_hours": "#06b6d4", "freight_mismatch": "#84cc16"}
                for i, (typ, cnt) in enumerate(type_counts.items()):
                    color = colors_map.get(typ, "#64748b")
                    if cols[i+1].button(f"{typ.upper()}\n{cnt}", use_container_width=True):
                        st.session_state.selected_alert_type = typ

                selected = st.session_state.selected_alert_type
                filtered = alerts if selected == "All" else [a for a in alerts if a.get("type") == selected]

                st.markdown("---")
                high = [a for a in filtered if a.get("score", 0) > 1.0]
                if high:
                    st.markdown("### 🚨 Latest High‑Severity Alert")
                    top = high[0]
                    st.error(f"**{top.get('type','').upper()}** – {top.get('details','')}\nOrder ID: `{top.get('order_id','')}`")

                st.markdown("### All Recent Alerts" if selected == "All" else f"### Alerts: {selected.upper()}")
                if filtered:
                    for alert in filtered[:30]:
                        typ = alert.get("type", "unknown")
                        details = alert.get("details", "")
                        order_id = alert.get("order_id", "")
                        score = alert.get("score", 0)
                        color = "#ef4444" if score > 1.0 else "#3b82f6"
                        st.markdown(f"""
                        <div style="border-left:4px solid {color}; padding:10px 15px; margin:8px 0; background:#f8fafc; border-radius:6px;">
                            <b style="color:{color}">{typ.upper()}</b> &nbsp; | &nbsp;
                            Order <code>{order_id}</code><br>
                            <span style="color:#64748b; font-size:0.9rem;">{details}</span>
                        </div>""", unsafe_allow_html=True)
                else:
                    st.info(f"No alerts of type '{selected}' found.")
            else:
                st.info("No anomalies yet.")
        else:
            st.error("Could not fetch alerts from backend.")

    fetch_and_display()

    if auto_refresh:
        time.sleep(10)
        st.rerun()

# ================================================================
# PAGE 4 – LIVE METRICS
# ================================================================
elif page == "📋 Live Metrics":
    st.title("Live Streaming Metrics")
    st.markdown("Real‑time counters from the speed layer (Redis).")

    auto_refresh = st.checkbox("Auto‑refresh every 10 seconds", value=True)

    with st.spinner("Fetching live metrics…"):
        resp = requests.get(f"{API_BASE}/api/aggregates")

    if resp.status_code == 200:
        data = resp.json()
        today = data.get("date", datetime.now().strftime("%Y-%m-%d"))
        orders = data.get("total_orders", 0)
        revenue = data.get("total_revenue", 0)

        c1, c2 = st.columns(2)
        c1.metric(label=f"📦 Orders Today ({today})", value=f"{orders:,}")
        c2.metric(label=f"💰 Revenue Today ({today})", value=f"${revenue:,.2f}")

        fig = go.Figure(go.Indicator(mode="number+gauge", value=orders, title={"text": "Orders Today"},
                                     gauge={"axis": {"range": [0, max(orders * 2, 100)]}},
                                     number={"font": {"size": 48}}))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.error("Could not fetch live metrics. Is the streaming pipeline running?")

    if auto_refresh:
        time.sleep(10)
        st.rerun()

# ================================================================
# PAGE 5 – SHIPMENT DELAY PREDICTION
# ================================================================
elif page == "🚚 Delay Prediction":
    st.title("Shipment Delay Prediction")
    st.markdown("Predict how many days a shipment will be early or late, based on order and product characteristics.")

    col1, col2, col3 = st.columns(3)
    with col1:
        estimated_delivery = st.number_input("Estimated delivery (days)", min_value=1, value=10, max_value=60)
        product_weight = st.number_input("Product weight (grams)", min_value=10, value=500, max_value=50000)
        total_items = st.number_input("Total items in order", min_value=1, value=1, max_value=20)
    with col2:
        seller_state = st.selectbox("Seller state", ["SP","RJ","MG","RS","PR","BA","PE","CE","AM","PA","SC","GO","DF","MT","MS","ES","AL","PB","RN","SE","PI","MA","TO","RO","AC","AP","RR","Outro"])
        customer_state = st.selectbox("Customer state", ["SP","RJ","MG","RS","PR","BA","PE","CE","AM","PA","SC","GO","DF","MT","MS","ES","AL","PB","RN","SE","PI","MA","TO","RO","AC","AP","RR","Outro"])
    with col3:
        is_weekend = st.selectbox("Weekend order?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        purchase_month = st.slider("Purchase month", 1, 12, 7)
        purchase_hour = st.slider("Purchase hour", 0, 23, 14)
        purchase_weekday = st.slider("Purchase weekday (1=Sun)", 1, 7, 3)

    if st.button("Predict Delay"):
        params = {
            "estimated_delivery_days": estimated_delivery,
            "product_weight_g": product_weight,
            "is_weekend_order": is_weekend,
            "seller_state": seller_state,
            "customer_state": customer_state,
            "total_items_in_order": total_items,
            "purchase_month": purchase_month,
            "purchase_weekday": purchase_weekday,
            "purchase_hour": purchase_hour
        }
        with st.spinner("Predicting…"):
            resp = requests.get(f"{API_BASE}/api/predict/delay", params=params)
        if resp.status_code == 200:
            result = resp.json()
            if "error" not in result:
                days = result["predicted_delay_days"]
                status = result["status"]
                color = "green" if days <= 0 else "orange" if days <= 2 else "red"
                st.markdown(f"### Predicted Delay: <span style='color:{color}'>{days:.1f} days</span>", unsafe_allow_html=True)
                st.markdown(f"**Status:** {status}")
                if days <= 0:
                    st.success("This shipment is expected to arrive on time or early.")
                elif days <= 2:
                    st.warning("Slight delay expected. Monitor the shipment.")
                else:
                    st.error("High risk of delay! Consider priority logistics.")
            else:
                st.error(result["error"])
        else:
            st.error("Prediction failed. Is the backend running?")

# --------------- FOOTER ---------------
st.sidebar.markdown("---")
st.sidebar.caption(f"Last update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")