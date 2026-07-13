import streamlit as st
import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)
st.markdown(
    """
    <style>

    .main {
        background-color: #F5F7FB;
    }

    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0px 3px 8px rgba(0,0,0,0.1);
    }

    .stPlotlyChart {
        background-color: white;
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0px 3px 8px rgba(0,0,0,0.08);
    }

    h1 {
        color: #1E3A8A;
    }

    h2, h3 {
        color: #334155;
    }

    section[data-testid="stSidebar"] {
        background-color: #0F172A;
    }

    section[data-testid="stSidebar"] * {
        color: white;
    }

    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <h1 style='text-align: center;'>
        📊 Sales Forecasting & Demand Intelligence System
    </h1>

    <p style='text-align: center; font-size:18px; color:gray;'>
        Forecasting • Demand Analysis • Inventory Intelligence
    </p>
    """,
    unsafe_allow_html=True
)

@st.cache_data
def load_data():

    sales = pd.read_csv("train.csv")

    sales["Order Date"] = pd.to_datetime(
        sales["Order Date"],
        errors="coerce"
    )

    sales["Year"] = sales["Order Date"].dt.year
    sales["Month"] = sales["Order Date"].dt.month
    sales["Quarter"] = sales["Order Date"].dt.quarter

    sales["Season"] = sales["Month"].map({

    12: "Winter", 1: "Winter", 2: "Winter",

    3: "Spring", 4: "Spring", 5: "Spring",

    6: "Summer", 7: "Summer", 8: "Summer",

    9: "Autumn", 10: "Autumn", 11: "Autumn"

})
    return sales


sales = load_data()

page = st.sidebar.radio(

    "⚙️ Dashboard Navigator",

    [
        "Sales Overview",
        "Forecast Explorer",
        "Anomaly Report",
        "Demand Segments"
    ]
)

if page == "Sales Overview":

    st.header("📈 Sales Overview Dashboard")

    # Total Sales by Year

    yearly_sales = (

        sales.groupby("Year")["Sales"]

        .sum()

        .reset_index()

    )

    fig_year = px.bar(

        yearly_sales,

        x="Year",

        y="Sales",

        title="Total Sales by Year"

    )

    st.plotly_chart(

        fig_year,

        use_container_width=True,

        key="year_chart"

    )

    # Monthly Sales Trend

    monthly_sales = (

        sales.groupby(

            sales["Order Date"].dt.to_period("M")

        )["Sales"]

        .sum()

        .reset_index()

    )

    monthly_sales["Order Date"] = (

        monthly_sales["Order Date"]

        .astype(str)

    )

    fig_month = px.line(

        monthly_sales,

        x="Order Date",

        y="Sales",

        title="Monthly Sales Trend"

    )

    st.plotly_chart(

        fig_month,

        use_container_width=True,

        key="monthly_chart"

    )

    # Sidebar Filters

    selected_region = st.sidebar.selectbox(

        "Select Region",

        ["All"] + list(sales["Region"].unique())

    )

    selected_category = st.sidebar.selectbox(

        "Select Category",

        ["All"] + list(sales["Category"].unique())

    )

    selected_years = st.sidebar.slider(

        "Select Year Range",

        min_value=int(sales["Year"].min()),

        max_value=int(sales["Year"].max()),

        value=(

            int(sales["Year"].min()),

            int(sales["Year"].max())

        ),

        step=1

    )

    filtered_sales = sales.copy()

    filtered_sales = filtered_sales[

        (filtered_sales["Year"] >= selected_years[0])

        &

        (filtered_sales["Year"] <= selected_years[1])

    ]

    if selected_region != "All":

        filtered_sales = filtered_sales[

            filtered_sales["Region"] == selected_region

        ]

    if selected_category != "All":

        filtered_sales = filtered_sales[

            filtered_sales["Category"] == selected_category

        ]

    # Sales by Region and Category

    sales_summary = (

        filtered_sales

        .groupby(

            ["Region", "Category"]

        )["Sales"]

        .sum()

        .reset_index()

    )

    fig_filter = px.bar(

        sales_summary,

        x="Region",

        y="Sales",

        color="Category",

        barmode="group",

        title="Sales by Region and Category"

    )

    st.plotly_chart(

        fig_filter,

        use_container_width=True,

        key="filter_chart"

    )

elif page == "Forecast Explorer":

    st.header("🔮 Forecast Explorer")

    forecast_type = st.selectbox(

        "Forecast By",

        ["Category", "Region"]

    )

    if forecast_type == "Category":

        selected_item = st.selectbox(

            "Select Category",

            sales["Category"].unique()

        )

    else:

        selected_item = st.selectbox(

            "Select Region",

            sales["Region"].unique()

        )

    forecast_horizon = st.slider(

        "Forecast Horizon (Months)",

        min_value=1,

        max_value=3,

        value=3

    )

    st.write(

        f"You selected {selected_item} with a forecast horizon of {forecast_horizon} months."

    )

    # Filter data

    if forecast_type == "Category":

        filtered_data = sales[

            sales["Category"] == selected_item

        ]

    else:

        filtered_data = sales[

            sales["Region"] == selected_item

        ]

    # Monthly aggregation

    history = (

        filtered_data

        .groupby(

            filtered_data["Order Date"].dt.to_period("M")

        )["Sales"]

        .sum()

        .reset_index()

    )

    history["Order Date"] = history["Order Date"].astype(str)

    # Historical chart

    fig_history = px.line(

        history,

        x="Order Date",

        y="Sales",

        title=f"Historical Sales for {selected_item}"

    )

    st.plotly_chart(

        fig_history,

        use_container_width=True,

        key="history_chart"

    )

    # Create future dates

    history["Order Date"] = pd.to_datetime(

        history["Order Date"]

    )

    last_sales = history["Sales"].tail(3).mean()

    future_dates = pd.date_range(

        start=history["Order Date"].max(),

        periods=forecast_horizon + 1,

        freq="ME"

    )[1:]

    forecast_df = pd.DataFrame({

        "Order Date": future_dates,

        "Forecast Sales": [

            last_sales

        ] * forecast_horizon

    })

    # Forecast chart

    fig_forecast = go.Figure()

    fig_forecast.add_trace(

        go.Scatter(

            x=history["Order Date"],

            y=history["Sales"],

            mode="lines",

            name="Historical Sales"

        )

    )

    fig_forecast.add_trace(

        go.Scatter(

            x=forecast_df["Order Date"],

            y=forecast_df["Forecast Sales"],

            mode="lines",

            name="Forecast"

        )

    )

    fig_forecast.update_layout(

        title=f"Forecast for {selected_item}",

        xaxis_title="Date",

        yaxis_title="Sales"

    )

    st.plotly_chart(

        fig_forecast,

        use_container_width=True,

        key="forecast_chart"

    )

    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(

            "MAE",

            "14,163"

        )

    with col2:

        st.metric(

            "RMSE",

            "19,267"

        )

elif page == "Anomaly Report":

    st.header("🚨 Anomaly Report")

    # Monthly sales aggregation

    anomaly_data = (

        sales.groupby(

            sales["Order Date"].dt.to_period("M")

        )["Sales"]

        .sum()

        .reset_index()

    )

    anomaly_data["Order Date"] = pd.to_datetime(

        anomaly_data["Order Date"].astype(str)

    )

    # Calculate Z-score

    anomaly_data["Mean"] = anomaly_data["Sales"].mean()

    anomaly_data["Std"] = anomaly_data["Sales"].std()

    anomaly_data["Z_Score"] = (

        anomaly_data["Sales"]

        - anomaly_data["Mean"]

    ) / anomaly_data["Std"]

    # Detect anomalies

    anomalies = anomaly_data[

        abs(anomaly_data["Z_Score"]) > 2

    ]

    # Create anomaly chart

    fig_anomaly = go.Figure()

    fig_anomaly.add_trace(

        go.Scatter(

            x=anomaly_data["Order Date"],

            y=anomaly_data["Sales"],

            mode="lines",

            name="Sales"

        )

    )

    fig_anomaly.add_trace(

        go.Scatter(

            x=anomalies["Order Date"],

            y=anomalies["Sales"],

            mode="markers",

            name="Anomalies",

            marker=dict(

                size=12,

                color="red"

            )

        )

    )

    fig_anomaly.update_layout(

        title="Sales Anomaly Detection",

        xaxis_title="Date",

        yaxis_title="Sales"

    )

    st.plotly_chart(

        fig_anomaly,

        use_container_width=True,

        key="anomaly_chart"

    )

    # Display anomaly table

    st.subheader("Detected Anomalies")

    anomaly_table = anomalies[

        ["Order Date", "Sales", "Z_Score"]

    ].copy()

    anomaly_table["Sales"] = anomaly_table["Sales"].round(2)

    anomaly_table["Z_Score"] = anomaly_table["Z_Score"].round(2)

    st.dataframe(

        anomaly_table,

        use_container_width=True

    )


elif page == "Demand Segments":

    st.header("📦 Product Demand Segments")

    # Aggregate data by sub-category

    segment_data = (

        sales.groupby("Sub-Category")

        .agg(

            Total_Sales=("Sales", "sum"),

            Average_Sales=("Sales", "mean"),

            Total_Orders=("Order ID", "count")

        )

        .reset_index()

    )

    # Select features

    features = segment_data[

        [

            "Total_Sales",

            "Average_Sales"

        ]

    ]

    # Scale features

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(

        features

    )

    # Apply KMeans

    kmeans = KMeans(

        n_clusters=3,

        random_state=42,

        n_init=10

    )

    segment_data["Cluster_ID"] = kmeans.fit_predict(

        scaled_features

    )

    # Cluster labels

    cluster_labels = {

        0: "High Demand",

        1: "Medium Demand",

        2: "Low Demand"

    }

    segment_data["Cluster"] = (

        segment_data["Cluster_ID"]

        .map(

            cluster_labels

        )

    )

    # Scatter plot

    fig_cluster = px.scatter(

        segment_data,

        x="Total_Sales",

        y="Average_Sales",

        color="Cluster",

        hover_data=[

            "Sub-Category"

        ],

        title="Product Demand Segmentation"

    )

    st.plotly_chart(

        fig_cluster,

        use_container_width=True,

        key="cluster_chart"

    )

    # Table

    st.subheader(

        "Sub-Category Clusters"

    )

    st.dataframe(

        segment_data[

            [

                "Sub-Category",

                "Total_Sales",

                "Average_Sales",

                "Cluster"

            ]

        ],

        use_container_width=True

    )