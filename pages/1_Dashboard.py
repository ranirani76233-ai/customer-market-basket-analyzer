
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import re
from pathlib import Path

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="BasketIQ | Retail Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Retail Analytics Dashboard")
st.caption("Customer Market Basket Analyzer | BasketIQ")

# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    project_dir = Path(__file__).resolve().parent.parent

    possible_files = [
        project_dir / "data" / "Assignment-1_Data.csv",
        project_dir / "data" / "Assignment-1_Data.csv.csv"
    ]

    data_path = next(
        (file for file in possible_files if file.exists()),
        None
    )

    if data_path is None:
        raise FileNotFoundError(
            "Dataset not found. Please check the data folder "
            "and the filename Assignment-1_Data.csv."
        )

    # Automatically detect CSV delimiter
    df = pd.read_csv(
        data_path,
        sep=None,
        engine="python",
        low_memory=False
    )

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df


try:
    df = load_data()

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()


# ==================================================
# CLEAN COLUMN NAMES
# ==================================================

df.columns = df.columns.astype(str).str.strip()


def normalize_column(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


column_map = {
    normalize_column(col): col
    for col in df.columns
}


def find_column(possible_names):

    for name in possible_names:
        key = normalize_column(name)

        if key in column_map:
            return column_map[key]

    return None


# ==================================================
# AUTO DETECT COLUMNS
# ==================================================

qty_col = find_column([
    "Quantity",
    "Qty"
])

price_col = find_column([
    "UnitPrice",
    "Price",
    "SellingPrice",
    "Unit Price"
])

date_col = find_column([
    "InvoiceDate",
    "Date",
    "TransactionDate"
])

customer_col = find_column([
    "CustomerID",
    "Customer_ID",
    "Customer"
])

product_col = find_column([
    "Description",
    "ItemName",
    "Item_Name",
    "Product"
])

bill_col = find_column([
    "InvoiceNo",
    "BillNo",
    "Invoice",
    "TransactionID"
])

country_col = find_column([
    "Country"
])


# ==================================================
# VALIDATE REQUIRED COLUMNS
# ==================================================

if not qty_col or not price_col:

    st.error(
        "Required columns are missing. "
        "Quantity and Price columns are needed to calculate revenue."
    )

    st.write("Available columns:", list(df.columns))
    st.stop()


# ==================================================
# DATA CLEANING
# ==================================================

df[qty_col] = pd.to_numeric(
    df[qty_col],
    errors="coerce"
)

df[price_col] = pd.to_numeric(
    df[price_col],
    errors="coerce"
)

if date_col:

    df[date_col] = pd.to_datetime(
        df[date_col],
        errors="coerce",
        dayfirst=True
    )

# Remove rows where quantity or price is unavailable
df = df.dropna(
    subset=[qty_col, price_col]
).copy()

# ==================================================
# REVENUE CALCULATION
# ==================================================

df["Revenue"] = (
    df[qty_col] * df[price_col]
)

if df.empty:
    st.error("No valid transaction records were found.")
    st.stop()


# ==================================================
# BUSINESS OVERVIEW
# ==================================================

st.subheader("💼 Business Overview")

col1, col2, col3, col4 = st.columns(4)

total_revenue = df["Revenue"].sum()

total_customers = (
    df[customer_col].nunique()
    if customer_col else 0
)

total_products = (
    df[product_col].nunique()
    if product_col else 0
)

total_transactions = (
    df[bill_col].nunique()
    if bill_col else 0
)

col1.metric(
    "Total Revenue",
    f"{total_revenue:,.2f}"
)

col2.metric(
    "Total Customers",
    f"{total_customers:,}"
)

col3.metric(
    "Total Products",
    f"{total_products:,}"
)

col4.metric(
    "Total Transactions",
    f"{total_transactions:,}"
)

st.divider()


# ==================================================
# REVENUE TREND
# ==================================================

if date_col:

    st.subheader("📈 Revenue Trend")

    trend_data = df.dropna(
        subset=[date_col]
    ).copy()

    if not trend_data.empty:

        trend_data["Month"] = (
            trend_data[date_col]
            .dt.to_period("M")
            .astype(str)
        )

        monthly = (
            trend_data.groupby("Month")["Revenue"]
            .sum()
            .reset_index()
        )

        fig = px.line(
            monthly,
            x="Month",
            y="Revenue",
            markers=True,
            title="Monthly Revenue"
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Revenue",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

else:
    st.info("Date column not available for revenue trend.")


# ==================================================
# TOP PRODUCTS AND CUSTOMERS
# ==================================================

col1, col2 = st.columns(2)


if product_col:

    with col1:

        st.subheader("🏆 Top 10 Products")

        top_products = (
            df.groupby(product_col)["Revenue"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            top_products,
            x="Revenue",
            y=product_col,
            orientation="h",
            title="Products by Revenue"
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


if customer_col:

    with col2:

        st.subheader("👑 Top 10 Customers")

        top_customers = (
            df.groupby(customer_col)["Revenue"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            top_customers,
            x=customer_col,
            y="Revenue",
            title="Customers by Revenue"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ==================================================
# COUNTRY ANALYSIS
# ==================================================

if country_col:

    st.subheader("🌍 Revenue by Country")

    country_sales = (
        df.groupby(country_col)["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )

    fig = px.bar(
        country_sales,
        x=country_col,
        y="Revenue",
        title="Top 15 Countries by Revenue"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==================================================
# PRODUCT PERFORMANCE
# ==================================================

if product_col:

    st.subheader("📦 Product Performance")

    product_perf = (
        df.groupby(product_col)
        .agg(
            Total_Quantity=(qty_col, "sum"),
            Total_Revenue=("Revenue", "sum")
        )
        .reset_index()
        .sort_values(
            "Total_Revenue",
            ascending=False
        )
        .head(20)
    )

    st.dataframe(
        product_perf,
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# CUSTOMER ANALYSIS
# ==================================================

if customer_col and bill_col:

    st.subheader("👥 Customer Analysis")

    customer_df = (
        df.groupby(customer_col)
        .agg(
            TotalSpend=("Revenue", "sum"),
            Orders=(bill_col, "nunique")
        )
        .reset_index()
    )

    fig = px.scatter(
        customer_df,
        x="Orders",
        y="TotalSpend",
        size="TotalSpend",
        hover_name=customer_col,
        title="Customer Spending vs Number of Orders"
    )

    fig.update_layout(
        xaxis_title="Number of Orders",
        yaxis_title="Total Spending"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        customer_df.sort_values(
            "TotalSpend",
            ascending=False
        ).head(20),
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# CORRELATION ANALYSIS
# ==================================================

st.subheader("🔥 Correlation Analysis")

numeric_df = df.select_dtypes(
    include=np.number
)

if len(numeric_df.columns) > 1:

    corr = numeric_df.corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        title="Correlation Between Numeric Variables"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

else:
    st.info("Not enough numeric columns for correlation analysis.")


# ==================================================
# QUANTITY AND REVENUE ANALYSIS
# ==================================================

st.subheader("📊 Quantity vs Revenue Analysis")

quantity_analysis = df.copy()

fig = px.scatter(
    quantity_analysis,
    x=qty_col,
    y="Revenue",
    title="Quantity vs Revenue",
    opacity=0.5,
    hover_data=[price_col]
)

fig.update_layout(
    xaxis_title="Quantity Sold",
    yaxis_title="Revenue"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ==================================================
# RAW DATA
# ==================================================

with st.expander("📋 View Dataset"):

    st.write(
        f"Total records: {len(df):,}"
    )

    st.dataframe(
        df.head(100),
        use_container_width=True
    )


# ==================================================
# DOWNLOAD DATASET
# ==================================================

csv = df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="⬇️ Download Processed Dataset",
    data=csv,
    file_name="BasketIQ_Retail_Data.csv",
    mime="text/csv"
)


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "BasketIQ | Customer Market Basket Analyzer | "
    "Retail Analytics Dashboard"
)
