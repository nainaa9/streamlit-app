import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from ydata_profiling import ProfileReport
import tempfile
import os
import streamlit.components.v1 as components
from io import BytesIO
from sklearn.linear_model import LinearRegression
from textwrap import dedent

# New imports for AI summarization
from pandas_summary import DataFrameSummary
from transformers import pipeline
import torch

st.set_page_config(page_title="AI Excel Analyzer", layout="wide")

# --- Inject CSS for styling ---
def local_css():
    st.markdown("""
    <style>
    body {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        background-color: #f9fafb;
        color: #222222;
    }
    .css-1d391kg {
        background-color: #3b82f6 !important;
        color: white;
        font-weight: bold;
    }
    .stButton>button {
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 16px;
        font-size: 16px;
        transition: background-color 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #1d4ed8;
        cursor: pointer;
    }
    .css-1v3fvcr {
        font-weight: 600 !important;
    }
    .streamlit-expanderHeader {
        font-weight: 600;
        font-size: 18px;
    }
    .download-button {
        background-color: #10b981 !important;
        border-radius: 6px !important;
        color: white !important;
        font-weight: bold !important;
    }
    </style>
    """, unsafe_allow_html=True)
local_css()

# --- Sidebar for file upload and options ---
st.sidebar.title("📂 Upload & Options")

uploaded_files = st.sidebar.file_uploader(
    "Upload Excel or CSV files",
    type=["xlsx", "xls", "csv"],
    accept_multiple_files=True
)

@st.cache_data
def load_excel(file) -> pd.DataFrame:
    try:
        if file.name.endswith(".csv"):
            return pd.read_csv(file)
        else:
            return pd.read_excel(file)
    except Exception as e:
        st.sidebar.error(f"Error reading {file.name}: {e}")
        return None

@st.cache_data(show_spinner=False)
def generate_profile(df):
    return ProfileReport(df, title="Excel Data Profiling Report", explorative=True)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned_df = df.copy()
    cleaned_df.columns = cleaned_df.columns.str.strip()
    for col in cleaned_df.columns:
        try:
            cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='ignore')
        except:
            pass
    for col in cleaned_df.columns:
        try:
            cleaned_df[col] = pd.to_datetime(cleaned_df[col], errors='ignore')
        except:
            pass
    for col in cleaned_df.select_dtypes(include='object').columns:
        cleaned_df[col] = cleaned_df[col].astype(str).str.strip().str.title()
    for col in cleaned_df.columns:
        if cleaned_df[col].isnull().sum() > 0:
            if cleaned_df[col].dtype == 'object':
                cleaned_df[col] = cleaned_df[col].fillna('Missing')
            elif np.issubdtype(cleaned_df[col].dtype, np.number):
                cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
            else:
                cleaned_df[col] = cleaned_df[col].fillna('Missing')
    if 'Profit' in cleaned_df.columns and 'Sales' in cleaned_df.columns:
        if np.issubdtype(cleaned_df['Profit'].dtype, np.number) and np.issubdtype(cleaned_df['Sales'].dtype, np.number):
            cleaned_df['Profit Margin'] = cleaned_df['Profit'] / (cleaned_df['Sales'] + 0.01)
    cleaned_df['AI_CLEANED_FLAG'] = True
    return cleaned_df

def plot_correlation_heatmap(df, numeric_cols):
    corr = df[numeric_cols].corr()
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale='RdBu_r',
        title="Correlation Heatmap"
    )
    return fig

def generate_future_insights(cleaned_df):
    category_cols = cleaned_df.select_dtypes(include='object').columns.tolist()
    numeric_cols = cleaned_df.select_dtypes(include=['number']).columns.tolist()
    date_cols = cleaned_df.select_dtypes(include=['datetime']).columns.tolist()
    charts_generated = 0
    max_charts = 3
    if 'Sales' in numeric_cols and category_cols:
        for cat_col in category_cols:
            if charts_generated >= max_charts:
                break
            fig = px.bar(cleaned_df, x=cat_col, y='Sales', color=cat_col, title=f"Sales by {cat_col}")
            st.plotly_chart(fig, use_container_width=True)
            charts_generated += 1
    if 'Profit' in numeric_cols and category_cols and charts_generated < max_charts:
        for cat_col in category_cols:
            if charts_generated >= max_charts:
                break
            fig = px.bar(cleaned_df, x=cat_col, y='Profit', color=cat_col, title=f"Profit by {cat_col}")
            st.plotly_chart(fig, use_container_width=True)
            charts_generated += 1
    if 'Sales' in numeric_cols and date_cols and charts_generated < max_charts:
        for date_col in date_cols:
            if charts_generated >= max_charts:
                break
            trend_df = cleaned_df.groupby(date_col)['Sales'].sum().reset_index()
            fig = px.line(trend_df, x=date_col, y='Sales', title="Sales Trend Over Time")
            st.plotly_chart(fig, use_container_width=True)
            charts_generated += 1
    if 'Segment' in category_cols and charts_generated < max_charts:
        seg_data = cleaned_df['Segment'].value_counts().reset_index()
        seg_data.columns = ['Segment', 'Count']
        fig = px.pie(seg_data, names='Segment', values='Count', title="Customer Segment Share")
        st.plotly_chart(fig, use_container_width=True)
        charts_generated += 1
    if charts_generated == 0:
        st.info("No suitable data found for generating multiple future insights.")

def generate_summary(df: pd.DataFrame):
    summary = ""
    if 'Sales' in df.columns and 'Profit' in df.columns:
        total_sales = df['Sales'].sum()
        total_profit = df['Profit'].sum()
        profit_margin = total_profit / (total_sales + 0.01)
        summary += f"📊 The dataset reports total sales of ₹{total_sales:,.0f} and a profit of ₹{total_profit:,.0f}, yielding a profit margin of {profit_margin:.2%}.\n"
    if 'Segment' in df.columns:
        top_segment = df['Segment'].value_counts().idxmax()
        summary += f"👥 The most frequent customer segment is *{top_segment}*.\n"
    return summary

def forecast_sales(df):
    if 'Sales' in df.columns and 'Order Date' in df.columns:
        df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
        df = df.dropna(subset=['Order Date', 'Sales'])
        df = df.sort_values('Order Date')
        df['DateOrdinal'] = df['Order Date'].map(pd.Timestamp.toordinal)
        X = df[['DateOrdinal']]
        y = df['Sales']
        model = LinearRegression().fit(X, y)
        future_dates = pd.date_range(start=df['Order Date'].max(), periods=30)
        future_ordinals = future_dates.map(pd.Timestamp.toordinal)
        future_preds = model.predict(future_ordinals.to_frame())
        forecast_df = pd.DataFrame({'Date': future_dates, 'Predicted Sales': future_preds})
        fig = px.line(forecast_df, x='Date', y='Predicted Sales', title="📈 30-Day Sales Forecast")
        st.plotly_chart(fig, use_container_width=True)

# --- Original AI summarization functions (kept but NOT used) ---
@st.cache_resource
def load_summarizer():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("summarization", model="facebook/bart-large-cnn", device=device)

def generate_text_summary(df: pd.DataFrame) -> str:
    dfs = DataFrameSummary(df)
    summary_text = dfs.summary().to_string()
    return summary_text

def generate_ai_summary(df: pd.DataFrame, summarizer) -> str:
    text_summary = generate_text_summary(df)
    max_length = 1024
    input_text = text_summary[:max_length]
    try:
        result = summarizer(input_text, max_length=150, min_length=50, do_sample=False)
        return result[0]['summary_text']
    except Exception as e:
        return f"Error generating AI summary: {e}"

# --- Optimized AI summarization functions (USED instead) ---
@st.cache_data(show_spinner=False)
def generate_text_summary_fast(df: pd.DataFrame) -> str:
    try:
        summary = "Data Summary:\n"
        summary += f"Columns: {', '.join(df.columns)}\n\n"
        summary += "Data Types:\n"
        summary += df.dtypes.to_string() + "\n\n"
        summary += "Missing Values:\n"
        summary += df.isnull().sum().to_string() + "\n\n"
        num_cols = df.select_dtypes(include='number').columns
        if len(num_cols) > 0:
            summary += "Numeric Columns Stats:\n"
            summary += df[num_cols].describe().to_string()
        else:
            summary += "No numeric columns for descriptive stats."
        return summary
    except Exception as e:
        return f"Error creating fast summary: {e}"

@st.cache_resource
def load_summarizer_optimized():
    device = 0 if torch.cuda.is_available() else -1
    try:
        return pipeline("summarization", model="facebook/bart-large-cnn", device=device)
    except Exception as e:
        st.warning(f"Could not load summarizer model: {e}")
        return None

def generate_ai_summary_optimized(df: pd.DataFrame, summarizer) -> str:
    if summarizer is None:
        return "Summarizer model not loaded."
    text_summary = generate_text_summary_fast(df)
    if not text_summary.strip():
        return "No data summary available for AI summarization."
    max_length = 1024
    input_text = text_summary[:max_length]
    try:
        result = summarizer(input_text, max_length=150, min_length=50, do_sample=False)
        return result[0]['summary_text']
    except Exception as e:
        return f"Error generating AI summary: {e}"

# --- Main Page ---
st.title("📊 AI Excel Analyzer with Multi-file Upload & Visual Insights")

if uploaded_files:
    datasets = {}
    for file in uploaded_files:
        df = load_excel(file)
        if df is not None:
            datasets[file.name] = df
    if datasets:
        selected_file = st.sidebar.selectbox("Select a file to analyze", list(datasets.keys()))
        df = datasets[selected_file]
        st.success(f"✅ Loaded file: {selected_file}")

        with st.expander("✏ Rename Columns"):
            new_col_names = {}
            for col in df.columns:
                new_name = st.text_input(f"Rename column '{col}'", value=col)
                new_col_names[col] = new_name
            if st.button("✅ Apply New Column Names"):
                df.rename(columns=new_col_names, inplace=True)
                st.success("Column names updated!")

        with st.expander("🧾 Data Preview & Info", expanded=True):
            st.dataframe(df.head())
            st.markdown(f"*Shape (rows, columns):* {df.shape}")
            st.markdown("*Columns:* " + ", ".join(df.columns))
            st.markdown("*Missing values per column:*")
            st.write(df.isnull().sum())
            st.markdown("*Basic Statistics:*")
            try:
                st.write(df.describe(include='all'))
            except Exception as e:
                st.warning(f"Could not show describe: {e}")

        if 'Sales' in df.columns:
            st.metric("📈 Total Sales", f"{df['Sales'].sum():,.2f}")
        if 'Profit' in df.columns:
            st.metric("💰 Total Profit", f"{df['Profit'].sum():,.2f}")
        if 'Segment' in df.columns:
            st.metric("👥 Segments", df['Segment'].nunique())

        st.markdown("---")
        st.markdown("### 🧠 Summary of Data")
        st.markdown(generate_summary(df))

        # --- Use Optimized AI Summary here ---
        summarizer = load_summarizer_optimized()
        with st.expander("🤖 AI-Generated Data Summary (Optimized)"):
            ai_summary = generate_ai_summary_optimized(df, summarizer)
            st.write(ai_summary)

        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        if numeric_cols:
            with st.expander("📉 Visualizations", expanded=False):
                selected_col = st.selectbox("Select a numeric column to visualize", numeric_cols)
                col_data = df[selected_col].dropna()
                st.markdown(f"### Line Chart for {selected_col}")
                st.plotly_chart(px.line(df, y=selected_col), use_container_width=True)
                st.markdown(f"### Histogram for {selected_col}")
                st.plotly_chart(px.histogram(df, x=selected_col), use_container_width=True)
                st.markdown(f"### Box Plot for {selected_col}")
                st.plotly_chart(px.box(df, y=selected_col), use_container_width=True)
                st.markdown("### Correlation Heatmap")
                heatmap_fig = plot_correlation_heatmap(df, numeric_cols)
                st.plotly_chart(heatmap_fig, use_container_width=True)
        else:
            st.info("ℹ No numeric columns found for visualization.")

        with st.expander("📊 Full Data Profiling Report (Local)", expanded=False):
            if st.button("Generate Profiling Report"):
                with st.spinner("Generating profiling report..."):
                    profile = generate_profile(df)
                    report_html = profile.to_html()
                    components.html(report_html, height=1000, scrolling=True)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp_file:
                        profile.to_file(tmp_file.name)
                        tmp_path = tmp_file.name
                    with open(tmp_path, "rb") as file:
                        st.download_button("📥 Download Profiling Report (HTML)", file, "excel_data_report.html", "text/html")
                    os.remove(tmp_path)

        if "cleaned_dfs" not in st.session_state:
            st.session_state.cleaned_dfs = {}

        if st.button(f"✨ Refine and Clean '{selected_file}' Automatically"):
            with st.spinner("Cleaning data..."):
                st.session_state.cleaned_dfs[selected_file] = clean_data(df)
            st.success(f"✅ Excel '{selected_file}' refined successfully!")

        if selected_file in st.session_state.cleaned_dfs:
            cleaned_df = st.session_state.cleaned_dfs[selected_file]
            st.subheader(f"🧠 Refined Data Preview for '{selected_file}'")
            st.dataframe(cleaned_df.head())
            output = BytesIO()
            cleaned_df.to_excel(output, index=False)
            output.seek(0)
            st.download_button(
                label=f"💾 Download Refined Excel - {selected_file}",
                data=output,
                file_name=f"cleaned_{selected_file}",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
            with st.expander("📊 Auto-Generated Visual Insights", expanded=True):
                generate_future_insights(cleaned_df)
            with st.expander("📈 Forecast Sales Trend"):
                if st.button("Generate Forecast (Linear Model)"):
                    forecast_sales(cleaned_df)
        else:
            st.info("Press the button above to clean and refine your data.")
else:
    st.info("⬆ Please upload one or more valid Excel or CSV files to begin analysis.")