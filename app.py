import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle

# ----------------- PAGE CONFIG -----------------
st.set_page_config(
    page_title="📈 Apple Stock Forecast (ARIMA Model)",
    layout="wide",
    page_icon="🍎"
)

# ----------------- CSS STYLING -----------------
st.markdown("""
<style>
    .main-title {
        font-size: 40px;
        font-weight: bold;
        text-align: center;
        margin-bottom: 5px;
    }
    .subtitle {
        font-size: 20px;
        color: #999;
        text-align: center;
        margin-bottom: 30px;
    }
    .footer {
        text-align:center;
        margin-top:40px;
        color: #777;
        font-size:14px;
    }
    .stButton>button {
        background-color:#FF4B4B;
        color:white;
        border:none;
        padding:10px 25px;
        border-radius:10px;
        font-size:18px;
        cursor:pointer;
    }
    .stButton>button:hover {
        background-color:#D93636;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- LOAD MODEL (CACHED) -----------------
@st.cache_resource
def load_model():
    with open("arima_model.pkl", "rb") as f:
        return pickle.load(f)

# ----------------- LOAD DATA (CACHED) -----------------
@st.cache_data
def load_data():
    df = pd.read_csv("Stock Market.csv")
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df.set_index("Date", inplace=True)
    return df

# ----------------- SAFE LOADING -----------------
try:
    model = load_model()
    df = load_data()
except Exception as e:
    st.error("❌ Failed to load model or dataset. Please check required files.")
    st.stop()

# ----------------- SIDEBAR -----------------
st.sidebar.header("📌 Controls")
days = st.sidebar.slider("Forecast Days", 1, 30, 15)
show_history = st.sidebar.checkbox("Show Last 200 Days History", True)

st.sidebar.markdown("---")
st.sidebar.info(
    "📊 **Model:** ARIMA (Auto Optimized)\n\n"
    "📁 **Dataset:** Apple Stock Prices (2012–2020)"
)

# ----------------- HEADER -----------------
st.markdown('<div class="main-title">Apple Stock Price Forecast</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">(Powered by ARIMA Model)</div>', unsafe_allow_html=True)

# ----------------- RUN FORECAST -----------------
if st.button("🚀 Generate Forecast"):

    forecast = model.predict(n_periods=days)
    forecast = [float(v) for v in forecast]

    last_date = df.index[-1]
    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1),
        periods=days
    )

    result = pd.DataFrame(
        forecast,
        index=future_dates,
        columns=["Forecast"]
    )

    st.success(f"✅ Forecast generated for **{days} days**")

    # -------- TABLE --------
    st.subheader("📄 Forecast Table")
    st.dataframe(
        result.style
        .format({"Forecast": "{:.2f}"})
        .highlight_max(color="lightgreen"),
        use_container_width=True
    )

    # -------- DOWNLOAD --------
    csv = result.to_csv().encode("utf-8")
    st.download_button(
        label="📥 Download Forecast CSV",
        data=csv,
        file_name="Apple_Forecast.csv",
        mime="text/csv"
    )

    # -------- PLOT --------
    st.subheader("📉 Forecast Visualization")

    fig, ax = plt.subplots(figsize=(14, 6))

    if show_history:
        ax.plot(
            df.index[-200:],
            df["Close"].tail(200),
            label="Historical Prices",
            linewidth=2
        )

    ax.plot(
        result.index,
        result["Forecast"],
        label="Forecast",
        linestyle="--",
        marker="o",
        color="red"
    )

    ax.set_title("Apple Stock Price Prediction")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.autofmt_xdate()

    st.pyplot(fig)

# ----------------- FOOTER -----------------
st.markdown("""
<div class="footer">
Made by <b>Thousifulla</b> | ARIMA Time Series Forecasting | 2025
</div>
""", unsafe_allow_html=True)
