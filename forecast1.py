import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from pmdarima import auto_arima

# Optional: Prophet
try:
    from prophet import Prophet
except ImportError:
    Prophet = None

st.set_page_config(page_title="Smart Forecasting App", layout="wide")

# Create two columns
left, right = st.columns([1, 3])

# ========== LEFT PANEL ==========
with left:
    st.header("🧠 Forecasting Techniques")
    technique = st.radio("Select a Forecasting Method", [
        "Time Series Forecasting (ARIMA/SARIMA)",
        "Prophet Forecasting",
        "LSTM / Deep Learning (Coming Soon)"
    ])

# ========== RIGHT PANEL ==========
with right:
    st.title("📈 Smart Time Series Forecasting Workflow")

    uploaded_file = st.file_uploader("📁 Upload a CSV file", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.subheader("Data Preview")
        st.dataframe(df.head())

        date_col = st.selectbox("Select Date Column", df.columns)
        target_col = st.selectbox("Select Target Column", df.columns)
        exog_cols = st.multiselect("Optional: Exogenous Variables", [col for col in df.columns if col not in [date_col, target_col]])

        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col).sort_index()
        y = df[target_col]
        exog = df[exog_cols] if exog_cols else None

        # ===== Part 1: Analysis =====
        st.header("📊 Part 1: Time Series Analysis")
        st.line_chart(y)

        st.subheader("Rolling Stats")
        window = st.slider("Rolling Window", 3, 30, 12)
        fig, ax = plt.subplots()
        ax.plot(y, label="Actual")
        ax.plot(y.rolling(window).mean(), label="Rolling Mean")
        ax.plot(y.rolling(window).std(), label="Rolling Std")
        ax.legend()
        st.pyplot(fig)

        # ===== Part 2: Model Training =====
        st.header("🧠 Part 2: Model Training")
        forecast_horizon = st.slider("Forecast Horizon", 6, 36, 12)

        y_train, y_test = y[:-forecast_horizon], y[-forecast_horizon:]
        exog_train, exog_test = (None, None)
        if exog is not None:
            exog_train, exog_test = exog.iloc[:-forecast_horizon], exog.iloc[-forecast_horizon:]

        if technique == "Time Series Forecasting (ARIMA/SARIMA)":
            seasonal = st.checkbox("Enable Seasonality", value=True)
            m = st.number_input("Seasonal Period", 1, 24, 12)

            if st.button("Train ARIMA Model"):
                with st.spinner("Training ARIMA..."):
                    model = auto_arima(
                        y_train,
                        exogenous=exog_train,
                        seasonal=seasonal,
                        m=m,
                        stepwise=True,
                        trace=True,
                        suppress_warnings=True
                    )
                    st.session_state.model = model  # ✅ Save the model
                    st.session_state.technique = "arima"  # ✅ Save the type

                    forecast = model.predict(n_periods=forecast_horizon, exogenous=exog_test)
                    rmse = np.sqrt(mean_squared_error(y_test, forecast))
                    mae = mean_absolute_error(y_test, forecast)

                    st.success("ARIMA model trained ✅")
                    st.write(f"**RMSE:** {rmse:.2f}, **MAE:** {mae:.2f}")
                    st.text(model.summary())

                    fig2, ax2 = plt.subplots()
                    ax2.plot(y, label="Actual")
                    ax2.plot(y_test.index, forecast, label="Forecast", color='orange')
                    ax2.axvline(y_test.index[0], color='gray', linestyle='--')
                    ax2.set_title("ARIMA Forecast")
                    ax2.legend()
                    st.pyplot(fig2)

        elif technique == "Prophet Forecasting":
            if Prophet is None:
                st.error("Prophet not installed. Run: pip install prophet")
            else:
                if st.button("Train Prophet Model"):
                    with st.spinner("Training Prophet..."):
                        prophet_df = df[[target_col]].copy().reset_index()
                        prophet_df.columns = ["ds", "y"]

                        model = Prophet()
                        model.fit(prophet_df[:-forecast_horizon])
                        st.session_state.model = model  # ✅ Save the model
                        st.session_state.technique = "prophet"  # ✅ Save the type

                        future = model.make_future_dataframe(periods=forecast_horizon, freq='D')
                        forecast = model.predict(future)

                        forecast_filtered = forecast[['ds', 'yhat']].set_index('ds').iloc[-forecast_horizon:]
                        y_true = prophet_df.set_index("ds")[target_col].iloc[-forecast_horizon:]

                        rmse = np.sqrt(mean_squared_error(y_true, forecast_filtered['yhat']))
                        mae = mean_absolute_error(y_true, forecast_filtered['yhat'])

                        st.success("Prophet model trained ✅")
                        st.write(f"**RMSE:** {rmse:.2f}, **MAE:** {mae:.2f}")

                        fig3 = model.plot(forecast)
                        st.pyplot(fig3)
                        # 🔽 Show forecasted table

        else:
            st.warning("LSTM / Deep Learning functionality coming soon... 🚧")

        # ===== Part 3: Forecasting =====
        st.header("🔮 Part 3: Forecasting Into the Future")
        future_periods = st.number_input("How many periods to forecast into the future?", 1, 60, 12)

        if st.button("Forecast Future"):
            model = st.session_state.get("model", None)
            model_type = st.session_state.get("technique", None)

            if model is None:
                st.error("❗Please train a model first before forecasting.")
            else:
                if model_type == "arima":
                    future_forecast = model.predict(n_periods=future_periods)
                    future_index = pd.date_range(start=y.index[-1] + pd.DateOffset(1), periods=future_periods, freq=pd.infer_freq(y.index))

                    fig, ax = plt.subplots()
                    ax.plot(y, label="Historical")
                    ax.plot(future_index, future_forecast, label="Future Forecast", color="green")
                    ax.set_title("Future Forecast (ARIMA)")
                    ax.legend()
                    st.pyplot(fig)

                elif model_type == "prophet":
                    future = model.make_future_dataframe(periods=future_periods, freq='D')
                    forecast = model.predict(future)

                    fig = model.plot(forecast)
                    st.pyplot(fig)
                    # 🔽 Show forecasted table
                    forecast_df = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(future_periods)
                    forecast_df.columns = ["Date", "Forecast", "Lower Bound", "Upper Bound"]
                    st.subheader("📄 Forecasted Values (Prophet)")
                    st.dataframe(forecast_df.set_index("Date"))
                else:
                    st.warning("Forecasting not supported for selected technique.")