import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.callbacks import EarlyStopping
import datetime
import yfinance as yf

def load_data():
    df = yf.download("^GSPC", start="2020-01-01", end="2024-12-31")
    df.reset_index(inplace=True)
    df = df[['Date', 'Close']].dropna()
    return df

def plot_forecast(data, forecast_df, title):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(data['Date'], data['Close'], label="Historical", color='blue')
    last_date = data['Date'].iloc[-1]
    gap_df = pd.DataFrame({'Date': [last_date], 'Forecast': [np.nan]})
    forecast_df_full = pd.concat([gap_df, forecast_df], ignore_index=True)
    ax.plot(forecast_df_full['Date'], forecast_df_full['Forecast'], label="Forecast", color='orange', linestyle='--')
    ax.axvline(x=last_date, color='gray', linestyle='dashed', alpha=0.5)
    ax.text(last_date, ax.get_ylim()[1]*0.95, 'Forecast Starts', rotation=90, color='gray')
    ax.set_title(title, fontsize=16)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend(loc="upper left")
    ax.grid(True)
    st.pyplot(fig)

def arima_forecast(data, n_days):
    series = data.set_index('Date')['Close']
    model = ARIMA(series, order=(5,1,0))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=n_days)
    forecast_dates = pd.bdate_range(start=data['Date'].iloc[-1] + pd.Timedelta(days=1), periods=n_days)
    return pd.DataFrame({"Date": forecast_dates, "Forecast": forecast.values})

def lstm_forecast(data, n_days):
    df = data.copy()
    df.set_index('Date', inplace=True)
    scaler = MinMaxScaler()
    df_scaled = scaler.fit_transform(df[['Close']])
    sequence_length = 60
    X, y = [], []
    for i in range(sequence_length, len(df_scaled)):
        X.append(df_scaled[i-sequence_length:i, 0])
        y.append(df_scaled[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    model = Sequential()
    model.add(LSTM(50, return_sequences=False, input_shape=(X.shape[1], 1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=20, batch_size=32, verbose=0, callbacks=[EarlyStopping(monitor='loss', patience=3)])
    last_sequence = df_scaled[-sequence_length:]
    forecast_scaled = []
    current_seq = last_sequence.reshape(1, sequence_length, 1)
    for _ in range(n_days):
        next_pred = model.predict(current_seq)[0][0]
        forecast_scaled.append(next_pred)
        current_seq = np.append(current_seq[:,1:,:], [[[next_pred]]], axis=1)
    forecast = scaler.inverse_transform(np.array(forecast_scaled).reshape(-1, 1)).flatten()
    forecast_dates = pd.bdate_range(start=data['Date'].iloc[-1] + pd.Timedelta(days=1), periods=n_days)
    return pd.DataFrame({"Date": forecast_dates, "Forecast": forecast})

st.set_page_config(layout="wide")
st.title("📈 Financial Forecasting with ARIMA and LSTM")

data_source = st.radio("Select Dataset", ["S&P 500 (default)", "Upload CSV"])
if data_source == "S&P 500 (default)":
    df = load_data()
else:
    uploaded = st.file_uploader("Upload a CSV file with 'Date' and 'Close' columns")
    if uploaded:
        df = pd.read_csv(uploaded)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df[['Date', 'Close']].dropna()
    else:
        st.stop()

model_choice = st.radio("Select Model", ["ARIMA", "LSTM"])
n_days = st.slider("Forecast Days", 1, 90, 7)

if st.button("Generate Forecast"):
    with st.spinner("Forecasting..."):
        if model_choice == "ARIMA":
            forecast_df = arima_forecast(df, n_days)
            plot_forecast(df, forecast_df, "ARIMA Forecast")
        else:
            forecast_df = lstm_forecast(df, n_days)
            plot_forecast(df, forecast_df, "LSTM Forecast")

    st.download_button("Download Forecast CSV", forecast_df.to_csv(index=False), file_name="forecast.csv")
