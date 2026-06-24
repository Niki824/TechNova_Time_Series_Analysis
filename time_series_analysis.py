import os
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

os.makedirs("charts", exist_ok=True)
os.makedirs("output", exist_ok=True)

df = pd.read_csv("data/DailyDelhiClimateTrain.csv")
df["date"] = pd.to_datetime(df["date"])

print(df.head())

# Temperature Trend
plt.figure(figsize=(12, 6))
plt.plot(df["date"], df["meantemp"])
plt.title("Daily Mean Temperature Trend")
plt.xlabel("Date")
plt.ylabel("Mean Temperature")
plt.tight_layout()
plt.savefig("charts/temperature_trend.png")
plt.show()

# 7-Day Moving Average
df["MA_7"] = df["meantemp"].rolling(window=7).mean()

plt.figure(figsize=(12, 6))
plt.plot(df["date"], df["meantemp"], label="Original")
plt.plot(df["date"], df["MA_7"], label="7-Day Moving Average")
plt.title("Temperature Trend with 7-Day Moving Average")
plt.xlabel("Date")
plt.ylabel("Mean Temperature")
plt.legend()
plt.tight_layout()
plt.savefig("charts/moving_average_7day.png")
plt.show()

# 30-Day Moving Average
df["MA_30"] = df["meantemp"].rolling(window=30).mean()

plt.figure(figsize=(12, 6))
plt.plot(df["date"], df["meantemp"], alpha=0.5, label="Original")
plt.plot(df["date"], df["MA_30"], linewidth=2, label="30-Day Moving Average")
plt.title("Temperature Trend with 30-Day Moving Average")
plt.xlabel("Date")
plt.ylabel("Mean Temperature")
plt.legend()
plt.tight_layout()
plt.savefig("charts/moving_average_30day.png")
plt.show()

# Anomaly Detection
mean_temp = df["meantemp"].mean()
std_temp = df["meantemp"].std()

upper_limit = mean_temp + (2 * std_temp)
lower_limit = mean_temp - (2 * std_temp)

anomalies = df[
    (df["meantemp"] > upper_limit) |
    (df["meantemp"] < lower_limit)
]

print("\nNumber of Anomalies:")
print(len(anomalies))

plt.figure(figsize=(12, 6))
plt.plot(df["date"], df["meantemp"], label="Temperature")
plt.scatter(anomalies["date"], anomalies["meantemp"], color="red", label="Anomalies")
plt.title("Temperature Anomaly Detection")
plt.xlabel("Date")
plt.ylabel("Mean Temperature")
plt.legend()
plt.tight_layout()
plt.savefig("charts/anomaly_detection.png")
plt.show()

# ARIMA Forecasting
series = df["meantemp"]

model = ARIMA(series, order=(5, 1, 0))
model_fit = model.fit()

forecast = model_fit.forecast(steps=30)

print("\n30-Day Forecast:")
print(forecast)

forecast_df = pd.DataFrame({
    "Day": range(1, 31),
    "Forecasted_Temperature": forecast.values
})

forecast_df.to_csv("output/forecast_results.csv", index=False)

print("\nForecast saved to output/forecast_results.csv")
print("Charts saved successfully.")