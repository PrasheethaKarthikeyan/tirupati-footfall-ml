import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib

df = pd.read_csv("data/footfall.csv")
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

df['month'] = df.date.dt.month
df['day'] = df.date.dt.day
df['week'] = df.date.dt.isocalendar().week.astype(int)

df['lag1'] = df.footfall.shift(1)
df['lag7'] = df.footfall.shift(7)
df['lag14'] = df.footfall.shift(14)
df['roll7'] = df.footfall.rolling(7).mean()

df = df.dropna()

FEATURES = [
    'temp','rain_mm','is_festival','is_weekend',
    'month','day','week','lag1','lag7','lag14','roll7'
]

X = df[FEATURES]
y = df['footfall']

split = int(len(df)*0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = XGBRegressor(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))

plt.plot(y_test.values, label="Actual")
plt.plot(pred, label="Predicted")
plt.legend()
plt.savefig("result_plot.png")
print("Plot saved as result_plot.png")


joblib.dump(model, "model.pkl")
print("Model saved")
