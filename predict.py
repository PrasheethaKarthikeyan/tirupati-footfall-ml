import joblib
import pandas as pd

model = joblib.load("model.pkl")
df = pd.read_csv("data/footfall.csv")

last = df.iloc[-1]

sample = pd.DataFrame([{
    'temp': 30,
    'rain_mm': 0,
    'is_festival': 1,
    'is_weekend': 1,
    'month': 8,
    'day': 15,
    'week': 33,
    'lag1': last.footfall,
    'lag7': df.iloc[-7].footfall,
    'lag14': df.iloc[-14].footfall,
    'roll7': df.footfall.tail(7).mean()
}])

pred = model.predict(sample)
print("Predicted Footfall:", int(pred[0]))
