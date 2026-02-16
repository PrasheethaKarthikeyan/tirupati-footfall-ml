import pandas as pd
import numpy as np

np.random.seed(42)

dates = pd.date_range("2023-01-01", "2024-12-31")
data = []

for d in dates:
    dow = d.weekday()
    base = 32000

    if dow >= 5:
        base += 25000

    if d.day <= 7:
        base += 8000

    rain = np.random.choice([0,0,0,5,10,20])
    temp = np.random.randint(24, 35)

    festival = np.random.choice([0,1], p=[0.9,0.1])
    if festival:
        base += 40000

    noise = np.random.randint(-5000, 5000)
    footfall = max(10000, base + noise)

    data.append([d, footfall, temp, rain, festival])

df = pd.DataFrame(data, columns=[
    "date","footfall","temp","rain_mm","is_festival"
])

df["day_of_week"] = df.date.dt.dayofweek
df["is_weekend"] = (df.day_of_week >= 5).astype(int)

df.to_csv("data/footfall.csv", index=False)

print("Dataset created inside data folder")
