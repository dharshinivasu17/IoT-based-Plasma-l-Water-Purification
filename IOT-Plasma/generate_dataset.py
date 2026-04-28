import pandas as pd
import numpy as np

np.random.seed(42)

data = []

def calculate_efficiency(row):
    pH, TDS, TSS, COD, BOD, Oil, Nitrogen, Ammonia, Phosphate = row

    # Base efficiency
    efficiency = 100

    # Reduce efficiency based on pollutants
    efficiency -= (BOD * 0.08)
    efficiency -= (COD * 0.04)
    efficiency -= (TSS * 0.03)
    efficiency -= (Oil * 0.02)
    efficiency -= (Nitrogen * 0.5)
    efficiency -= (Ammonia * 1.5)
    efficiency -= (Phosphate * 0.8)

    # pH effect (ideal ~7)
    efficiency -= abs(pH - 7) * 2

    # Clip between 0–100
    efficiency = max(0, min(100, efficiency))

    return efficiency


def generate_row(level):
    if level == "low":
        row = [
            np.random.uniform(6.5, 8.5),
            np.random.uniform(50, 500),
            np.random.uniform(0, 10),
            np.random.uniform(0, 50),
            np.random.uniform(0, 10),
            np.random.uniform(0, 5),
            np.random.uniform(0, 2),
            np.random.uniform(0, 1),
            np.random.uniform(0, 1)
        ]

    elif level == "medium":
        row = [
            np.random.uniform(6.5, 8.5),
            np.random.uniform(500, 1200),
            np.random.uniform(10, 150),
            np.random.uniform(50, 500),
            np.random.uniform(10, 200),
            np.random.uniform(5, 40),
            np.random.uniform(2, 10),
            np.random.uniform(1, 5),
            np.random.uniform(1, 5)
        ]

    else:  # high pollution
        row = [
            np.random.uniform(5, 9),
            np.random.uniform(1000, 5000),
            np.random.uniform(150, 1000),
            np.random.uniform(500, 2000),
            np.random.uniform(200, 1000),
            np.random.uniform(40, 200),
            np.random.uniform(10, 50),
            np.random.uniform(5, 20),
            np.random.uniform(5, 50)
        ]

    # 🔥 ADD EFFICIENCY HERE
    efficiency = calculate_efficiency(row)

    return row + [efficiency]


# Generate 1000 rows (balanced)
for _ in range(333):
    data.append(generate_row("low"))

for _ in range(333):
    data.append(generate_row("medium"))

for _ in range(334):
    data.append(generate_row("high"))

columns = [
    "pH", "TDS", "TSS", "COD", "BOD",
    "Oil_Grease", "Nitrogen", "Ammonia", "Phosphate",
    "efficiency"   # ✅ NEW COLUMN
]

df = pd.DataFrame(data, columns=columns)

# Shuffle dataset
df = df.sample(frac=1).reset_index(drop=True)

df.to_csv("data/raw/wastewater_dataset.csv", index=False)

print("✅ Dataset Generated Successfully with Efficiency!")