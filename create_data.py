import numpy as np
import pandas as pd
import os
import sys
# from .config import get_input_file_location
input_data="../input"
output_data_path = "../output"

np.random.seed(42)
n = 50_000

data = pd.DataFrame({
    "transaction_id": range(n),
    "user_id": np.random.randint(1000, 5000, n),
    "amount": np.random.exponential(scale=1500, size=n),
    "hour": np.random.randint(0, 24, n),
    "day_of_week": np.random.randint(0, 7, n),
    "merchant_category": np.random.choice(
        ["Retail", "Fuel", "Online", "ATM", "Luxury"], n
    ),
    "device_type": np.random.choice(["Mobile", "POS"], n),
    "geo_distance_km": np.abs(np.random.normal(5, 15, n)),
    "txn_velocity": np.random.poisson(2, n),
    "balance_before": np.random.uniform(1000, 200000, n),
})

# Fraud logic
data["is_fraud"] = (
    (data["amount"] > 10000) &
    (data["geo_distance_km"] > 50) &
    (data["txn_velocity"] > 5)
).astype(int)

data["is_fraud"].value_counts(normalize=True)

data.to_csv(os.path.join(output_data_path, "bank_data"))
