import pandas as pd
import joblib

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# ===========================
# LOAD DATA
# ===========================

wine = load_wine()

df = pd.DataFrame(
    wine.data,
    columns=wine.feature_names
)

# ===========================
# SCALE
# ===========================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(df)

# ===========================
# MODEL
# ===========================

model = IsolationForest(
    contamination=0.05,
    random_state=42
)

df["Anomaly"] = model.fit_predict(
    X_scaled
)

# -1 = anomaly
# 1 = normal

joblib.dump(
    model,
    "isolation_forest.pkl"
)

joblib.dump(
    scaler,
    "scaler.pkl"
)

df.to_csv(
    "anomaly_data.csv",
    index=False
)

print("Saved Successfully")