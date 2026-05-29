import pickle
import pandas as pd

# Load model
with open("model_rf.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Contoh input (isi sesuai fitur dataset kamu)
data = {
    "Age": [28],
    "Gender": ["Female"],
    "JobSatisfaction": [7],
    "WorkHours": [8],
    "StressLevel": [5],
    "WorkEnvironment": ["Good"]
}

df = pd.DataFrame(data)

# One hot encoding harus sama seperti training
df = pd.get_dummies(df, drop_first=True)

# Samakan kolom dengan kolom training
import json
with open("feature_columns.json", "r") as f:
    cols = json.load(f)

for c in cols:
    if c not in df.columns:
        df[c] = 0

df = df[cols]

# Scaling
scaled = scaler.transform(df)

# Predict
pred = model.predict(scaled)

print("Prediksi Burnout Class:", pred)
