import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json

# ===========================
# 1. Load Dataset
# ===========================
df = pd.read_csv('mental_health_workplace_survey (2).csv')
print("Dataset Loaded:", df.shape)

# ===========================
# 2. Convert BurnoutLevel → Class
# ===========================
def convert_label(x):
    if x < 3:
        return 0   # Low
    elif x < 7:
        return 1   # Medium
    else:
        return 2   # High

df['BurnoutClass'] = df['BurnoutLevel'].apply(convert_label)

# ===========================
# 3. BINARY CLASSIFICATION (AMAN & REALISTIS)
# ===========================
# 0 = Tidak Burnout, 1 = Burnout
df['BurnoutBinary'] = df['BurnoutClass'].apply(lambda x: 0 if x == 0 else 1)

y = df['BurnoutBinary']

# HAPUS DATA LEAKAGE & ID
X = df.drop(columns=[
    'BurnoutLevel',
    'BurnoutClass',
    'BurnoutBinary',
    'BurnoutRisk',   # leakage
    'EmployeeID'     # identifier
])

# One-hot encoding
X = pd.get_dummies(X, drop_first=True)
print("Features after encoding:", X.shape)

# Simpan kolom fitur
with open("feature_columns.json", "w") as f:
    json.dump(list(X.columns), f)

# ===========================
# 4. SMOTE
# ===========================
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)
print("After SMOTE:", X_res.shape, len(y_res))

# ===========================
# 5. Split Data
# ===========================
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.1, random_state=42, stratify=y_res
)

# ===========================
# 6. Train Random Forest (OPTIMIZED)
# ===========================
rf = RandomForestClassifier(
    n_estimators=800,
    max_depth=20,
    min_samples_leaf=5,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

# ===========================
# 7. Feature Importance
# ===========================
with open("feature_columns.json", "r") as f:
    feature_names = json.load(f)

feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

feature_importance.to_csv('feature_importance.csv', index=False)
print("\nTOP 10 FEATURE IMPORTANCE\n")
print(feature_importance.head(10))

# ===========================
# 8. Evaluation
# ===========================
y_pred = rf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\n======================")
print("ACCURACY:", accuracy)
print("======================\n")

print(classification_report(y_test, y_pred))

# ===========================
# 9. Confusion Matrix
# ===========================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=['Tidak Burnout', 'Burnout'],
    yticklabels=['Tidak Burnout', 'Burnout']
)
plt.title("Confusion Matrix - Burnout Detection")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ===========================
# 10. Save Model
# ===========================
with open("model_rf_binary.pkl", "wb") as f:
    pickle.dump(rf, f)

print("\nModel Binary Random Forest berhasil disimpan!")
