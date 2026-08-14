
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

BASE = Path(__file__).resolve().parent
df = pd.read_excel(BASE / "data" / "AirQualityUCI.xlsx")
df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
df.columns = [str(c).strip() for c in df.columns]
df = df.replace(-200, np.nan)

features = [c for c in ["CO(GT)","NMHC(GT)","C6H6(GT)","NOx(GT)","NO2(GT)","T","RH","AH"] if c in df.columns]
pollutants = [c for c in ["CO(GT)","NMHC(GT)","C6H6(GT)","NOx(GT)","NO2(GT)"] if c in df.columns]

pct = pd.DataFrame(index=df.index)
for c in pollutants:
    pct[c] = df[c].rank(pct=True)

df["Pollution_Severity_Score"] = pct.mean(axis=1, skipna=True)
df["Air_Quality_Condition"] = pd.cut(
    df["Pollution_Severity_Score"],
    bins=[-np.inf, 0.40, 0.80, np.inf],
    labels=["Healthy","Moderate","Harmful"]
)

work = df.dropna(subset=["Air_Quality_Condition"])
X = work[features]
y = work["Air_Quality_Condition"].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    ]),
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(max_depth=10, min_samples_leaf=4, class_weight="balanced", random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=250, max_depth=16, min_samples_leaf=2,
                                         class_weight="balanced", random_state=42, n_jobs=-1))
    ]),
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingClassifier(n_estimators=160, learning_rate=0.05,
                                             max_depth=3, random_state=42))
    ])
}

rows, fitted = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
    rows.append({"Model":name, "Accuracy":acc, "Precision":p, "Recall":r, "F1_Score":f1})
    fitted[name] = model

metrics = pd.DataFrame(rows).sort_values("F1_Score", ascending=False)
best_name = metrics.iloc[0]["Model"]
joblib.dump(fitted[best_name], BASE / "models" / "best_air_quality_classifier.joblib")
metrics.to_csv(BASE / "model_metrics.csv", index=False)

print(metrics)
print("\nBest model:", best_name)
