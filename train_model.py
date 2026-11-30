import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. load data
df = pd.read_csv("data/aqm.csv")

# 2. clean data
df = df.dropna()
df = df[(df["Temperature"] > 0) & (df["Humidity"] > 0)]

# 3. make the target from CO_AQI
def get_class(value):
    if value <= 50:
        return "Good"
    elif value <= 100:
        return "Moderate"
    else:
        return "Unhealthy"

df["AQI_Class"] = df["CO_AQI"].apply(get_class)

# 4. features and target (CO_AQI is not a feature)
features = ["Temperature", "Humidity", "NO2_AQI", "SO2_AQI"]
X = df[features]
y = df["AQI_Class"]

# 5. split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 6. model (scaler + tree in one pipeline)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", DecisionTreeClassifier(max_depth=6, random_state=42))
])
model.fit(X_train, y_train)

# 7. accuracy
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# 8. save
joblib.dump(model, "model.joblib")
print("Model saved as model.joblib")