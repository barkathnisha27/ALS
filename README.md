# ALS
model using the Random Forest
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("als_data.csv", encoding="latin1")

# -----------------------------
# FIX 1: Encode categorical column
# -----------------------------
# Sex is text (M/F), convert to numbers
data["Sex"] = data["Sex"].map({"M": 0, "F": 1})

# -----------------------------
# FIX 2: Correct label column
# -----------------------------
LABEL_COLUMN = "Diagnosis (ALS)"

X = data.drop(columns=[LABEL_COLUMN, "ID"])  # ID is not useful
y = data[LABEL_COLUMN]

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train model
# -----------------------------
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# Evaluate
# -----------------------------
accuracy = accuracy_score(y_test, model.predict(X_test))
print("Accuracy:", accuracy)
joblib.dump(model,"als_model.pkl")
print("model saved")
