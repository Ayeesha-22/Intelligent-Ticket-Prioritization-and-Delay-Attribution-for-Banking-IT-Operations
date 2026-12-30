import joblib
from pathlib import Path
import pandas as pd

# Get project folder
project_root = Path(__file__).resolve().parents[2]

# Find saved model
model_path = (
    project_root / "saved_models" / "random_forest_model.pkl"
)

# Load saved model
model_data = joblib.load(model_path)

# Get trained Random Forest model
model = model_data["model"]

# Get selected 15 features
selected_features = model_data["features"]

print("Random Forest Model Loaded Successfully!")
print("Total Features:", len(selected_features))
# ==========================================
# MANUAL INPUT FOR NEW TICKET
# ==========================================

print("\nEnter New Ticket Details")

input_values = {}

for feature in selected_features:

    value = float(input(f"Enter {feature}: "))

    input_values[feature] = value


# ==========================================
# CONVERT INPUT INTO DATAFRAME
# ==========================================

input_df = pd.DataFrame(
    [input_values],
    columns=selected_features
)
# Get model prediction
prediction = model.predict(input_df)

print("\nRaw Model Prediction:", prediction[0])

probabilities = model.predict_proba(input_df)[0]

print("\nRaw Prediction Probabilities:")
for cls, prob in zip(model.classes_, probabilities):
    print(f"Class {cls}: {prob}")

print("\n========== MODEL PREDICTION ==========")

if prediction[0] == 1:
    print("Result: SLA Breached")
else:
    print("Result: SLA Not Breached")