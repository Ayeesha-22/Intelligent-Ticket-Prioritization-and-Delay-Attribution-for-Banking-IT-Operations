import joblib
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from catboost import CatBoostClassifier


# ==========================================
# 1. LOAD PREPROCESSED DATASET
# ==========================================

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

file_path = (
    BASE_DIR
    / "Backend"
    / "Datasets"
    / "Processed"
    / "Finance_IT_preprocessed.csv"
)

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)


# ==========================================
# 2. SEPARATE INPUT AND TARGET
# ==========================================

target = "sla_breached"

# Remove unnecessary ID columns
drop_columns = ["ticket_id"]

X = df.drop(columns=[target] + [
    col for col in drop_columns if col in df.columns
])

y = df[target]

# Convert any remaining categorical columns
X = pd.get_dummies(X, drop_first=True)

# Handle missing and infinite values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

print("\nTotal Input Features:", X.shape[1])


# ==========================================
# 3. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# ==========================================
# 4. IDENTIFY TOP 15 IMPORTANT FEATURES
# ==========================================

print("\nFinding Top 15 Important Features...")

feature_selector = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

feature_selector.fit(X_train, y_train)

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": feature_selector.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

top_15_features = importance.head(15)

print("\n========== TOP 15 IMPORTANT FEATURES ==========")
print(top_15_features.to_string(index=False))

# Select only top 15 features
selected_features = top_15_features["Feature"].tolist()

X_train_15 = X_train[selected_features]
X_test_15 = X_test[selected_features]

print("\nSelected Training Data:", X_train_15.shape)
print("Selected Testing Data:", X_test_15.shape)


# ==========================================
# 5. DEFINE THREE ML MODELS
# ==========================================

models = {

    "Decision Tree": DecisionTreeClassifier(
        max_depth=12,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "CatBoost": CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        auto_class_weights="Balanced",
        verbose=0,
        random_seed=42
    )
}


# ==========================================
# 6. TRAIN AND TEST ALL THREE MODELS
# ==========================================

results = []

for name, model in models.items():

    print("\n====================================")
    print("Training:", name)
    print("====================================")

    # Train model
    model.fit(X_train_15, y_train)

    print("Training Completed!")

    # Predict test data
    y_pred = model.predict(X_test_15)

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    print("\nModel:", name)
    print("Accuracy :", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall   :", round(recall * 100, 2), "%")
    print("F1 Score :", round(f1 * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1 Score": round(f1 * 100, 2)
    })


# ==========================================
# 7. FINAL MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\n\n====================================")
print("FINAL MODEL PERFORMANCE COMPARISON")
print("====================================")

print(results_df.to_string(index=False))


# ==========================================
# 8. SAVE RESULTS
# ==========================================

top_15_features.to_csv(
    "top_15_important_features.csv",
    index=False
)

results_df.to_csv(
    "top_15_model_comparison.csv",
    index=False
)

print("\nFiles saved successfully!")
print("1. top_15_important_features.csv")
print("2. top_15_model_comparison.csv")
# ==========================================
# SAVE RANDOM FOREST MODEL
# ==========================================

# Select trained Random Forest model
final_model = models["Random Forest"]

# Store model and selected features
model_data = {
    "model": final_model,
    "features": selected_features
}

# Get main project folder
project_root = Path(__file__).resolve().parents[2]

# Create saved_models folder
save_folder = project_root / "saved_models"
save_folder.mkdir(parents=True, exist_ok=True)

# Save Random Forest model
model_path = save_folder / "random_forest_model.pkl"

joblib.dump(model_data, model_path)

print("\nRandom Forest model saved successfully!")
print("Saved Location:", model_path)