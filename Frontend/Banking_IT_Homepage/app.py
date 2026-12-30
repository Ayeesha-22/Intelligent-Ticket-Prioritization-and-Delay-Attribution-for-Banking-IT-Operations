
from flask import Flask, render_template, request
import joblib
import pandas as pd
from pathlib import Path

app = Flask(__name__)

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]

model_path = PROJECT_ROOT / "saved_models" / "random_forest_model.pkl"


# =====================================
# 2. LOAD RANDOM FOREST MODEL
# =====================================

if not model_path.exists():
    raise FileNotFoundError(
        f"Model file not found: {model_path}"
    )

model_data = joblib.load(model_path)

model = model_data["model"]
selected_features = model_data["features"]

print("Random Forest Model Loaded Successfully!")
print("Model Location:", model_path)
print("Total Features:", len(selected_features))


# =====================================
# 3. HOMEPAGE
# =====================================

@app.route("/")
def home():
    return render_template("index.html")


# =====================================
# 4. TICKET DETAILS PAGE
# =====================================

@app.route("/prediction")
def prediction_page():

    return render_template(
        "prediction.html",
        show_result=False
    )


# =====================================
# 5. SLA BREACH PREDICTION
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Collect user input values
        input_values = {}

        for feature in selected_features:

            if feature == "initial_assignment_correct_Yes":

                value = float(
                    request.form["initial_assignment"] == "Yes"
                )

            elif feature == "initial_assignment_correct_No":

                value = float(
                    request.form["initial_assignment"] == "No"
                )

            elif feature == "first_response_sla_breached_Yes":

                value = float(
                    request.form["first_response_sla_breached"] == "Yes"
                )

            elif feature == "first_response_sla_breached_No":

                value = float(
                    request.form["first_response_sla_breached"] == "No"
                )

            else:

                value = float(request.form[feature])

            input_values[feature] = value


        # Create DataFrame using the model's feature order
        input_df = pd.DataFrame(
            [input_values],
            columns=selected_features
        )


        # Get model prediction
        prediction = int(model.predict(input_df)[0])


        # Get prediction probabilities
        probabilities = model.predict_proba(input_df)[0]

        probability_dict = {
            str(cls): round(float(prob) * 100, 2)
            for cls, prob in zip(model.classes_, probabilities)
        }

        probability_dict.setdefault("0", 0.0)
        probability_dict.setdefault("1", 0.0)


        # Convert prediction into readable result
        if prediction == 1:

            result = "SLA Breached"

        else:

            result = "SLA Not Breached"


        # Display result on the SAME prediction page
        return render_template(
            "prediction.html",
            show_result=True,
            prediction=prediction,
            result=result,
            probabilities=probability_dict
        )


    except (ValueError, KeyError) as error:

        return f"Invalid or missing input: {error}", 400


# =====================================
# 6. RUN FLASK APPLICATION
# =====================================

if __name__ == "__main__":

    app.run(debug=True)
