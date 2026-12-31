
import subprocess
import sys
from pathlib import Path


# PROJECT BASE DIRECTORY

BASE_DIR = Path(__file__).resolve().parent


# PIPELINE SCRIPTS

PIPELINE_STEPS = [
    {
        "name": "Data Preprocessing",
        "script": BASE_DIR / "Data" / "data processing.py"
    },
    {
        "name": "Feature Engineering",
        "script": BASE_DIR / "Data" / "feature engineering.py"
    },
    {
        "name": "Model Training and Evaluation",
        "script": BASE_DIR / "models_MLmodel" / "train_test_models.py"
    },
    {
        "name": "Ticket SLA Prediction",
        "script": BASE_DIR / "model_prediction" / "predict_ticket.py"
    }
]


# RUN PIPELINE

def run_pipeline():

    print("\n" + "=" * 60)
    print(" BANKING IT SLA BREACH PREDICTION PIPELINE")
    print("=" * 60)

    for step_number, step in enumerate(PIPELINE_STEPS, start=1):

        step_name = step["name"]
        script_path = step["script"]

        print(f"\nSTEP {step_number}: {step_name}")
        print("-" * 60)

        # Check whether the script exists

        if not script_path.exists():
            print(f"ERROR: Script not found: {script_path}")
            print("Pipeline stopped.")
            sys.exit(1)

        try:

            subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(BASE_DIR),
                check=True
            )

            print(f"\n{step_name} completed successfully!")

        except subprocess.CalledProcessError as error:

            print(f"\nERROR in {step_name}")
            print(f"Exit code: {error.returncode}")
            print("Pipeline stopped due to an error.")
            sys.exit(error.returncode)

    print("\n" + "=" * 60)
    print(" ALL PIPELINE STEPS COMPLETED SUCCESSFULLY!")
    print("=" * 60)


# MAIN FUNCTION

if __name__ == "__main__":
    run_pipeline()
