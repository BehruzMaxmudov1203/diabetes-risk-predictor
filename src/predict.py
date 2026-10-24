"""
Inference script to predict diabetes risk for a new patient profile.
"""

import argparse
import os
import sys
import joblib
import numpy as np


def predict_patient(
    model_path: str,
    scaler_path: str,
    pregnancies: float,
    glucose: float,
    blood_pressure: float,
    skin_thickness: float,
    insulin: float,
    bmi: float,
    dpf: float,
    age: float,
) -> None:
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print(f"[ERROR] Trained model or scaler not found at '{model_path}'.")
        print("Please run `python src/train.py` first to train and save the model.")
        sys.exit(1)

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    features = np.array(
        [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]]
    )
    scaled_features = scaler.transform(features)

    prob = model.predict_proba(scaled_features)[0][1]
    prediction = int(prob >= 0.5)

    status = "DIABETIC (Risk High)" if prediction == 1 else "HEALTHY (Risk Low)"
    print("\n" + "=" * 45)
    print("PATIENT SCREENING REPORT")
    print("=" * 45)
    print(f"Glucose: {glucose} mg/dL | BMI: {bmi} | Age: {age}")
    print(f"Diabetes Probability : {prob * 100:.2f}%")
    print(f"Predicted Diagnosis   : {status}")
    print("=" * 45)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict diabetes diagnosis for a patient."
    )
    parser.add_argument("--model", type=str, default="models/best_diabetes_model.joblib")
    parser.add_argument("--scaler", type=str, default="models/scaler.joblib")
    parser.add_argument("--pregnancies", type=float, default=2)
    parser.add_argument("--glucose", type=float, required=True, help="Glucose level (mg/dL)")
    parser.add_argument("--bp", type=float, default=70, help="Blood Pressure (mm Hg)")
    parser.add_argument("--skin", type=float, default=20, help="Skin Thickness (mm)")
    parser.add_argument("--insulin", type=float, default=80, help="Insulin (mu U/ml)")
    parser.add_argument("--bmi", type=float, required=True, help="Body Mass Index")
    parser.add_argument("--dpf", type=float, default=0.47, help="Diabetes Pedigree Function")
    parser.add_argument("--age", type=float, required=True, help="Patient Age")

    args = parser.parse_args()

    predict_patient(
        model_path=args.model,
        scaler_path=args.scaler,
        pregnancies=args.pregnancies,
        glucose=args.glucose,
        blood_pressure=args.bp,
        skin_thickness=args.skin,
        insulin=args.insulin,
        bmi=args.bmi,
        dpf=args.dpf,
        age=args.age,
    )


if __name__ == "__main__":
    main()
