# Inference robustness

The Stage 1 holdout may overlap records previously inspected during legacy model selection. Its frozen predictions provide historical benchmark evidence. External validation has not been performed. Input checks used synthetic values and the exact hash-verified Stage 1 pipeline.

The inference API prepares measurements in the frozen schema's canonical order (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age). Reversing dictionary key order produced the same result. A synthetic input with zero pregnancies produced historical label 1 and margin 1.1844, matching the pipeline's direct prediction. Explicit nulls for the five measurements that allow missing values matched the equivalent zero-sentinel input, with label 0 and margin -1.2551. The development-fit imputer supplies those medians. Every input field name is required.

| Invalid synthetic case | Stage 1 API error |
| --- | --- |
| Omitted required feature | Expected exactly these fields: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age |
| Null for a required field | Age is required and must be provided |
| Negative value | Pregnancies must be between 0 and 30 |
| Above a project guardrail | BMI must be between 1 and 100 |
| Unexpected feature | Expected exactly these fields: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age |
| Wrong data type | Glucose must be a finite number or an explicit null |
| Boolean input | Age must be a finite number or an explicit null |
| Noninteger input | Pregnancies must be a whole number |
| NaN input | Glucose must be a finite number |
| Infinite input | Insulin must be a finite number |

Bounds are software input guardrails. They do not establish whether an observation is clinically plausible. The model score is a signed decision margin for the dataset label and is not a probability.
