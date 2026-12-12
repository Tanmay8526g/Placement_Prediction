# Placement Eligibility Prediction

PlaceWise is a Streamlit application that estimates whether a student is likely to be
Placed or Not Placed using Python and scikit-learn. Predictions are intended as a rough
guidance signal, not as a final eligibility or hiring decision.

## Run the Streamlit app

From the repository root, install the project dependencies and start Streamlit:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

The app loads the saved model from `models/best_model.joblib`. If the model is missing,
train it using the steps below before launching the app.

## Dataset and model workflow

- Source CSV: `student_placement_prediction_dataset_2026.csv`
- Dataset size: 100,000 students and 26 columns
- Place the source file in `data/raw/` before running the cleaning pipeline. The raw CSV
  is not included in the repository.
- Cleaned output: `data/processed/cleaned_placement_data.csv`

Run the end-to-end data and model workflow:

```powershell
python src/cleaning.py
python -m src.train
python -m src.evaluate
python -m streamlit run app.py
```

The training pipeline uses a stratified 80:20 train/test split. Evaluation outputs and
figures are saved under `reports/`.

## Project structure

- `app.py` — Streamlit application (Home, Predict, Insights, Model, About)
- `src/` — cleaning, feature preparation, training, prediction, and evaluation code
- `data/raw/` — original dataset (not tracked)
- `data/processed/` — cleaned dataset
- `models/` — saved model artifact
- `notebooks/` — data quality, EDA, and modelling notebooks
- `reports/` — metrics, figures, documentation, and project reports
- `frontend/` and `backend/` — additional web/API prototype components; Streamlit is the
  primary supported application in this repository

## Test-set results

Results on 20,000 held-out students:

| Metric | Value |
|---|---:|
| Accuracy | 0.5667 |
| Precision | 0.5753 |
| Recall | 0.7803 |
| F1 | 0.6623 |
| ROC-AUC | 0.5819 |
| Majority-class baseline accuracy | 0.5446 |

The model is only 2.21 percentage points more accurate than the baseline. Its predictive
signal is weak, so results should be interpreted cautiously.

## Data and responsible-use notes

- `salary_package_lpa` is excluded because it is zero for every Not Placed student and would
  leak the outcome.
- Gender, branch, and college tier are excluded from model inputs to reduce unfair
  prediction risks.
- The source and collection process of the dataset are not independently verified.
- Use predictions only to guide supportive preparation and human review.

## Live Streamlit app

https://placementprediction-zgwcvxnwexjoxfyxmxqmxl.streamlit.app/