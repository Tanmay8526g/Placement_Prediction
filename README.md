# Placement Eligibility Prediction

Predicts whether a student will be Placed or Not Placed using Python and scikit-learn.

## Dataset
- File: `student_placement_prediction_dataset_2026.csv` (downloaded from GitHub, 100,000 students, 26 columns)
- Put the file in `data/raw/` before running (it is not in this repo because of its size).

## Project structure
- `data/raw/` original CSV (never modified), `data/processed/` cleaned data
- `notebooks/` 01_data_quality, 02_eda
- `src/` cleaning.py, features.py, train.py, evaluate.py
- `models/` saved model, `reports/` figures and final report

## How to run
pip install -r requirements.txt
python src/cleaning.py
python -m src.train
python -m src.evaluate


## Results (20,000 test students)
| Metric | Value |
|---|---|
| Accuracy | 0.5667 |
| Precision | 0.5753 |
| Recall | 0.7803 |
| F1 | 0.6623 |
| ROC-AUC | 0.5819 |

Baseline accuracy (always predict Placed) is 0.5446. The model is only slightly better than the baseline because the columns in this dataset are weakly related to placement.

## Notes
- `salary_package_lpa` is excluded because it leaks the answer (0 for every Not Placed student).
- Gender, branch and college tier are not used, to avoid an unfair prediction.
- Reports are in `reports/`.



# Live app:
https://placementprediction-zgwcvxnwexjoxfyxmxqmxl.streamlit.app/

https://placement-prediction-5cb5.netlify.app/