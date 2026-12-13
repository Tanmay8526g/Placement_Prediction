# Placement Eligibility Prediction

PlaceWise is a Streamlit application that estimates whether a student is likely
to be **Placed** or **Not Placed** using Python and scikit-learn. Predictions
are rough guidance signals for an educational prototype, not final eligibility
or hiring decisions and not guarantees of placement.

## Run the Streamlit app

Use Python 3.12 or later. From the project root, install the Streamlit
application dependencies:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually
`http://localhost:8501`.

The interface can start without a model, but predictions require the compatible
`models/best_model.joblib` artifact included in this repository. The model was
trained on data whose provenance and reuse rights have not been independently
verified; its availability does not validate its predictions. Do not load
joblib artifacts from untrusted sources.

## Dataset and model workflow

The historical source filename used by the project is
`student_placement_prediction_dataset_2026.csv`. The local copy previously
inspected had 100,000 records and 26 columns, but its identity, source,
collection process, licence, and redistribution rights have not been
independently verified. The dataset is not included in this repository. Do not
describe it as verified authentic student data or assume a similarly named
download is the same dataset.

For local analysis only, a dataset must be supplied at:

```text
data/raw/student_placement_prediction_dataset_2026.csv
```

The project commands are:

```powershell
python src/cleaning.py
python -m src.train
python -m src.evaluate
python -m streamlit run app.py
```

Cleaning writes
`data/processed/cleaned_placement_data.csv`. Training and evaluation require
the appropriate local data; evaluation also requires the compatible model
artifact produced by training. These commands do not make a fresh clone
reproduce the historical results. The source and rights must be established
before training or redistribution. A separately supplied set of split CSVs
has contradictory labels and feature overlap; its integrity checks reject it
for training. See [data/README.md](data/README.md).

The existing model artifact is included for prototype inference. Historical
evaluation files and model-derived figures are excluded, and no new evaluation
is claimed.

## Project structure

```text
app.py                    Streamlit application
src/
  cleaning.py             CSV validation and local cleaning workflow
  features.py             Feature selection and preprocessing pipeline
  train.py                Model comparison and local artifact creation
  evaluate.py             Holdout evaluation and local outputs
  predict.py              Shared input validation and model inference
  placement_splits.py     Validation for the separate supplied split files
  app.py                  Small command-line prediction example
backend/                  Optional FastAPI prototype
frontend/                 Optional static HTML/CSS/JavaScript prototype
data/README.md            Dataset provenance and local workflow notes
models/README.md          Model artifact policy
notebooks/
  01_data_quality.ipynb   Requires the local raw CSV
  02_eda.ipynb            Requires the local processed CSV
reports/                  Data and problem-definition documentation
tests/                    Preprocessing, prediction, split, and API tests
requirements.txt          Streamlit application dependencies
requirements-web.txt      Optional API and API-test dependencies
```

Notebooks 01 and 02 are exploratory materials for local data only; their input
CSV files are not included. Notebook 03 is excluded because it only displays
historical report outputs that are not part of the public release. The local
notebook file is preserved on disk.

## Test-set results

The following are historical results from the previous project run on the
local 100,000-record copy of unverified provenance. They have not been
independently reproduced from the public repository, which excludes the
dataset and evaluation files.

| Metric | Historical value |
|---|---:|
| Accuracy | 0.5669 |
| Precision (Placed) | 0.5754 |
| Recall (Placed) | 0.7814 |
| F1-score (Placed) | 0.6627 |
| ROC-AUC | 0.5819 |
| Majority-class baseline accuracy | 0.5446 |

These values match the locally retained prior `reports/final_metrics.csv`.
Some earlier screenshot values (accuracy 0.5667, precision 0.5753, recall
0.7803, and F1-score 0.6623) differ from that saved evaluation record. The
saved report is used here as the supported historical record; neither set of
values should be treated as a newly reproduced result.

Historical accuracy is 2.23 percentage points above the majority-class
baseline. ROC-AUC is close to random ranking, so the recorded predictive
signal is weak. These results do not establish performance on another dataset,
institution, or placement cycle.

## Data and responsible-use notes

- `salary_package_lpa` is excluded from the model inputs because in the
  inspected local copy it reveals placement outcome information.
- Gender, branch, and college tier are excluded from model inputs to reduce
  unfair prediction risks. Their exclusion does **not** eliminate bias or
  establish fairness.
- The local dataset's source, identity, and collection process have not been
  independently verified; its reuse and redistribution rights are unknown.
- The existing model artifact is included for the demo, but its training data's
  provenance and reuse rights are unverified. Dataset files, local databases,
  secrets, and row-level conflict reports remain excluded from Git.
- Predictions should only support preparation and human review. They must not
  be used to screen, rank, or deny a person opportunities.

PlaceWise is an educational prototype, not a validated real-world placement
assessment system. It cannot guarantee employment or placement.

## Live Streamlit app

The project README in Git history contains the following existing deployment
URL:

[Open PlaceWise on Streamlit](https://placementprediction-zgwcvxnwejoxfyxmxqmxnl.streamlit.app/)

The deployment may not reflect this repository snapshot. Its availability
does not validate the dataset, model, or predictions.
