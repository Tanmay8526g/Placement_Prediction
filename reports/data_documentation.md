# PlaceWise Data Documentation

## Dataset and provenance

The expected file is `student_placement_prediction_dataset_2026.csv`, with
100,000 rows and 26 columns. The local copy used for the current evaluation
contains student attributes and scores, the `placement_status` target, and
`salary_package_lpa`. An earlier notebook described it as downloaded from
GitHub, but no source URL or provenance record substantiates that description.

A web search identified the Kaggle listing [Student Placement Prediction
Dataset 2026](https://www.kaggle.com/datasets/sehaj1104/student-placement-prediction-dataset-2026),
by `sehaj1104`, which describes synthetic data and reports a CC0 Public Domain
licence. This identifies a plausible source but does not establish that the
local copy came from that listing. The inspected local CSV is 16,588,102 bytes;
public GitHub copies found under the same filename are 21,451,634 bytes. The
file's exact provenance, identity, authorship, and applicable licence therefore
remain unverified. Do not redistribute it until confirmed.

The CSV is not tracked. Obtain a lawful copy from the dataset provider and
place it in `data/raw/`. Do not substitute fabricated or personally identifying
data. The local raw and processed copies inspected for this run each contain
100,000 rows and 26 columns, zero missing cells, zero exact duplicate rows,
and unique `student_id` values. No reuse licence for the project code is
asserted; the repository does not include a `LICENSE` file.

## Target and class distribution

`placement_status` is a binary classification target:

| Class | Rows | Share |
|---|---:|---:|
| Placed | 54,459 | 54.459% |
| Not Placed | 45,541 | 45.541% |

The resulting majority-class accuracy baseline is 54.46%.

## Feature selection and leakage controls

The model uses: `cgpa`, `internships_count`, `projects_count`,
`certifications_count`, `coding_skill_score`, `aptitude_score`,
`communication_skill_score`, `mock_interview_score`,
`attendance_percentage`, and `backlogs`.

- `student_id` is an identifier, not a predictive input.
- `salary_package_lpa` is excluded because every `Not Placed` record has salary
  zero and every `Placed` record has a positive salary. This is a direct
  outcome proxy.
- Gender, branch, and college tier are excluded from model inputs; their
  exclusion is a responsible-use choice and does not prove that the model is
  fair.
- Categorical fields are not inputs, so categorical encoding is unnecessary.

## Cleaning and preprocessing

The cleaning script removes exact duplicate records and validates required
columns, numeric feature types, target labels, and defensible score/CGPA bounds.
It does not clip invalid values. Invalid source records stop the pipeline and
must be checked against the source rather than guessed or silently altered.

Missing feature values are counted and preserved by cleaning, then median
imputation and standard scaling are fitted inside each training fold. This
prevents imputation/scaling statistics from using the held-out test data.
Rows without a target label cannot be used for supervised training and are
excluded with a logged warning.

The current source copy has no missing values, so imputation is available for
future incomplete data but does not change this run's records. All selected
inputs are numeric.

## Signal and limitations

The strongest observed numeric correlation with the target is backlogs
(`r = -0.0824`); internships (`r = 0.0635`) and projects (`r = 0.0610`) are also
small. These are associations, not causal evidence. Cross-validated and
held-out ROC-AUC are approximately 0.582, only modestly above random ranking.
Because provenance and collection design are unknown, the model's real-world
validity cannot be established from this dataset.
