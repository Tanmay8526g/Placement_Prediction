# Data

The source dataset is not included or tracked in this repository. The local
copy's provenance, licence, authorship, and collection methodology could not
be verified.

A possible source to investigate is the [Kaggle Student Placement Prediction
Dataset 2026 listing](https://www.kaggle.com/datasets/sehaj1104/student-placement-prediction-dataset-2026),
which reports a CC0 Public Domain licence. This listing is not proof of the
local copy's origin or rights. Before use, download directly from the
provider, verify its current licence and terms, and confirm the file schema.
Alternatively, choose a source whose terms explicitly permit your intended
use. Keep a local provenance record with the source URL, download date,
licence, and file hash. Re-run the pipeline and report new results for any
downloaded file; do not assume it matches the unverified copy previously
evaluated.

Save it as
`data/raw/student_placement_prediction_dataset_2026.csv`, then run:

```powershell
python -m src.cleaning
```

This validates the schema, types, categories and sensible value bounds,
removes exact duplicate rows, and writes
`data/processed/cleaned_placement_data.csv`. It does not silently clip invalid
values or fill missing data. Raw and processed CSV files are git-ignored; do
not add private or personally identifying student data to version control.

## Attached train/validation/test split

The separately attached files `train.csv`, `validation.csv`, and `test.csv`
contain 10,000 rows in aggregate and 11 source columns. They use a different
schema from the original project dataset. Their provenance, author, and licence
have not been provided, so they are not evidence of a freely redistributable
dataset and must remain local.

The local copies are stored in:

```text
data/raw/placement_splits/train.csv
data/raw/placement_splits/validation.csv
data/raw/placement_splits/test.csv
```

Run:

```powershell
python -m src.placement_splits
```

The adapter normalizes source names, validates ranges and target labels,
preserves missing values, removes exact duplicates within a split, and checks
feature overlap both within and across splits. The supplied training split has
43 excess exact duplicate rows (83 rows belong to duplicate groups). Across
split pairs there are 37 matching row pairs when duplicate multiplicity is
included, or 35 distinct shared feature vectors counted pairwise. Five of
those cross-split vectors have conflicting target labels (3 train/validation
and 2 train/test); three additional contradictory feature vectors occur within
the training file. In total, 8 feature combinations have conflicting labels
across 16 source-row occurrences. The pipeline refuses to train with these
splits as-is. Do not change labels; request a corrected, documented source or
use a coherent, permitted dataset before training.

The detailed row-level investigation is saved locally as
`reports/conflicting_records_report.csv` and
`reports/conflicting_records_report.md`. Both files are Git-ignored because
they disclose values from data whose identity and redistribution rights are
unverified. Do not publish these records unless provenance and permission are
confirmed.

The attached local files have these SHA-256 hashes:

```text
train.csv: c9ee94194761275e2c4f5c6296b51490d32a5a4084a857036d2a2bf22b38fbad
validation.csv: 6c3fd9fa80066a9de3d69215000dce87a9fb2ca3d3452d1a875a613fd2cec62f
test.csv: 8b9dc66f45cbedb6a48a64bec8fbb04664f2bea8d2e678a8f47cae80e8c59484
```
