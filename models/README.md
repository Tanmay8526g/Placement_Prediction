# Model artifacts

`best_model.joblib` is included in this repository to support prototype
inference. It was trained using a dataset whose provenance, licence, and
redistribution rights have not been independently verified, and it is not
validated for real placement decisions.

The artifact uses joblib/pickle serialization, which can execute code when
loaded. Only load this repository's artifact in the project environment; do
not load model files from untrusted sources.

After obtaining and verifying a dataset whose terms permit your intended use,
you may recreate the artifact with:

```powershell
python -m src.train
python -m src.evaluate
```

The included model's probability output is not considered reliably calibrated.
The app may display the raw model score as a percentage, but it is not a
probability of placement. Re-training or independent validation is outside the
scope of this prototype publication.
