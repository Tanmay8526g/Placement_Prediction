# Model artifacts

The existing `best_model.joblib` is retained in the local working copy. It was
trained using a dataset whose provenance and licence are unverified, so the
artifact is excluded from the next public repository snapshot and is not
validated for real placement decisions. The artifact is a joblib/pickle file;
only load it from trusted project code and data.

After obtaining and verifying a dataset whose terms permit your intended use,
you may recreate the artifact with:

```powershell
python -m src.train
python -m src.evaluate
```

`joblib`/pickle artifacts can execute code when loaded; do not load files from
untrusted sources. For deployment, provision a verified artifact through a
trusted artifact store or deployment process; do not add it to this repository.
