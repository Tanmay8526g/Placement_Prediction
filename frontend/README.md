# PlaceWise UI prototype

This dependency-free frontend follows the supplied pipeline:

`Home → Predict → Result`

with supporting routes for `Insights`, `Model`, and `About` plus responsive mobile layouts.

## Run

Open [index.html](./index.html) directly in a browser, or serve this folder with any static web server. This is a UI prototype, not an offline predictor. Prediction requires the configured FastAPI service; without it, the page displays placeholders and reports that the API is unavailable. The displayed evaluation figures link to the project's generated reports and describe only the local dataset of unverified provenance.

## Backend integration point

`backend.js` sends predictions and sign-in requests to the FastAPI service. To use this
prototype outside local development, set `window.PLACEWISE_API` in `config.js` to the public
base URL of that service, for example `https://your-api-service.example.com` (no trailing
slash). Do not use `localhost` for a public deployment: it refers to each visitor's own
computer.

Configure the backend's `FRONTEND_ORIGINS` to include the exact origin serving this
prototype. Provision a trusted model artifact and persistent database through the
deployment's approved process; the repository intentionally excludes the model
artifact and dataset. For local development, leave `PLACEWISE_API` empty and start
FastAPI at `http://localhost:8000`.

The sign-in page currently supports login only. New-account registration is available in
the API but does not yet have a frontend form. Google login is disabled until OAuth is
configured.

Prediction responses are expected to follow this contract:

```json
{
  "id": null,
  "probability": null,
  "label": "Placed",
  "model_version": "best_model.joblib",
  "probability_supported": false,
  "saved": false
}
```

Until independent calibration evidence is available, the API returns
`probability: null`, `probability_supported: false`, and does not create a
prediction-history record. The UI then displays the label only.
