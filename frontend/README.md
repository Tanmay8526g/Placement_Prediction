# PlaceWise UI prototype

This dependency-free frontend follows the supplied pipeline:

`Home → Predict → Result`

with supporting routes for `Insights`, `Model`, and `About` plus responsive mobile layouts.

## Run

Open [index.html](./index.html) directly in a browser, or serve this folder with any static web server. The prediction form currently uses a local mock calculation so the UI can be reviewed before the backend/API is ready.

## Backend integration point

`backend.js` sends predictions and sign-in requests to the FastAPI service. To use this
prototype outside local development, set `window.PLACEWISE_API` in `config.js` to the public
base URL of that service, for example `https://your-api-service.example.com` (no trailing
slash). Do not use `localhost` for a public deployment: it refers to each visitor's own
computer.

Configure the backend's `FRONTEND_ORIGINS` to include the exact origin serving this
prototype, and deploy the API with the model artifact and a persistent database. For local
development, leave `PLACEWISE_API` empty and start FastAPI at `http://localhost:8000`.

The sign-in page currently supports login only. New-account registration is available in
the API but does not yet have a frontend form. Google login is disabled until OAuth is
configured.

The response contract for predictions is:

```json
{
  "probability": 0.62,
  "label": "Placed",
  "factors": [],
  "model_version": "..."
}
```
