# PlaceWise UI prototype

This dependency-free frontend follows the supplied pipeline:

`Home → Predict → Result`

with supporting routes for `Insights`, `Model`, and `About` plus responsive mobile layouts.

## Run

Open [index.html](./index.html) directly in a browser, or serve this folder with any static web server. The prediction form currently uses a local mock calculation so the UI can be reviewed before the backend/API is ready.

## Backend integration point

Replace the submit handler in `app.js` with a request to the eventual prediction endpoint. Keep the response contract shaped around:

```json
{
  "probability": 0.62,
  "label": "Placed",
  "factors": [],
  "model_version": "..."
}
```
