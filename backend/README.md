# PlaceWise backend

## Local API prototype

From the repository root:

```powershell
py -3 -m venv .venv-api
.\.venv-api\Scripts\Activate.ps1
python -m pip install -r requirements-web.txt
Copy-Item .env.example .env
uvicorn backend.main:app --reload --port 8000
```

Set a unique, random `JWT_SECRET` in `.env` before starting the API. The service
refuses to start with an unset secret or the example placeholder. The API creates
`placewise.db` automatically for local development. Set `DATABASE_URL` to a
persistent PostgreSQL connection string for deployment.

## Endpoints

- `GET /health`
- `POST /auth/register`
- `POST /auth/login`
- `GET /auth/google` and `/auth/google/callback` (requires Google OAuth environment variables)
- `POST /api/predict` for anonymous predictions
- `POST /api/me/predict` for authenticated, saved predictions
- `GET /api/me/profile`
- `GET /api/me/predictions`
- `GET /api/admin/summary` for the configured admin account

The prediction service expects a trusted, locally provisioned
`models/best_model.joblib` and the ten fields defined in `src/features.py`.
The existing model was trained from data whose provenance and licence are
unverified. It is retained locally but excluded from the next public repository
snapshot; the current local model must not be treated as validated for real
placement decisions. Provision an artifact trained from a verified, permitted
dataset through the deployment's approved process.
Until probability calibration is validated on an
independent, representative cohort, the endpoint returns the predicted label
without persisting an unsupported probability or creating a prediction-history
entry.

The anonymous endpoint stores input snapshots for predictions with supported
probabilities. Configure retention and privacy controls before exposing this
prototype to real student data.
