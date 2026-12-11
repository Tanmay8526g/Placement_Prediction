# PlaceWise backend

## Local run

From the repository root:

```powershell
pip install -r requirements-web.txt
uvicorn backend.main:app --reload --port 8000
```

The API creates `placewise.db` automatically for local development. Set `DATABASE_URL` to a PostgreSQL connection string for deployment.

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

The prediction service uses the existing `models/best_model.joblib` and the ten feature fields defined in `src/predict.py`.
