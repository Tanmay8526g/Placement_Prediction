from pathlib import Path
import os
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT_DIR / "models" / "best_model.joblib"))
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT_DIR / 'placewise.db'}")
JWT_SECRET = os.getenv("JWT_SECRET", "")
if not JWT_SECRET or JWT_SECRET == "change-this-secret-before-deployment":
    raise RuntimeError(
        "Set JWT_SECRET to a unique, random value before starting the API."
    )
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))
FRONTEND_ORIGINS = [item.strip() for item in os.getenv("FRONTEND_ORIGINS", "*").split(",")]
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "")
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8000/auth/google/callback")
