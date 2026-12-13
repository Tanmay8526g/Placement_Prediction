from datetime import datetime, timezone
from urllib.parse import urlencode
import httpx
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from .auth import admin_user, create_token, current_user, hash_password, verify_password
from .config import ADMIN_EMAIL, FRONTEND_ORIGINS, GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, GOOGLE_REDIRECT_URI
from .database import Base, engine, get_db
from .ml_service import predict_student
from .models import Prediction, StudentProfile, User
from .schemas import LoginRequest, PredictionInput, PredictionResponse, ProfileResponse, RegisterRequest, TokenResponse, UserResponse

app = FastAPI(title="PlaceWise API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=FRONTEND_ORIGINS, allow_credentials=FRONTEND_ORIGINS != ["*"], allow_methods=["*"], allow_headers=["*"])

@app.on_event("startup")
def startup() -> None:
    Base.metadata.create_all(bind=engine)

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "placewise-api"}

@app.post("/auth/register", response_model=TokenResponse, status_code=201)
def register(data: RegisterRequest, db: Session = Depends(get_db)):
    email = str(data.email).lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists")
    role = "admin" if ADMIN_EMAIL and email == ADMIN_EMAIL.lower() else "student"
    user = User(email=email, full_name=data.full_name, password_hash=hash_password(data.password), role=role)
    db.add(user); db.commit(); db.refresh(user)
    return TokenResponse(access_token=create_token(user), user=user)

@app.post("/auth/login", response_model=TokenResponse)
def login(data: LoginRequest, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == str(data.email).lower()))
    if not user or not verify_password(data.password, user.password_hash):
        raise HTTPException(401, "Invalid email or password")
    return TokenResponse(access_token=create_token(user), user=user)

@app.get("/auth/me", response_model=UserResponse)
def me(user: User = Depends(current_user)):
    return user

@app.get("/auth/google")
def google_login():
    if not GOOGLE_CLIENT_ID:
        raise HTTPException(503, "Google login is not configured. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET.")
    params = {"client_id": GOOGLE_CLIENT_ID, "redirect_uri": GOOGLE_REDIRECT_URI, "response_type": "code", "scope": "openid email profile", "access_type": "offline", "prompt": "select_account"}
    return RedirectResponse("https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params))

@app.get("/auth/google/callback")
async def google_callback(code: str = Query(...), db: Session = Depends(get_db)):
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        raise HTTPException(503, "Google login is not configured")
    async with httpx.AsyncClient(timeout=10) as client:
        token_response = await client.post("https://oauth2.googleapis.com/token", data={"code": code, "client_id": GOOGLE_CLIENT_ID, "client_secret": GOOGLE_CLIENT_SECRET, "redirect_uri": GOOGLE_REDIRECT_URI, "grant_type": "authorization_code"})
        token_response.raise_for_status()
        access_token = token_response.json()["access_token"]
        profile_response = await client.get("https://openidconnect.googleapis.com/v1/userinfo", headers={"Authorization": f"Bearer {access_token}"})
        profile_response.raise_for_status()
    profile = profile_response.json()
    user = db.scalar(select(User).where(User.email == profile["email"].lower()))
    if not user:
        user = User(email=profile["email"].lower(), full_name=profile.get("name"), google_sub=profile.get("sub"), role="student")
        db.add(user); db.commit(); db.refresh(user)
    return {"access_token": create_token(user), "user": UserResponse.model_validate(user).model_dump()}

@app.post("/api/predict", response_model=PredictionResponse)
def create_prediction(data: PredictionInput, db: Session = Depends(get_db)):
    values = data.model_dump()
    try:
        result = predict_student(values)
    except FileNotFoundError as exc:
        raise HTTPException(503, "Model artifact is not available") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if result.probability is None:
        return PredictionResponse(
            id=None, probability=None, label=result.label,
            model_version=result.model_version,
            created_at=datetime.now(timezone.utc), input_snapshot=values,
            factors=result.factors or [],
            probability_supported=False, saved=False,
        )
    prediction = Prediction(probability=result.probability, label=result.label, model_version=result.model_version, input_snapshot=values)
    db.add(prediction); db.commit(); db.refresh(prediction)
    return PredictionResponse(
        id=prediction.id, probability=prediction.probability,
        label=prediction.label, model_version=prediction.model_version,
        created_at=prediction.created_at, input_snapshot=prediction.input_snapshot,
        factors=result.factors or [], probability_supported=True, saved=True,
    )

@app.post("/api/me/predict", response_model=PredictionResponse)
def create_saved_prediction(data: PredictionInput, db: Session = Depends(get_db), user: User = Depends(current_user)):
    values = data.model_dump()
    try:
        result = predict_student(values)
    except FileNotFoundError as exc:
        raise HTTPException(503, "Model artifact is not available") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    profile = db.scalar(select(StudentProfile).where(StudentProfile.user_id == user.id))
    if profile:
        for key, value in values.items(): setattr(profile, key, value)
    else:
        profile = StudentProfile(user_id=user.id, **values)
        db.add(profile)
    if result.probability is None:
        db.commit()
        return PredictionResponse(
            id=None, probability=None, label=result.label,
            model_version=result.model_version,
            created_at=datetime.now(timezone.utc), input_snapshot=values,
            factors=result.factors or [],
            probability_supported=False, saved=False,
        )
    prediction = Prediction(user_id=user.id, probability=result.probability, label=result.label, model_version=result.model_version, input_snapshot=values)
    db.add(prediction); db.commit(); db.refresh(prediction)
    return PredictionResponse(
        id=prediction.id, probability=prediction.probability,
        label=prediction.label, model_version=prediction.model_version,
        created_at=prediction.created_at, input_snapshot=prediction.input_snapshot,
        factors=result.factors or [], probability_supported=True, saved=True,
    )

@app.get("/api/me/profile", response_model=ProfileResponse | None)
def get_profile(db: Session = Depends(get_db), user: User = Depends(current_user)):
    return db.scalar(select(StudentProfile).where(StudentProfile.user_id == user.id))

@app.get("/api/me/predictions", response_model=list[PredictionResponse])
def prediction_history(db: Session = Depends(get_db), user: User = Depends(current_user)):
    return list(db.scalars(select(Prediction).where(Prediction.user_id == user.id).order_by(Prediction.created_at.desc())))

@app.get("/api/admin/summary")
def admin_summary(db: Session = Depends(get_db), _: User = Depends(admin_user)):
    total_users = db.scalar(select(func.count(User.id))) or 0
    total_predictions = db.scalar(select(func.count(Prediction.id))) or 0
    placed = db.scalar(select(func.count(Prediction.id)).where(Prediction.label == "Placed")) or 0
    return {"users": total_users, "predictions": total_predictions, "placed_predictions": placed, "not_placed_predictions": total_predictions - placed}
