from datetime import datetime
from pydantic import BaseModel, ConfigDict, EmailStr, Field

class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)
    full_name: str = Field(min_length=2, max_length=160)

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: EmailStr
    full_name: str | None
    role: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse

class PredictionInput(BaseModel):
    cgpa: float = Field(ge=0, le=10)
    internships_count: int = Field(ge=0, le=8)
    projects_count: int = Field(ge=0, le=13)
    certifications_count: int = Field(ge=0, le=11)
    coding_skill_score: float = Field(ge=0, le=100)
    aptitude_score: float = Field(ge=0, le=100)
    communication_skill_score: float = Field(ge=0, le=100)
    mock_interview_score: float = Field(ge=0, le=100)
    attendance_percentage: float = Field(ge=0, le=100)
    backlogs: int = Field(ge=0, le=6)

class PredictionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None
    probability: float | None
    label: str
    model_version: str
    created_at: datetime
    input_snapshot: dict
    factors: list[dict[str, str | float]] = Field(default_factory=list)
    probability_supported: bool = True
    saved: bool = True

class ProfileResponse(PredictionInput):
    model_config = ConfigDict(from_attributes=True)
