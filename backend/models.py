from __future__ import annotations
from datetime import datetime
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from .database import Base

class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(160), nullable=True)
    password_hash: Mapped[str] = mapped_column(Text, nullable=True)
    google_sub: Mapped[str] = mapped_column(String(255), unique=True, nullable=True)
    role: Mapped[str] = mapped_column(String(20), default="student")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    profile: Mapped[StudentProfile] = relationship(back_populates="user", cascade="all, delete-orphan")
    predictions: Mapped[list[Prediction]] = relationship(back_populates="user", cascade="all, delete-orphan")

class StudentProfile(Base):
    __tablename__ = "student_profiles"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), unique=True, index=True)
    cgpa: Mapped[float] = mapped_column(Float)
    internships_count: Mapped[int] = mapped_column(Integer)
    projects_count: Mapped[int] = mapped_column(Integer)
    certifications_count: Mapped[int] = mapped_column(Integer)
    coding_skill_score: Mapped[float] = mapped_column(Float)
    aptitude_score: Mapped[float] = mapped_column(Float)
    communication_skill_score: Mapped[float] = mapped_column(Float)
    mock_interview_score: Mapped[float] = mapped_column(Float)
    attendance_percentage: Mapped[float] = mapped_column(Float)
    backlogs: Mapped[int] = mapped_column(Integer)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    user: Mapped[User] = relationship(back_populates="profile")

class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    probability: Mapped[float] = mapped_column(Float)
    label: Mapped[str] = mapped_column(String(30))
    model_version: Mapped[str] = mapped_column(String(80), default="best_model.joblib")
    input_snapshot: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    user: Mapped[User] = relationship(back_populates="predictions")
