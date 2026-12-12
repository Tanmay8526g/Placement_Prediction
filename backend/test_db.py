"""Safely verify the configured database connection.

Run from the repository root after setting DATABASE_URL in .env:
    python backend/test_db.py
"""
from backend.config import DATABASE_URL
from sqlalchemy import create_engine, text

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is not configured")

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
with engine.connect() as connection:
    print(connection.execute(text("SELECT version();")).scalar())
