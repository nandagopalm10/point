"""Relational metadata (PostgreSQL in deployment, SQLite for local runs/tests)."""
from __future__ import annotations

import time
import uuid

from sqlalchemy import JSON, BigInteger, Column, Float, ForeignKey, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from ..config import DATABASE_URL, ensure_dirs

Base = declarative_base()


def _id() -> str:
    return uuid.uuid4().hex


class Project(Base):
    __tablename__ = "projects"
    id = Column(String(32), primary_key=True, default=_id)
    name = Column(String(200), nullable=False)
    description = Column(Text, default="")
    config = Column(JSON, default=dict)
    created = Column(Float, default=time.time)


class Upload(Base):
    __tablename__ = "uploads"
    id = Column(String(32), primary_key=True, default=_id)
    project_id = Column(String(32), ForeignKey("projects.id"), nullable=False)
    filename = Column(String(400), nullable=False)
    size = Column(BigInteger, nullable=False)
    received = Column(BigInteger, default=0)
    sha256 = Column(String(64), nullable=True)        # client-declared
    sha256_verified = Column(String(64), nullable=True)
    status = Column(String(20), default="uploading")  # uploading | verifying | ready | failed
    path = Column(Text, nullable=False)
    meta = Column(JSON, default=dict)
    error = Column(Text, nullable=True)
    created = Column(Float, default=time.time)
    updated = Column(Float, default=time.time)


class JobRow(Base):
    __tablename__ = "jobs"
    id = Column(String(32), primary_key=True, default=_id)
    project_id = Column(String(32), ForeignKey("projects.id"), nullable=False)
    upload_ids = Column(JSON, default=list)
    config = Column(JSON, default=dict)
    status = Column(String(20), default="queued")  # queued | running | completed | failed | cancelled | interrupted
    dir = Column(Text, nullable=False)
    pid = Column(BigInteger, nullable=True)
    celery_id = Column(String(64), nullable=True)
    created = Column(Float, default=time.time)
    updated = Column(Float, default=time.time)
    error = Column(Text, nullable=True)


class CorrectionRow(Base):
    __tablename__ = "corrections"
    id = Column(String(32), primary_key=True)
    job_id = Column(String(32), ForeignKey("jobs.id"), nullable=False)
    op = Column(String(40), nullable=False)
    element_id = Column(String(64), nullable=True)
    payload = Column(JSON, default=dict)
    created = Column(Float, default=time.time)


ensure_dirs()
_engine_kwargs = {"connect_args": {"check_same_thread": False}} if DATABASE_URL.startswith("sqlite") else \
    {"pool_pre_ping": True}
engine = create_engine(DATABASE_URL, **_engine_kwargs)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db():
    Base.metadata.create_all(engine)
