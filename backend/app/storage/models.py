"""Database schema. Only statuses, counts and timestamps: no images, no identities.

* ``status_events`` - append-only log, the source of truth.
* ``runs`` - stretches of time a camera was actually watched; time outside
  runs is never counted as occupied.
* ``tables`` - latest known state per table (a cache for the API).

TODO: migrations (Alembic, MIT) once the schema stabilises; for now create_all().
"""

from __future__ import annotations

from sqlalchemy import Boolean, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class RunORM(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    camera_id: Mapped[str] = mapped_column(String(64), index=True)
    started_at: Mapped[float] = mapped_column(Float)
    last_seen_at: Mapped[float] = mapped_column(Float)
    ended_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    end_reason: Mapped[str | None] = mapped_column(
        String(32), nullable=True
    )  # stopped | offline | interrupted


class StatusEventORM(Base):
    __tablename__ = "status_events"
    __table_args__ = (Index("ix_events_table_time", "camera_id", "table_id", "at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("runs.id"), nullable=True)
    camera_id: Mapped[str] = mapped_column(String(64))
    table_id: Mapped[str] = mapped_column(String(64))
    old_status: Mapped[str] = mapped_column(String(32))
    new_status: Mapped[str] = mapped_column(String(32))
    at: Mapped[float] = mapped_column(Float)
    effective_at: Mapped[float] = mapped_column(Float)
    people: Mapped[int] = mapped_column(Integer, default=0)
    max_people: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source: Mapped[str] = mapped_column(String(16), default="auto")
    action: Mapped[str | None] = mapped_column(String(32), nullable=True)
    reserved: Mapped[bool] = mapped_column(Boolean, default=False)


class TableORM(Base):
    __tablename__ = "tables"

    camera_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    table_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), default="")
    status: Mapped[str] = mapped_column(String(32), default="unknown")
    reserved: Mapped[bool] = mapped_column(Boolean, default=False)
    people: Mapped[int] = mapped_column(Integer, default=0)
    status_since: Mapped[float | None] = mapped_column(Float, nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True)  # False once removed from the layout
