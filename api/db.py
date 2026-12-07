import os
import re
from datetime import datetime

from sqlalchemy import JSON, Float, Index, String, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

# Accept a plain postgres:// URL (Supabase, Neon...) so the API and the agent can share one DATABASE_URL.
DATABASE_URL = re.sub(r"^postgres(ql)?://", "postgresql+psycopg://", os.getenv("DATABASE_URL", "sqlite:///./voicedesk.db"))
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
Session = sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class Booking(Base):
    __tablename__ = "bookings"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    phone: Mapped[str] = mapped_column(String(20), index=True)
    service: Mapped[str] = mapped_column(String(50))
    start_at: Mapped[datetime]
    status: Mapped[str] = mapped_column(String(10), default="booked")  # booked | cancelled
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)

    # One live appointment per department per slot; cancelled rows free it. The DB, not app code, stops double-booking.
    __table_args__ = (
        Index(
            "one_booking_per_department_slot",
            "service",
            "start_at",
            unique=True,
            postgresql_where=text("status = 'booked'"),
            sqlite_where=text("status = 'booked'"),
        ),
    )


class Handoff(Base):
    __tablename__ = "handoffs"
    id: Mapped[int] = mapped_column(primary_key=True)
    room: Mapped[str] = mapped_column(String(100), unique=True)
    reason: Mapped[str] = mapped_column(String(300))
    status: Mapped[str] = mapped_column(String(10), default="waiting")  # waiting | accepted
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)
    accepted_at: Mapped[datetime | None]


class Call(Base):
    __tablename__ = "calls"
    id: Mapped[int] = mapped_column(primary_key=True)
    room: Mapped[str] = mapped_column(String(100), unique=True)
    started_at: Mapped[datetime]
    ended_at: Mapped[datetime | None]
    intent: Mapped[str | None] = mapped_column(String(20))
    transcript: Mapped[list] = mapped_column(JSON, default=list)  # [{role, text, at}]
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)  # latency + usage per call
    cost_inr: Mapped[float] = mapped_column(Float, default=0.0)


# ponytail: create_all instead of Alembic; add Alembic at the first schema change after deploy.
def init_db() -> None:
    Base.metadata.create_all(engine)
