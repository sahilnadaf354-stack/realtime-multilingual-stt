from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Text, Float, DateTime
from database import Base

class Transcription(Base):
    __tablename__ = "transcriptions"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(150), default="Live Session")
    transcript_text = Column(Text, nullable=False)
    detected_languages = Column(String(100), default="hi/en")
    duration_seconds = Column(Float, default=0.0)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )