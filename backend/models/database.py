"""
Database models and session management
"""
import json
from datetime import datetime
from typing import Optional, List

from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Boolean, Text
from sqlalchemy.orm import declarative_base, sessionmaker

from core.config import DB_PATH

Base = declarative_base()
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class DetectionRecord(Base):
    """Stores detection events persistently."""
    __tablename__ = "detections"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    camera_id = Column(Integer, default=0)
    has_fire = Column(Boolean, index=True)
    confidence = Column(Float)
    alarm_level = Column(String(16))
    is_safe = Column(Boolean)
    speed_ms = Column(Float)
    temporal_score = Column(Float)
    boxes_json = Column(Text)  # JSON array of bounding boxes
    frame_path = Column(String(256), nullable=True)  # Optional saved frame path
    sensor_temp = Column(Float, nullable=True)
    sensor_smoke = Column(Float, nullable=True)
    sensor_co = Column(Float, nullable=True)
    notes = Column(Text, nullable=True)


class AlarmEvent(Base):
    """Stores alarm trigger events for audit."""
    __tablename__ = "alarms"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    camera_id = Column(Integer, default=0)
    alarm_level = Column(String(16))
    confidence = Column(Float)
    acknowledged = Column(Boolean, default=False)
    acknowledged_at = Column(DateTime, nullable=True)
    acknowledged_by = Column(String(64), nullable=True)
    frame_path = Column(String(256), nullable=True)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def save_detection(db, result, camera_id=0, frame_path=None) -> DetectionRecord:
    """Helper to save a detection result."""
    record = DetectionRecord(
        camera_id=camera_id,
        has_fire=result.has_fire,
        confidence=result.confidence,
        alarm_level=result.alarm_level,
        is_safe=result.is_safe,
        speed_ms=result.speed_ms,
        temporal_score=result.temporal_score,
        boxes_json=json.dumps(result.boxes),
        frame_path=frame_path,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_recent_detections(db, limit: int = 100, has_fire: Optional[bool] = None) -> List[DetectionRecord]:
    query = db.query(DetectionRecord).order_by(DetectionRecord.timestamp.desc())
    if has_fire is not None:
        query = query.filter(DetectionRecord.has_fire == has_fire)
    return query.limit(limit).all()


def get_stats(db) -> dict:
    """Get detection statistics."""
    total = db.query(DetectionRecord).count()
    fire_count = db.query(DetectionRecord).filter(DetectionRecord.has_fire == True).count()
    return {
        "total_detections": total,
        "fire_detections": fire_count,
        "safe_detections": total - fire_count,
        "fire_ratio": round(fire_count / max(total, 1) * 100, 2)
    }
