"""
Pydantic schemas for API validation
"""
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


class DetectionResultSchema(BaseModel):
    has_fire: bool
    confidence: float
    alarm_level: str
    alarm_label: str
    alarm_color: str
    boxes: List[dict]
    speed_ms: float
    temporal_score: float
    is_safe: bool


class HistoryRecordSchema(BaseModel):
    id: int
    timestamp: datetime
    camera_id: int
    has_fire: bool
    confidence: float
    alarm_level: str
    is_safe: bool
    speed_ms: float
    boxes: List[dict]


class StatsSchema(BaseModel):
    total_detections: int
    fire_detections: int
    safe_detections: int
    fire_ratio: float
