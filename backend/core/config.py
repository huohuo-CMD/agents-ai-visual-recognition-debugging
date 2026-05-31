"""
Application configuration
"""
import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"
DB_PATH = BASE_DIR / "logs" / "detections.db"

# Model config
MODEL_PATH = os.getenv("FIRE_MODEL_PATH", str(MODEL_DIR / "fire_resnet18_best.pth"))
MODEL_BACKBONE = os.getenv("MODEL_BACKBONE", "resnet18")  # resnet18, mobilenet_v3_small
INPUT_SIZE = 224
DEVICE = os.getenv("DEVICE", "auto")  # auto, cuda, cpu

# Detection config
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.65"))
ALARM_COOLDOWN_SECONDS = int(os.getenv("ALARM_COOLDOWN_SECONDS", "5"))
TEMPORAL_BUFFER_SIZE = int(os.getenv("TEMPORAL_BUFFER_SIZE", "8"))
TEMPORAL_AGREEMENT_RATIO = float(os.getenv("TEMPORAL_AGREEMENT_RATIO", "0.6"))

# Performance config
ENABLE_QUANTIZATION = os.getenv("ENABLE_QUANTIZATION", "true").lower() == "true"
ASYNC_DB_WRITE = os.getenv("ASYNC_DB_WRITE", "true").lower() == "true"
DB_WRITE_INTERVAL = float(os.getenv("DB_WRITE_INTERVAL", "1.0"))  # seconds

# Camera config
DEFAULT_CAMERA_ID = int(os.getenv("DEFAULT_CAMERA_ID", "0"))
FRAME_SKIP = int(os.getenv("FRAME_SKIP", "2"))  # Process every Nth frame

# Web config
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
WS_HEARTBEAT_INTERVAL = 30

# Alarm levels
ALARM_LEVELS = {
    "safe": {"threshold": 0.0, "label": "安全", "color": "#2ed573"},
    "warning": {"threshold": 0.50, "label": "预警", "color": "#ffa502"},
    "alert": {"threshold": 0.70, "label": "警戒", "color": "#ff6348"},
    "critical": {"threshold": 0.85, "label": "紧急", "color": "#e94560"},
}

# Ensure directories exist
for d in [DATA_DIR, MODEL_DIR, LOG_DIR, DATA_DIR / "train" / "fire", DATA_DIR / "train" / "non_fire",
          DATA_DIR / "val" / "fire", DATA_DIR / "val" / "non_fire"]:
    d.mkdir(parents=True, exist_ok=True)
