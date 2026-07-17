"""
以图搜图系统 — 配置文件模板
复制为 config.py 并根据实际环境修改
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
IMAGE_LIBRARY_DIR = BASE_DIR / "image_library"
FEATURE_DB_DIR = BASE_DIR / "feature_db"
for d in [UPLOAD_DIR, IMAGE_LIBRARY_DIR, FEATURE_DB_DIR]:
    os.makedirs(d, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tiff", ".tif", ".jfif"}
MAX_FILE_SIZE = 10 * 1024 * 1024
TARGET_IMAGE_SIZE = (224, 224)
FEATURE_MODEL = os.getenv("FEATURE_MODEL", "vgg16")
DEFAULT_SIMILARITY = os.getenv("DEFAULT_SIMILARITY", "cosine")
TOP_N_RESULTS = 20
SECRET_KEY = os.getenv("SECRET_KEY", "change-me-in-production")
DEBUG = os.getenv("DEBUG", "true").lower() == "true"
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 5000))

FEATURE_FILE = FEATURE_DB_DIR / "features.npy"
INDEX_FILE = FEATURE_DB_DIR / "paths.json"

# MySQL
MYSQL_ENABLED = True
MYSQL_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", 3306)),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", "your_password"),
    "database": os.getenv("MYSQL_DATABASE", "anime_search"),
    "charset": "utf8mb4",
}

# trace.moe
TRACE_MOE_ENABLED = True
TRACE_MOE_TIMEOUT = 10
TRACE_MOE_MAX_RPM = 5
TRACE_MOE_MIN_CONFIDENCE = 0.5

# 检索
LOCAL_MATCH_THRESHOLD = 0.85
