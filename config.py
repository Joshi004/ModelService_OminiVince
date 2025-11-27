"""
Configuration settings for OmniVinci Service
"""
import os
from pathlib import Path

# Model Configuration
MODEL_NAME = "nvidia/omnivinci"
MODEL_PATH = "/home/naresh/models/omnivinci"
DEVICE = "auto"  # auto-detect GPU or use CPU
TORCH_DTYPE = "float16"

# Model Parameters
NUM_VIDEO_FRAMES = 128
AUDIO_LENGTH = "max_3600"
LOAD_AUDIO_IN_VIDEO = True
MAX_NEW_TOKENS = 1024

# Server Configuration
HOST = "0.0.0.0"
PORT = 8001

# File Upload Configuration
UPLOAD_DIR = Path(__file__).parent / "uploads"
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500 MB
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}

# URL Download Configuration
DOWNLOAD_TIMEOUT = 30  # seconds
ALLOWED_URL_SCHEMES = {"http", "https"}

# Ensure directories exist
os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

