from __future__ import annotations
from typing import Optional
import os
from dotenv import load_dotenv

# Load .env at import time (idempotent)
load_dotenv()

def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value

def get_env(name: str, default: Optional[str] = None) -> Optional[str]:
    return os.getenv(name, default)
