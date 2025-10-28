"""
Module: Global Configuration Settings
-------------------------------------

Central configuration file for all pipeline components.
Loads environment variables from `.env` while providing
default fallbacks for local or Docker-based execution.

Structure:
    - Defines project root and data paths
    - Configures embedding model and chunking parameters
    - Ensures consistent, centralized access to settings

Environment Variables:
    GROQ_API_KEY
    INDEX_DIR
    EMBEDDING_MODEL
    CHUNK_SIZE
    CHUNK_OVERLAP

Example:
    from src.config.settings import INDEX_DIR, EMBEDDING_MODEL
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import json
# Load environment variables
load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]

# Use environment variables with defaults (fallbacks)
DATA_DIR = ROOT_DIR / "data"
INDEX_DIR = ROOT_DIR / os.getenv("INDEX_DIR", "data/fatapi_faiss_index")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 700))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 0))

GROQ_API_KEY = (os.getenv("GROQ_API_KEY"))

try:
    URL_GROUPS = json.loads(os.getenv("URL_GROUPS", "{}"))
except json.JSONDecodeError as e:
    raise ValueError(
        f"Expected valid JSON, but got: {os.getenv('URL_GROUPS')}\n"
        f"Error: {e}"
    )