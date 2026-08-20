
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

_kagglehub_cache_raw = os.environ.get("KAGGLEHUB_CACHE", "data/kagglehub_cache")
KAGGLEHUB_CACHE = str((PROJECT_ROOT / _kagglehub_cache_raw).resolve())
os.environ["KAGGLEHUB_CACHE"] = KAGGLEHUB_CACHE
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC_TRANSACTIONS = "transactions"
KAFKA_TOPIC_FRAUD_PREDICTIONS = "fraud_predictions"
KAFKA_TOPIC_ALERTS = "alerts"
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")

# Human-review routing thresholds on fraud_probability. Below LOW_RISK_THRESHOLD
# -> LOW_RISK; at/above HIGH_RISK_THRESHOLD -> HIGH_RISK (auto-enters HUMAN_REVIEW);
# in between -> MEDIUM_RISK. Distinct from the ML risk_category bands (LOW/MEDIUM/
# HIGH/CRITICAL) used since the real-time scoring phase -- this is the review
# workflow's own routing axis, kept separately configurable on purpose.
LOW_RISK_THRESHOLD = float(os.environ.get("LOW_RISK_THRESHOLD", "0.1"))
HIGH_RISK_THRESHOLD = float(os.environ.get("HIGH_RISK_THRESHOLD", "0.5"))
