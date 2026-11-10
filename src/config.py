"""Paths used across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
REFERENCE = ROOT / "reference"
REPORT = ROOT / "report"
TICKS = RAW / "ticks" / "EURNOK"
