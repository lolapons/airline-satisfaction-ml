"""Configuración común: rutas, semilla y nombres de columnas."""
from pathlib import Path

SEED = 42
TEST_SIZE = 0.2

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "results" / "figures"
METRICS = ROOT / "results" / "metrics"

TRAIN_FILE = DATA_RAW / "train.csv"
TEST_FILE = DATA_RAW / "test.csv"

# Verificar con los nombres reales del CSV tras descargarlo
TARGET = "satisfaction"
ID_COL = "id"
