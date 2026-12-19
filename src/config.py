from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "CICIDS2017_300K_With_Missing_Values.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
TARGET = "Attack Type"
TEST_SIZE = 0.20
RANDOM_STATE = 42
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
