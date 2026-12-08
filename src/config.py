"""Project configuration, paths, constants, and reproducibility utilities."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_TITLE = "Pseudo-Labeling for Fine-Grained Banking Intent"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PROCESSED_DIR = ARTIFACTS_DIR / "processed"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
VISUALIZATIONS_DIR = ROOT_DIR / "figures"
SCREENSHOTS_DIR = ROOT_DIR / "streamlit" / "screenshots"

EXPECTED_DATASET_HASHES: dict[str, str] = {
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
    "LICENSE.txt": "7e7170e3cebf88a9f60c7b8421418323c09304da1af4d5e90f4da1dc1c8a2661",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
}

SEEDS: list[int] = [42, 123, 2026]
BUDGETS: list[int] = [5, 10]
VAL_RATIO: float = 0.15
VAL_SPLIT_SEED: int = 42

ENCODER_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SSL_ROUNDS: int = 3
MAX_INPUT_CHARS: int = 500
DEFAULT_ABSTAIN_THRESHOLD: float = 0.35


def get_artifact_dirs(smoke: bool = False) -> dict[str, Path]:
    """Return isolated artifact directories for normal or smoke runs."""
    base = ARTIFACTS_DIR / "smoke" if smoke else ARTIFACTS_DIR
    dirs = {
        "base": base,
        "processed": base / "processed",
        "models": base / "models",
        "metrics": base / "metrics",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def normalize_text(text: Any) -> str:
    """Normalize text by casefolding and collapsing whitespace."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    return " ".join(str(text).casefold().split())


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def set_global_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    """Return available compute device ('cuda' or 'cpu')."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def collect_environment_info() -> dict[str, Any]:
    """Collect runtime environment, Python, hardware, and key package versions."""
    import matplotlib
    import pandas
    import sentence_transformers
    import sklearn
    import streamlit
    import transformers

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "device": get_device(),
        "cuda_available": bool(torch.cuda.is_available()),
        "packages": {
            "numpy": np.__version__,
            "pandas": pandas.__version__,
            "scikit-learn": sklearn.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sentence-transformers": sentence_transformers.__version__,
            "matplotlib": matplotlib.__version__,
            "streamlit": streamlit.__version__,
        },
    }


def save_json(data: Any, path: Path) -> None:
    """Write JSON file using UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Any:
    """Read JSON file using UTF-8 encoding."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
