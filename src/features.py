"""Shared feature extraction and frozen MiniLM encoder utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import ENCODER_MODEL_NAME, get_device


def load_sentence_encoder(
    model_name: str = ENCODER_MODEL_NAME, device: str | None = None
) -> SentenceTransformer:
    """Load frozen SentenceTransformer encoder on the chosen device."""
    target_device = device or get_device()
    return SentenceTransformer(model_name, device=target_device)


def encode_texts(
    texts: Iterable[str],
    encoder: SentenceTransformer | None = None,
    batch_size: int = 128,
    normalize_embeddings: bool = True,
) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings."""
    model = encoder or load_sentence_encoder()
    text_list = [str(t) for t in texts]
    embeddings = model.encode(
        text_list,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
    )
    return np.asarray(embeddings, dtype=np.float32)


def get_or_compute_embeddings(
    texts: Iterable[str],
    cache_path: Path,
    encoder: SentenceTransformer | None = None,
) -> np.ndarray:
    """Load cached embeddings if shape matches, otherwise compute and save."""
    text_list = [str(t) for t in texts]
    if cache_path.is_file():
        arr = np.load(cache_path)
        if arr.shape[0] == len(text_list):
            return arr
    arr = encode_texts(text_list, encoder=encoder)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr
