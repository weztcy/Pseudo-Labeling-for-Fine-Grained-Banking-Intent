"""Shared inference pipeline for local checkpoint loading and intent routing."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    DEFAULT_ABSTAIN_THRESHOLD,
    MAX_INPUT_CHARS,
    MODELS_DIR,
    ROOT_DIR,
    load_json,
)
from src.features import encode_texts, load_sentence_encoder


@dataclass
class IntentPrediction:
    """Structured inference result returned for a single customer query."""

    query: str
    model_key: str
    top1_intent: str
    top1_confidence: float
    top2_intent: str
    top2_confidence: float
    top3_intent: str
    top3_confidence: float
    margin: float
    abstain_threshold: float
    needs_review: bool
    top3: list[dict[str, Any]]


def validate_query_text(text: Any, max_chars: int = MAX_INPUT_CHARS) -> str:
    """Validate and clean user query input."""
    if not isinstance(text, str):
        raise ValueError("Input pertanyaan harus berupa teks.")
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        raise ValueError("Input pertanyaan tidak boleh kosong.")
    if len(cleaned) < 3:
        raise ValueError("Pertanyaan terlalu pendek (minimal 3 karakter).")
    if len(cleaned) > max_chars:
        raise ValueError(f"Pertanyaan melebihi batas maksimal {max_chars} karakter.")
    return cleaned


def load_model_bundle(
    model_key: str | None = None,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Load model manifest, selected classifier checkpoint, and frozen MiniLM encoder."""
    manifest_path = models_dir / "model_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest model tidak ditemukan di {manifest_path}. "
            "Jalankan `python -m src.prepare_data` lalu `python -m src.train_eval` terlebih dahulu."
        )
    manifest = load_json(manifest_path)
    chosen_key = model_key or manifest["selected_few_shot_model_key"]
    checkpoints = manifest.get("checkpoints", {})
    if chosen_key not in checkpoints:
        raise KeyError(
            f"Checkpoint '{chosen_key}' tidak terdaftar di model_manifest.json. "
            f"Tersedia: {list(checkpoints.keys())}"
        )

    ckpt_rel = checkpoints[chosen_key]["checkpoint_path"]
    ckpt_path = Path(ckpt_rel)
    if not ckpt_path.is_absolute():
        # Support relative paths stored from artifacts/ or root
        cand_root = ROOT_DIR / ckpt_path
        cand_models = models_dir / ckpt_path.name
        ckpt_path = cand_root if cand_root.is_file() else cand_models

    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"File checkpoint tidak ditemukan: {ckpt_path}. Jalankan ulang `python -m src.train_eval`."
        )

    with ckpt_path.open("rb") as f:
        classifier = pickle.load(f)

    encoder = load_sentence_encoder(manifest["encoder_model"])
    return {
        "manifest": manifest,
        "model_key": chosen_key,
        "checkpoint_meta": checkpoints[chosen_key],
        "categories": manifest["categories"],
        "classifier": classifier,
        "encoder": encoder,
    }


def predict_intent(
    query: str,
    bundle: dict[str, Any],
    abstain_threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
) -> IntentPrediction:
    """Run frozen MiniLM encoding + linear classification for a single query."""
    cleaned = validate_query_text(query)
    emb = encode_texts([cleaned], encoder=bundle["encoder"])
    probs = bundle["classifier"].predict_proba(emb)[0]
    order = np.argsort(-probs)
    cats: list[str] = bundle["categories"]

    top3 = [
        {
            "rank": rank + 1,
            "intent": cats[int(idx)],
            "confidence": float(probs[int(idx)]),
        }
        for rank, idx in enumerate(order[:3])
    ]
    top1_conf = top3[0]["confidence"]
    top2_conf = top3[1]["confidence"]
    return IntentPrediction(
        query=cleaned,
        model_key=bundle["model_key"],
        top1_intent=top3[0]["intent"],
        top1_confidence=top1_conf,
        top2_intent=top3[1]["intent"],
        top2_confidence=top2_conf,
        top3_intent=top3[2]["intent"],
        top3_confidence=top3[2]["confidence"],
        margin=float(top1_conf - top2_conf),
        abstain_threshold=float(abstain_threshold),
        needs_review=bool(top1_conf < abstain_threshold),
        top3=top3,
    )
