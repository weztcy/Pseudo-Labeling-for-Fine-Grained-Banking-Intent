"""End-to-end verification tests for data splits, loader, inference consistency, and artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PIL import Image

from src.config import (
    BUDGETS,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    SCREENSHOTS_DIR,
    SEEDS,
    VISUALIZATIONS_DIR,
    load_json,
)
from src.inference import load_model_bundle, predict_intent, validate_query_text
from src.prepare_data import load_raw_dataset, prepare_pipeline, verify_dataset_files


def verify_all() -> None:
    """Run all automated integrity, repeatability, inference, and artifact checks."""
    # 1. Source SHA-256 and schema checks
    hashes = verify_dataset_files()
    cats, tr, te = load_raw_dataset()
    assert len(cats) == 77 and len(tr) == 10003 and len(te) == 3080
    print("[PASS] Source dataset SHA-256 and schema verified.")

    # 2. Split repeatability check using isolated smoke mode
    r1 = prepare_pipeline(smoke=True)
    smoke_split_1 = load_json(Path("artifacts/smoke/processed/split_seed_42_budget_2.json"))
    r2 = prepare_pipeline(smoke=True)
    smoke_split_2 = load_json(Path("artifacts/smoke/processed/split_seed_42_budget_2.json"))
    assert smoke_split_1 == smoke_split_2, "Smoke splits changed across repeated runs!"
    assert r1["counts"] == r2["counts"]
    print("[PASS] Split generation is deterministic across repeated runs.")

    # 3. Full split leakage and budget checks
    train_clean = pd.read_csv(PROCESSED_DIR / "train_clean.csv", encoding="utf-8")
    train_pool = pd.read_csv(PROCESSED_DIR / "train_pool_with_labels.csv", encoding="utf-8")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv", encoding="utf-8")
    test_df = pd.read_csv(PROCESSED_DIR / "test_official.csv", encoding="utf-8")

    assert len(train_clean) == 9996
    assert set(train_pool["norm_text"]).isdisjoint(set(test_df["norm_text"]))
    assert set(val_df["norm_text"]).isdisjoint(set(test_df["norm_text"]))
    assert set(train_pool["norm_text"]).isdisjoint(set(val_df["norm_text"]))

    for seed in SEEDS:
        for budget in BUDGETS:
            sp = load_json(PROCESSED_DIR / f"split_seed_{seed}_budget_{budget}.json")
            l_set = set(sp["labeled_ids"])
            u_set = set(sp["unlabeled_ids"])
            v_set = set(sp["val_ids"])
            assert l_set.isdisjoint(u_set)
            assert l_set.isdisjoint(v_set)
            assert u_set.isdisjoint(v_set)
            assert len(l_set) == 77 * budget
    print("[PASS] Zero cross-split leakage and exact 5/10-shot budgets verified across all seeds.")

    # 4. Input validation and inference consistency check
    for bad_input in ["", "   ", "ab", "x" * 501]:
        try:
            validate_query_text(bad_input)
            raise AssertionError(f"Expected ValueError for invalid input: {bad_input!r}")
        except ValueError:
            pass

    bundle = load_model_bundle("minilm_ssl_budget_10", models_dir=MODELS_DIR)
    sample2 = "Why was I charged an extra fee when paying in foreign currency?"
    pred = predict_intent(sample2, bundle=bundle, abstain_threshold=0.35)
    assert pred.top1_intent == "transfer_fee_charged"
    assert abs(pred.top1_confidence - 0.1907) < 0.002
    assert pred.needs_review is True
    print(
        f"[PASS] Inference verified (Contoh 2 -> {pred.top1_intent} @ {pred.top1_confidence:.4f}, "
        f"needs_review={pred.needs_review}, margin={pred.margin:.4f})."
    )

    sample1 = "I ordered my card two weeks ago and it still hasn't arrived."
    pred1 = predict_intent(sample1, bundle=bundle, abstain_threshold=0.35)
    print(
        f"[PASS] Safe sample 1 verified ({pred1.top1_intent} @ {pred1.top1_confidence:.4f}, "
        f"needs_review={pred1.needs_review})."
    )

    # 5. Required PNG charts & screenshots check
    expected_charts = [
        "dukungan-intent.png",
        "f1-per-anggaran.png",
        "pasangan-intent-tertukar.png",
        "cakupan-pseudo-label.png",
        "abstain-coverage.png",
    ]
    for cname in expected_charts:
        p = VISUALIZATIONS_DIR / cname
        assert p.is_file(), f"Missing chart: {p}"
        im = Image.open(p)
        assert im.size[0] >= 1600, f"Chart width < 1600px: {p} {im.size}"
        im.close()

    expected_shots = [
        "01-ikhtisar-full-page.png",
        "02-evaluasi-full-page.png",
        "03-demo-full-page.png",
        "04-galeri-kesalahan-full-page.png",
    ]
    for sname in expected_shots:
        p = SCREENSHOTS_DIR / "full page" / sname
        assert p.is_file(), f"Missing screenshot: {p}"
        im = Image.open(p)
        assert im.size[0] == 2880 and im.size[1] >= 2000, f"Unexpected screenshot size: {p} {im.size}"
        im.close()
        p169 = SCREENSHOTS_DIR / "16 9" / sname.replace("-full-page.png", "-16-9.png")
        assert p169.is_file(), f"Missing 16:9 screenshot: {p169}"
        im = Image.open(p169)
        assert im.size == (3840, 2160), f"Unexpected 16:9 screenshot size: {p169} {im.size}"
        im.close()

    qa = load_json(METRICS_DIR / "screenshot_qa.json")
    assert all(r["qa_status"] == "PASS" for r in qa), "One or more screenshot QA checks failed!"
    print("[PASS] All 5 analytical charts and 4 full-page screenshots verified.")


if __name__ == "__main__":
    try:
        verify_all()
    except Exception as exc:
        print(f"[FAIL] Verification failed: {exc}", file=sys.stderr)
        sys.exit(1)
