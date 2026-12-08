"""Data verification, EDA, leakage prevention, and deterministic split generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    BUDGETS,
    DATASET_DIR,
    EXPECTED_DATASET_HASHES,
    SEEDS,
    VAL_RATIO,
    VAL_SPLIT_SEED,
    collect_environment_info,
    get_artifact_dirs,
    load_json,
    normalize_text,
    save_json,
    set_global_seed,
    sha256_file,
)


def verify_dataset_files(dataset_dir: Path = DATASET_DIR) -> dict[str, str]:
    """Verify presence and SHA-256 checksums of all source dataset files."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    actual_hashes: dict[str, str] = {}
    for filename, expected_hash in EXPECTED_DATASET_HASHES.items():
        fpath = dataset_dir / filename
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {fpath}")
        actual = sha256_file(fpath)
        if actual != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch for {filename}: expected {expected_hash}, got {actual}"
            )
        actual_hashes[filename] = actual
    return actual_hashes


def load_raw_dataset(dataset_dir: Path = DATASET_DIR) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Load categories.json, train.csv, and test.csv with strict schema validation."""
    categories = load_json(dataset_dir / "categories.json")
    if not isinstance(categories, list) or not all(isinstance(c, str) for c in categories):
        raise ValueError("categories.json must be a JSON list of category strings.")
    if len(categories) != len(set(categories)):
        raise ValueError("categories.json contains duplicate category names.")

    train_df = pd.read_csv(dataset_dir / "train.csv", encoding="utf-8")
    test_df = pd.read_csv(dataset_dir / "test.csv", encoding="utf-8")

    for name, df in [("train.csv", train_df), ("test.csv", test_df)]:
        if list(df.columns) != ["text", "category"]:
            raise ValueError(f"{name} must have columns ['text', 'category'], got {list(df.columns)}")
        if df["text"].isna().any() or df["category"].isna().any():
            raise ValueError(f"{name} contains missing values.")
        unknown = set(df["category"]) - set(categories)
        if unknown:
            raise ValueError(f"{name} has unknown categories not in categories.json: {sorted(unknown)}")
        missing_cls = set(categories) - set(df["category"])
        if missing_cls:
            raise ValueError(f"{name} is missing categories from categories.json: {sorted(missing_cls)}")

    return categories, train_df, test_df


def compute_text_length_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute character and word length summary statistics."""
    chars = df["text"].astype(str).str.len()
    words = df["text"].astype(str).str.split().str.len()
    return {
        "char_len": {
            "min": int(chars.min()),
            "mean": round(float(chars.mean()), 2),
            "median": float(chars.median()),
            "p95": float(np.percentile(chars, 95)),
            "max": int(chars.max()),
        },
        "word_len": {
            "min": int(words.min()),
            "mean": round(float(words.mean()), 2),
            "median": float(words.median()),
            "p95": float(np.percentile(words, 95)),
            "max": int(words.max()),
        },
    }


def compute_inter_class_similarity(
    train_pool_df: pd.DataFrame, categories: list[str], top_k: int = 15
) -> list[dict[str, Any]]:
    """Compute cosine similarity between intent TF-IDF centroids on train_pool only."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    tfidf = vectorizer.fit_transform(train_pool_df["text"].astype(str))
    centroids = []
    present_cats = [c for c in categories if (train_pool_df["category"] == c).any()]
    for cat in present_cats:
        mask = (train_pool_df["category"] == cat).to_numpy()
        centroid = np.asarray(tfidf[mask].mean(axis=0)).ravel()
        norm = np.linalg.norm(centroid)
        centroids.append(centroid / norm if norm > 0 else centroid)
    mat = np.vstack(centroids)
    sim = cosine_similarity(mat)
    pairs: list[dict[str, Any]] = []
    for i in range(len(present_cats)):
        for j in range(i + 1, len(present_cats)):
            pairs.append(
                {
                    "intent_a": present_cats[i],
                    "intent_b": present_cats[j],
                    "tfidf_centroid_cosine": round(float(sim[i, j]), 4),
                }
            )
    pairs.sort(key=lambda x: x["tfidf_centroid_cosine"], reverse=True)
    return pairs[:top_k]


def prepare_pipeline(smoke: bool = False) -> dict[str, Any]:
    """Run full verification, cleaning, EDA, and deterministic split generation."""
    dirs = get_artifact_dirs(smoke=smoke)
    processed_dir = dirs["processed"]

    hashes = verify_dataset_files(DATASET_DIR)
    categories, raw_train_df, raw_test_df = load_raw_dataset(DATASET_DIR)

    if smoke:
        smoke_cats = categories[:12]
        raw_train_df = (
            raw_train_df[raw_train_df["category"].isin(smoke_cats)]
            .groupby("category", group_keys=False)
            .head(25)
            .reset_index(drop=True)
        )
        raw_test_df = (
            raw_test_df[raw_test_df["category"].isin(smoke_cats)]
            .groupby("category", group_keys=False)
            .head(10)
            .reset_index(drop=True)
        )
        categories = smoke_cats
        budgets = [2, 4]
        seeds = [42, 123]
    else:
        budgets = BUDGETS
        seeds = SEEDS

    label2id = {cat: idx for idx, cat in enumerate(categories)}
    id2label = {idx: cat for idx, cat in enumerate(categories)}

    train_df = raw_train_df.copy()
    test_df = raw_test_df.copy()
    train_df["raw_row_id"] = np.arange(len(train_df), dtype=int)
    test_df["raw_row_id"] = np.arange(len(test_df), dtype=int)

    train_df["norm_text"] = train_df["text"].map(normalize_text)
    test_df["norm_text"] = test_df["text"].map(normalize_text)
    train_df["label_id"] = train_df["category"].map(label2id)
    test_df["label_id"] = test_df["category"].map(label2id)

    # Empty / whitespace check
    train_empty = int((train_df["norm_text"] == "").sum())
    test_empty = int((test_df["norm_text"] == "").sum())
    if train_empty > 0:
        train_df = train_df[train_df["norm_text"] != ""].reset_index(drop=True)

    # Internal duplicate and conflict audit
    train_exact_dups = int(train_df.duplicated(subset=["text"]).sum())
    train_norm_dups = int(train_df.duplicated(subset=["norm_text"]).sum())
    test_exact_dups = int(test_df.duplicated(subset=["text"]).sum())
    test_norm_dups = int(test_df.duplicated(subset=["norm_text"]).sum())

    train_conflict_counts = train_df.groupby("norm_text")["category"].nunique()
    train_conflict_norms = set(train_conflict_counts[train_conflict_counts > 1].index)
    test_conflict_counts = test_df.groupby("norm_text")["category"].nunique()
    test_conflict_norms = set(test_conflict_counts[test_conflict_counts > 1].index)

    # Conflict resolution rule: drop conflicting normalized text groups from train pool
    rows_before_conflict = len(train_df)
    if train_conflict_norms:
        train_df = train_df[~train_df["norm_text"].isin(train_conflict_norms)].reset_index(drop=True)
    rows_dropped_conflict = rows_before_conflict - len(train_df)

    # Cross-split overlap removal (remove normalized test matches from train pool)
    test_norm_set = set(test_df["norm_text"])
    overlap_mask = train_df["norm_text"].isin(test_norm_set)
    removed_overlap_df = train_df[overlap_mask].copy()
    train_clean_df = train_df[~overlap_mask].copy().reset_index(drop=True)
    train_clean_df["row_id"] = np.arange(len(train_clean_df), dtype=int)
    test_df["row_id"] = np.arange(len(test_df), dtype=int)

    # Verify zero normalized overlap remains
    remaining_overlap = set(train_clean_df["norm_text"]) & test_norm_set
    if remaining_overlap:
        raise RuntimeError(f"Leakage check failed: {len(remaining_overlap)} overlapping texts remain.")

    # Grouped stratified split (~15% val) keeping normalized text groups in one partition
    group_df = (
        train_clean_df.groupby("norm_text", as_index=False)
        .agg({"category": "first", "label_id": "first"})
        .sort_values("norm_text")
        .reset_index(drop=True)
    )
    sss = StratifiedShuffleSplit(n_splits=1, test_size=VAL_RATIO, random_state=VAL_SPLIT_SEED)
    train_grp_idx, val_grp_idx = next(sss.split(group_df["norm_text"], group_df["label_id"]))
    val_norms = set(group_df.iloc[val_grp_idx]["norm_text"])

    train_clean_df["split"] = np.where(train_clean_df["norm_text"].isin(val_norms), "val", "train_pool")
    train_pool_df = train_clean_df[train_clean_df["split"] == "train_pool"].copy().reset_index(drop=True)
    val_df = train_clean_df[train_clean_df["split"] == "val"].copy().reset_index(drop=True)

    # Verify group integrity and class coverage
    pool_norms = set(train_pool_df["norm_text"])
    if pool_norms & val_norms:
        raise RuntimeError("Group integrity failed: normalized text shared between train_pool and val.")
    if set(train_pool_df["category"]) != set(categories) or set(val_df["category"]) != set(categories):
        raise RuntimeError("Not all categories are present in both train_pool and val.")

    # Generate few-shot labeled subsets L and quarantined unlabeled pool U
    splits_summary: list[dict[str, Any]] = []
    for seed in seeds:
        set_global_seed(seed)
        rng = np.random.default_rng(seed)
        for budget in budgets:
            labeled_ids: list[int] = []
            for cat in categories:
                cat_rows = train_pool_df[train_pool_df["category"] == cat]
                # Deduplicate by norm_text when sampling labeled shots so no duplicate phrasing wastes a shot
                unique_cat_rows = cat_rows.drop_duplicates(subset=["norm_text"], keep="first")
                if len(unique_cat_rows) < budget:
                    raise ValueError(
                        f"Category {cat} has only {len(unique_cat_rows)} unique texts in train_pool (< {budget})."
                    )
                chosen_pos = rng.choice(len(unique_cat_rows), size=budget, replace=False)
                chosen_ids = unique_cat_rows.iloc[chosen_pos]["row_id"].astype(int).tolist()
                labeled_ids.extend(chosen_ids)

            labeled_set = set(labeled_ids)
            # Exclude any other duplicate copy of a labeled norm_text from pool U to avoid trivial exact-match leakage
            labeled_norms = set(
                train_pool_df[train_pool_df["row_id"].isin(labeled_set)]["norm_text"]
            )
            unlabeled_ids = [
                int(rid)
                for rid, norm_t in zip(train_pool_df["row_id"], train_pool_df["norm_text"])
                if rid not in labeled_set and norm_t not in labeled_norms
            ]
            val_ids = val_df["row_id"].astype(int).tolist()

            # Verify exact budget representation
            l_sub = train_pool_df[train_pool_df["row_id"].isin(labeled_set)]
            counts = l_sub["category"].value_counts().to_dict()
            if len(counts) != len(categories) or any(v != budget for v in counts.values()):
                raise RuntimeError(f"Budget verification failed for seed={seed}, budget={budget}.")

            split_payload = {
                "seed": seed,
                "budget_per_intent": budget,
                "num_classes": len(categories),
                "total_labeled": len(labeled_ids),
                "total_unlabeled_pool": len(unlabeled_ids),
                "total_val": len(val_ids),
                "labeled_ids": sorted(labeled_ids),
                "unlabeled_ids": sorted(unlabeled_ids),
                "val_ids": sorted(val_ids),
            }
            save_json(
                split_payload,
                processed_dir / f"split_seed_{seed}_budget_{budget}.json",
            )
            splits_summary.append(
                {
                    "seed": seed,
                    "budget_per_intent": budget,
                    "total_labeled": len(labeled_ids),
                    "total_unlabeled_pool": len(unlabeled_ids),
                    "total_val": len(val_ids),
                }
            )

    # Save processed datasets and quarantined pool U (texts only, labels separated)
    train_clean_df.to_csv(processed_dir / "train_clean.csv", index=False, encoding="utf-8")
    train_pool_df[["row_id", "raw_row_id", "text", "norm_text"]].to_csv(
        processed_dir / "train_pool_unlabeled.csv", index=False, encoding="utf-8"
    )
    train_pool_df.to_csv(processed_dir / "train_pool_with_labels.csv", index=False, encoding="utf-8")
    val_df.to_csv(processed_dir / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(processed_dir / "test_official.csv", index=False, encoding="utf-8")
    removed_overlap_df.to_csv(processed_dir / "removed_overlap_rows.csv", index=False, encoding="utf-8")

    # Per-intent summary table
    intent_rows = []
    for idx, cat in enumerate(categories):
        tr_raw_c = int((raw_train_df["category"] == cat).sum())
        tr_clean_c = int((train_clean_df["category"] == cat).sum())
        pool_c = int((train_pool_df["category"] == cat).sum())
        val_c = int((val_df["category"] == cat).sum())
        te_c = int((test_df["category"] == cat).sum())
        mean_words = float(
            train_clean_df[train_clean_df["category"] == cat]["text"].str.split().str.len().mean()
        )
        intent_rows.append(
            {
                "label_id": idx,
                "category": cat,
                "raw_train_count": tr_raw_c,
                "clean_train_count": tr_clean_c,
                "train_pool_count": pool_c,
                "val_count": val_c,
                "test_count": te_c,
                "mean_word_len": round(mean_words, 2),
            }
        )
    intent_stats_df = pd.DataFrame(intent_rows)
    intent_stats_df.to_csv(processed_dir / "intent_stats.csv", index=False, encoding="utf-8")

    # Save label mapping
    save_json(
        {
            "num_classes": len(categories),
            "categories": categories,
            "label2id": label2id,
            "id2label": {str(k): v for k, v in id2label.items()},
        },
        processed_dir / "label_mapping.json",
    )

    # Inter-class similarity computed strictly on train_pool
    similar_pairs = compute_inter_class_similarity(train_pool_df, categories, top_k=15)

    # Test duplicate info for sensitivity audit
    test_dup_rows = test_df[test_df.duplicated(subset=["norm_text"], keep=False)].copy()
    test_unique_df = test_df.drop_duplicates(subset=["norm_text"], keep="first")

    audit_report = {
        "smoke_mode": smoke,
        "unit_of_observation": "Single customer banking query utterance (column 'text') mapped to 1 of 77 fine-grained banking intents (column 'category').",
        "dataset_hashes_sha256": hashes,
        "counts": {
            "raw_train_rows": int(len(raw_train_df)),
            "raw_test_rows": int(len(raw_test_df)),
            "num_categories": len(categories),
            "train_empty_dropped": train_empty,
            "test_empty_count": test_empty,
            "train_conflict_rows_dropped": rows_dropped_conflict,
            "cross_split_overlap_unique_norms": int(removed_overlap_df["norm_text"].nunique()),
            "cross_split_overlap_train_rows_removed": int(len(removed_overlap_df)),
            "clean_train_rows": int(len(train_clean_df)),
            "train_pool_rows": int(len(train_pool_df)),
            "val_rows": int(len(val_df)),
            "official_test_rows": int(len(test_df)),
            "dedup_test_rows": int(len(test_unique_df)),
        },
        "duplicates_and_conflicts": {
            "train_exact_duplicates": train_exact_dups,
            "train_normalized_duplicates": train_norm_dups,
            "test_exact_duplicates": test_exact_dups,
            "test_normalized_duplicates": test_norm_dups,
            "train_conflicting_norm_groups": len(train_conflict_norms),
            "test_conflicting_norm_groups": len(test_conflict_norms),
            "conflict_rule": "Group by casefolded whitespace-collapsed norm_text; drop any group with >1 distinct category from train pool (0 conflicts observed).",
            "removed_overlap_examples": removed_overlap_df[["raw_row_id", "category", "text"]].to_dict(
                orient="records"
            ),
            "test_internal_duplicate_examples": test_dup_rows[["row_id", "category", "text"]].to_dict(
                orient="records"
            ),
        },
        "eda": {
            "train_clean_length": compute_text_length_stats(train_clean_df),
            "test_length": compute_text_length_stats(test_df),
            "train_pool_intent_support": {
                "min": int(intent_stats_df["train_pool_count"].min()),
                "max": int(intent_stats_df["train_pool_count"].max()),
                "mean": round(float(intent_stats_df["train_pool_count"].mean()), 2),
                "median": float(intent_stats_df["train_pool_count"].median()),
            },
            "val_intent_support": {
                "min": int(intent_stats_df["val_count"].min()),
                "max": int(intent_stats_df["val_count"].max()),
                "mean": round(float(intent_stats_df["val_count"].mean()), 2),
            },
            "test_intent_support": {
                "min": int(intent_stats_df["test_count"].min()),
                "max": int(intent_stats_df["test_count"].max()),
            },
            "top_similar_intent_pairs_tfidf": similar_pairs,
        },
        "split_protocol": {
            "val_ratio": VAL_RATIO,
            "val_split_seed": VAL_SPLIT_SEED,
            "grouping": "StratifiedShuffleSplit on unique normalized text groups so duplicate phrasings remain in one partition.",
            "seeds": seeds,
            "budgets_per_intent": budgets,
            "splits": splits_summary,
        },
        "environment": collect_environment_info(),
    }
    save_json(audit_report, processed_dir / "dataset_audit.json")
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit BANKING77 dataset.")
    parser.add_argument("--smoke", action="store_true", help="Run isolated small smoke preparation.")
    args = parser.parse_args()

    try:
        report = prepare_pipeline(smoke=args.smoke)
    except Exception as exc:
        print(f"[ERROR] Data preparation failed: {exc}", file=sys.stderr)
        sys.exit(1)

    counts = report["counts"]
    mode_label = "SMOKE" if args.smoke else "FULL"
    print(f"[{mode_label}] Data preparation complete:")
    print(f"  Raw train: {counts['raw_train_rows']} -> Clean train: {counts['clean_train_rows']} "
          f"(removed {counts['cross_split_overlap_train_rows_removed']} overlap rows)")
    print(f"  Train pool: {counts['train_pool_rows']}, Val: {counts['val_rows']}, Official test: {counts['official_test_rows']}")
    print(f"  Categories: {counts['num_categories']}, Splits generated: {len(report['split_protocol']['splits'])}")


if __name__ == "__main__":
    main()
