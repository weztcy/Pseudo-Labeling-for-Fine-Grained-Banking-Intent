"""Training, validation-based tuning, iterative pseudo-labeling, and post-freeze evaluation."""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.config import (
    BUDGETS,
    DEFAULT_ABSTAIN_THRESHOLD,
    ENCODER_MODEL_NAME,
    MAX_SSL_ROUNDS,
    ROOT_DIR,
    SEEDS,
    collect_environment_info,
    get_artifact_dirs,
    load_json,
    save_json,
    set_global_seed,
)
from src.features import get_or_compute_embeddings, load_sentence_encoder


def top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int = 3) -> float:
    """Compute top-k accuracy given probability matrix."""
    k_eff = min(k, probs.shape[1])
    top_k_preds = np.argsort(-probs, axis=1)[:, :k_eff]
    return float(np.mean([y in row for y, row in zip(y_true, top_k_preds)]))


def compute_abstain_curve(
    y_true: np.ndarray, probs: np.ndarray, thresholds: list[float]
) -> list[dict[str, Any]]:
    """Compute coverage and selective accuracy across confidence thresholds."""
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    rows: list[dict[str, Any]] = []
    n = len(y_true)
    for th in thresholds:
        accepted = confs >= th
        n_acc = int(accepted.sum())
        coverage = n_acc / n if n > 0 else 0.0
        sel_acc = float(accuracy_score(y_true[accepted], preds[accepted])) if n_acc > 0 else np.nan
        rows.append(
            {
                "threshold": round(float(th), 2),
                "accepted_count": n_acc,
                "total_count": n,
                "coverage": round(coverage, 4),
                "abstain_rate": round(1.0 - coverage, 4),
                "selective_accuracy": round(sel_acc, 4) if not np.isnan(sel_acc) else None,
            }
        )
    return rows


def run_iterative_pseudo_labeling(
    X_l: np.ndarray,
    y_l: np.ndarray,
    X_u: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    C: float,
    tau_conf: float,
    tau_margin: float,
    max_per_intent: int,
    w_pl: float,
    seed: int,
    max_rounds: int = MAX_SSL_ROUNDS,
    early_stop_drop: float = 0.004,
) -> dict[str, Any]:
    """Run iterative pseudo-labeling up to max_rounds using only L, unlabeled X_u, and val."""
    init_clf = LogisticRegression(C=C, max_iter=800, tol=1e-3, random_state=seed)
    init_clf.fit(X_l, y_l)
    base_val_f1 = float(f1_score(y_val, init_clf.predict(X_val), average="macro"))

    best_clf = init_clf
    best_round = 0
    best_val_f1 = base_val_f1

    avail = np.ones(len(X_u), dtype=bool)
    pl_indices_all: list[int] = []
    pl_preds_all: list[int] = []
    pl_confs_all: list[float] = []
    pl_rounds_all: list[int] = []
    round_history: list[dict[str, Any]] = [
        {
            "round": 0,
            "new_selected": 0,
            "cumulative_selected": 0,
            "val_macro_f1": round(base_val_f1, 6),
            "stopped_early": False,
        }
    ]

    current_clf = init_clf
    best_pl_snapshot_count = 0

    for rnd in range(1, max_rounds + 1):
        avail_idx = np.where(avail)[0]
        if len(avail_idx) == 0:
            break

        probs = current_clf.predict_proba(X_u[avail_idx])
        part = np.partition(probs, -2, axis=1)
        top1 = part[:, -1]
        top2 = part[:, -2]
        margin = top1 - top2
        preds = probs.argmax(axis=1)

        cand_mask = (top1 >= tau_conf) & (margin >= tau_margin)
        cand_local = np.where(cand_mask)[0]
        if len(cand_local) == 0:
            round_history.append(
                {
                    "round": rnd,
                    "new_selected": 0,
                    "cumulative_selected": len(pl_indices_all),
                    "val_macro_f1": round(best_val_f1, 6),
                    "stopped_early": True,
                }
            )
            break

        chosen_local_list: list[int] = []
        for cls_id in np.unique(preds[cand_local]):
            cls_mask = cand_local[preds[cand_local] == cls_id]
            score = top1[cls_mask] + 0.1 * margin[cls_mask]
            top_order = cls_mask[np.argsort(-score)[:max_per_intent]]
            chosen_local_list.extend(top_order.tolist())

        if not chosen_local_list:
            break

        chosen_local = np.array(chosen_local_list, dtype=int)
        chosen_global = avail_idx[chosen_local]
        avail[chosen_global] = False  # Prevent re-selection across rounds

        pl_indices_all.extend(chosen_global.tolist())
        pl_preds_all.extend(preds[chosen_local].tolist())
        pl_confs_all.extend(top1[chosen_local].tolist())
        pl_rounds_all.extend([rnd] * len(chosen_local))

        X_comb = np.vstack([X_l, X_u[np.array(pl_indices_all, dtype=int)]])
        y_comb = np.concatenate([y_l, np.array(pl_preds_all, dtype=int)])
        w_comb = np.concatenate(
            [np.ones(len(y_l), dtype=np.float32), np.full(len(pl_preds_all), w_pl, dtype=np.float32)]
        )

        next_clf = LogisticRegression(C=C, max_iter=800, tol=1e-3, random_state=seed)
        next_clf.fit(X_comb, y_comb, sample_weight=w_comb)
        val_f1 = float(f1_score(y_val, next_clf.predict(X_val), average="macro"))

        stopped_early = False
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_clf = next_clf
            best_round = rnd
            best_pl_snapshot_count = len(pl_indices_all)
        elif val_f1 < best_val_f1 - early_stop_drop:
            stopped_early = True

        round_history.append(
            {
                "round": rnd,
                "new_selected": int(len(chosen_local)),
                "cumulative_selected": int(len(pl_indices_all)),
                "val_macro_f1": round(val_f1, 6),
                "stopped_early": stopped_early,
            }
        )
        current_clf = next_clf
        if stopped_early:
            break

    return {
        "best_clf": best_clf,
        "best_round": best_round,
        "best_val_macro_f1": best_val_f1,
        "base_val_macro_f1": base_val_f1,
        "round_history": round_history,
        "pl_u_local_indices": pl_indices_all[:best_pl_snapshot_count] if best_round > 0 else [],
        "pl_preds": pl_preds_all[:best_pl_snapshot_count] if best_round > 0 else [],
        "pl_confs": pl_confs_all[:best_pl_snapshot_count] if best_round > 0 else [],
        "pl_rounds": pl_rounds_all[:best_pl_snapshot_count] if best_round > 0 else [],
        "all_pl_u_local_indices": pl_indices_all,
        "all_pl_preds": pl_preds_all,
        "all_pl_confs": pl_confs_all,
        "all_pl_rounds": pl_rounds_all,
    }


def extract_prediction_rows(
    df: pd.DataFrame,
    probs: np.ndarray,
    id2label: dict[int, str],
    approach: str,
    budget: int | str,
    seed: int,
) -> pd.DataFrame:
    """Build detailed prediction dataframe including top-3 predictions and margin."""
    order = np.argsort(-probs, axis=1)
    top1_id = order[:, 0]
    top2_id = order[:, 1]
    top3_id = order[:, 2] if probs.shape[1] >= 3 else order[:, 1]

    row_idx = np.arange(len(df))
    top1_prob = probs[row_idx, top1_id]
    top2_prob = probs[row_idx, top2_id]
    top3_prob = probs[row_idx, top3_id]

    true_cats = df["category"].astype(str).tolist()
    pred_cats = [id2label[int(i)] for i in top1_id]

    return pd.DataFrame(
        {
            "approach": approach,
            "budget": str(budget),
            "seed": seed,
            "row_id": df["row_id"].astype(int).tolist(),
            "text": df["text"].astype(str).tolist(),
            "true_category": true_cats,
            "pred_category": pred_cats,
            "is_correct": [t == p for t, p in zip(true_cats, pred_cats)],
            "top1_prob": np.round(top1_prob, 5),
            "top2_category": [id2label[int(i)] for i in top2_id],
            "top2_prob": np.round(top2_prob, 5),
            "top3_category": [id2label[int(i)] for i in top3_id],
            "top3_prob": np.round(top3_prob, 5),
            "margin": np.round(top1_prob - top2_prob, 5),
        }
    )


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    dedup_mask: np.ndarray,
    no_overlap_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute official test metrics plus deduplicated & no-overlap sensitivity checks."""
    preds = probs.argmax(axis=1)
    return {
        "test_macro_f1": round(float(f1_score(y_true, preds, average="macro")), 5),
        "test_accuracy": round(float(accuracy_score(y_true, preds)), 5),
        "test_top3_accuracy": round(top_k_accuracy(y_true, probs, k=3), 5),
        "dedup_test_macro_f1": round(
            float(f1_score(y_true[dedup_mask], preds[dedup_mask], average="macro")), 5
        ),
        "dedup_test_accuracy": round(float(accuracy_score(y_true[dedup_mask], preds[dedup_mask])), 5),
        "no_overlap_test_macro_f1": round(
            float(f1_score(y_true[no_overlap_mask], preds[no_overlap_mask], average="macro")), 5
        ),
        "no_overlap_test_accuracy": round(
            float(accuracy_score(y_true[no_overlap_mask], preds[no_overlap_mask])), 5
        ),
    }


def train_and_evaluate(smoke: bool = False) -> dict[str, Any]:
    """Execute full tuning (on val), configuration freeze, training, and test evaluation."""
    t_start = time.time()
    dirs = get_artifact_dirs(smoke=smoke)
    processed_dir = dirs["processed"]
    models_dir = dirs["models"]
    metrics_dir = dirs["metrics"]

    mapping = load_json(processed_dir / "label_mapping.json")
    categories: list[str] = mapping["categories"]
    id2label = {int(k): v for k, v in mapping["id2label"].items()}

    pool_unlabeled_df = pd.read_csv(processed_dir / "train_pool_unlabeled.csv", encoding="utf-8")
    pool_labels_df = pd.read_csv(processed_dir / "train_pool_with_labels.csv", encoding="utf-8")
    val_df = pd.read_csv(processed_dir / "val.csv", encoding="utf-8")
    test_df = pd.read_csv(processed_dir / "test_official.csv", encoding="utf-8")
    removed_overlap_df = pd.read_csv(processed_dir / "removed_overlap_rows.csv", encoding="utf-8")

    # Quarantine verification: row alignment must match
    if not (pool_unlabeled_df["row_id"].to_numpy() == pool_labels_df["row_id"].to_numpy()).all():
        raise RuntimeError("Row alignment mismatch between unlabeled pool and label reference.")
    rid_to_pos = {int(r): i for i, r in enumerate(pool_unlabeled_df["row_id"])}

    encoder = load_sentence_encoder(ENCODER_MODEL_NAME)
    emb_pool = get_or_compute_embeddings(
        pool_unlabeled_df["text"], processed_dir / "emb_train_pool_unlabeled.npy", encoder=encoder
    )
    emb_val = get_or_compute_embeddings(
        val_df["text"], processed_dir / "emb_val.npy", encoder=encoder
    )
    emb_test = get_or_compute_embeddings(
        test_df["text"], processed_dir / "emb_test_official.npy", encoder=encoder
    )

    y_val = val_df["label_id"].to_numpy()
    y_test = test_df["label_id"].to_numpy()

    dedup_mask = ~test_df.duplicated(subset=["norm_text"], keep="first").to_numpy()
    overlap_norms = set(removed_overlap_df["norm_text"]) if len(removed_overlap_df) > 0 else set()
    no_overlap_mask = ~test_df["norm_text"].isin(overlap_norms).to_numpy()

    seeds = [42, 123] if smoke else SEEDS
    budgets = [2, 4] if smoke else BUDGETS
    c_grid = [5.0, 20.0] if smoke else [1.0, 5.0, 10.0, 20.0, 50.0]

    # Phase 1: Validation-only tuning & ablation (test set untouched!)
    print("[Phase 1] Tuning models and SSL thresholds strictly on validation...")
    tuned_tfidf_c: dict[int, float] = {}
    tuned_minilm_c: dict[int, float] = {}
    tuned_ssl_cfg: dict[int, dict[str, Any]] = {}
    ablation_rows: list[dict[str, Any]] = []

    for budget in budgets:
        # Tune TF-IDF C and MiniLM Supervised C on val
        tfidf_scores: dict[float, list[float]] = {c: [] for c in c_grid}
        minilm_scores: dict[float, list[float]] = {c: [] for c in c_grid}
        for seed in seeds:
            sp = load_json(processed_dir / f"split_seed_{seed}_budget_{budget}.json")
            l_pos = [rid_to_pos[r] for r in sp["labeled_ids"]]
            X_l_emb = emb_pool[l_pos]
            y_l = pool_labels_df.iloc[l_pos]["label_id"].to_numpy()
            txt_l = pool_unlabeled_df.iloc[l_pos]["text"].tolist()
            txt_val = val_df["text"].tolist()

            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            X_l_tf = vec.fit_transform(txt_l)
            X_v_tf = vec.transform(txt_val)
            for c in c_grid:
                clf_tf = LogisticRegression(C=c, max_iter=800, tol=1e-3, random_state=seed).fit(X_l_tf, y_l)
                tfidf_scores[c].append(float(f1_score(y_val, clf_tf.predict(X_v_tf), average="macro")))

                clf_ml = LogisticRegression(C=c, max_iter=800, tol=1e-3, random_state=seed).fit(X_l_emb, y_l)
                minilm_scores[c].append(float(f1_score(y_val, clf_ml.predict(emb_val), average="macro")))

        tuned_tfidf_c[budget] = max(c_grid, key=lambda c: float(np.mean(tfidf_scores[c])))
        tuned_minilm_c[budget] = max(c_grid, key=lambda c: float(np.mean(minilm_scores[c])))

        # SSL hyperparameter & threshold sensitivity ablation on val
        ssl_c_list = [10.0, 20.0] if not smoke else [10.0]
        k_list = [5, 10] if not smoke else [3]
        w_list = [0.25, 0.50] if not smoke else [0.50]
        th_pairs = (
            [(0.35, 0.10), (0.45, 0.15), (0.60, 0.25), (0.75, 0.35)]
            if not smoke
            else [(0.20, 0.05), (0.40, 0.15)]
        )

        best_cfg: dict[str, Any] | None = None
        best_val_mean = -1.0
        for c_ssl in ssl_c_list:
            for k_max in k_list:
                for w_pl in w_list:
                    for tc, tm in th_pairs:
                        sup_vals, ssl_vals, pl_counts = [], [], []
                        for seed in seeds:
                            sp = load_json(processed_dir / f"split_seed_{seed}_budget_{budget}.json")
                            l_pos = [rid_to_pos[r] for r in sp["labeled_ids"]]
                            u_pos = [rid_to_pos[r] for r in sp["unlabeled_ids"]]
                            res = run_iterative_pseudo_labeling(
                                X_l=emb_pool[l_pos],
                                y_l=pool_labels_df.iloc[l_pos]["label_id"].to_numpy(),
                                X_u=emb_pool[u_pos],
                                X_val=emb_val,
                                y_val=y_val,
                                C=c_ssl,
                                tau_conf=tc,
                                tau_margin=tm,
                                max_per_intent=k_max,
                                w_pl=w_pl,
                                seed=seed,
                            )
                            sup_vals.append(res["base_val_macro_f1"])
                            ssl_vals.append(res["best_val_macro_f1"])
                            pl_counts.append(len(res["pl_u_local_indices"]))

                        mean_sup = float(np.mean(sup_vals))
                        mean_ssl = float(np.mean(ssl_vals))
                        ablation_rows.append(
                            {
                                "budget": budget,
                                "C": c_ssl,
                                "max_per_intent": k_max,
                                "w_pl": w_pl,
                                "tau_conf": tc,
                                "tau_margin": tm,
                                "mean_val_sup_macro_f1": round(mean_sup, 5),
                                "mean_val_ssl_macro_f1": round(mean_ssl, 5),
                                "mean_val_delta": round(mean_ssl - mean_sup, 5),
                                "mean_selected_pl": round(float(np.mean(pl_counts)), 1),
                            }
                        )
                        if mean_ssl > best_val_mean:
                            best_val_mean = mean_ssl
                            best_cfg = {
                                "C": c_ssl,
                                "max_per_intent": k_max,
                                "w_pl": w_pl,
                                "tau_conf": tc,
                                "tau_margin": tm,
                                "mean_val_macro_f1": round(mean_ssl, 5),
                            }
        assert best_cfg is not None
        tuned_ssl_cfg[budget] = best_cfg
        print(
            f"  Budget {budget}: TFIDF C={tuned_tfidf_c[budget]}, "
            f"MiniLM-Sup C={tuned_minilm_c[budget]}, Best SSL={best_cfg}"
        )

    # Full-label C tuning on val
    y_pool_all = pool_labels_df["label_id"].to_numpy()
    txt_pool_all = pool_unlabeled_df["text"].tolist()
    txt_val = val_df["text"].tolist()
    vec_full_tune = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_pool_tf = vec_full_tune.fit_transform(txt_pool_all)
    X_val_tf = vec_full_tune.transform(txt_val)

    best_full_tf_c = max(
        c_grid,
        key=lambda c: float(
            f1_score(
                y_val,
                LogisticRegression(C=c, max_iter=800, tol=1e-3, random_state=42)
                .fit(X_pool_tf, y_pool_all)
                .predict(X_val_tf),
                average="macro",
            )
        ),
    )
    best_full_ml_c = max(
        c_grid,
        key=lambda c: float(
            f1_score(
                y_val,
                LogisticRegression(C=c, max_iter=800, tol=1e-3, random_state=42)
                .fit(emb_pool, y_pool_all)
                .predict(emb_val),
                average="macro",
            )
        ),
    )

    frozen_config = {
        "encoder_model": ENCODER_MODEL_NAME,
        "max_ssl_rounds": MAX_SSL_ROUNDS,
        "tuned_tfidf_C": tuned_tfidf_c,
        "tuned_minilm_sup_C": tuned_minilm_c,
        "tuned_ssl_config": tuned_ssl_cfg,
        "tuned_full_tfidf_C": best_full_tf_c,
        "tuned_full_minilm_C": best_full_ml_c,
    }
    save_json(frozen_config, metrics_dir / "frozen_config.json")
    pd.DataFrame(ablation_rows).to_csv(
        metrics_dir / "ssl_threshold_ablation.csv", index=False, encoding="utf-8"
    )

    # Phase 2: Frozen Evaluation on Test & Post-Freeze Hidden U Diagnostics
    print("[Phase 2] Running frozen evaluation on official test and post-freeze diagnostics...")
    experiment_rows: list[dict[str, Any]] = []
    per_intent_rows: list[dict[str, Any]] = []
    abstain_rows: list[dict[str, Any]] = []
    ssl_round_diag_rows: list[dict[str, Any]] = []
    ssl_missing_intent_rows: list[dict[str, Any]] = []
    pred_dfs: list[pd.DataFrame] = []

    saved_checkpoints: dict[str, Any] = {}
    abstain_thresholds = [round(t, 1) for t in np.linspace(0.0, 0.9, 10)]

    # Helper to log per-intent metrics
    def log_per_intent(approach: str, budget: str, seed: int, probs: np.ndarray) -> None:
        preds = probs.argmax(axis=1)
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_test, preds, labels=np.arange(len(categories)), zero_division=0
        )
        for idx, cat in enumerate(categories):
            per_intent_rows.append(
                {
                    "approach": approach,
                    "budget": budget,
                    "seed": seed,
                    "label_id": idx,
                    "category": cat,
                    "precision": round(float(prec[idx]), 5),
                    "recall": round(float(rec[idx]), 5),
                    "f1": round(float(f1[idx]), 5),
                    "support": int(sup[idx]),
                }
            )

    # 1. Majority / Sanity Check
    for budget in budgets:
        for seed in seeds:
            set_global_seed(seed)
            sp = load_json(processed_dir / f"split_seed_{seed}_budget_{budget}.json")
            l_pos = [rid_to_pos[r] for r in sp["labeled_ids"]]
            y_l = pool_labels_df.iloc[l_pos]["label_id"].to_numpy()
            dummy = DummyClassifier(strategy="most_frequent").fit(emb_pool[l_pos], y_l)
            val_f1 = float(f1_score(y_val, dummy.predict(emb_val), average="macro"))
            probs = dummy.predict_proba(emb_test)
            ev = evaluate_predictions(y_test, probs, dedup_mask, no_overlap_mask)
            experiment_rows.append(
                {
                    "approach": "majority_baseline",
                    "budget": str(budget),
                    "seed": seed,
                    "train_labeled_count": len(y_l),
                    "pseudo_labeled_count": 0,
                    "selected_round": 0,
                    "val_macro_f1": round(val_f1, 5),
                    **ev,
                    "delta_ssl_vs_sup_macro_f1": None,
                }
            )

    # 2. Few-shot models per budget and seed
    best_model_candidates: dict[str, tuple[float, Any, dict[str, Any]]] = {}
    for budget in budgets:
        cfg_ssl = tuned_ssl_cfg[budget]
        for seed in seeds:
            set_global_seed(seed)
            sp = load_json(processed_dir / f"split_seed_{seed}_budget_{budget}.json")
            l_pos = [rid_to_pos[r] for r in sp["labeled_ids"]]
            u_pos = [rid_to_pos[r] for r in sp["unlabeled_ids"]]
            X_l = emb_pool[l_pos]
            y_l = pool_labels_df.iloc[l_pos]["label_id"].to_numpy()
            X_u = emb_pool[u_pos]
            y_u_hidden = pool_labels_df.iloc[u_pos]["label_id"].to_numpy()  # Post-freeze diagnostic ONLY
            txt_l = pool_unlabeled_df.iloc[l_pos]["text"].tolist()

            # TF-IDF + LR
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            X_l_tf = vec.fit_transform(txt_l)
            clf_tf = LogisticRegression(
                C=tuned_tfidf_c[budget], max_iter=1000, random_state=seed
            ).fit(X_l_tf, y_l)
            val_f1_tf = float(
                f1_score(y_val, clf_tf.predict(vec.transform(txt_val)), average="macro")
            )
            probs_tf = clf_tf.predict_proba(vec.transform(test_df["text"].tolist()))
            ev_tf = evaluate_predictions(y_test, probs_tf, dedup_mask, no_overlap_mask)
            experiment_rows.append(
                {
                    "approach": "tfidf_lr",
                    "budget": str(budget),
                    "seed": seed,
                    "train_labeled_count": len(y_l),
                    "pseudo_labeled_count": 0,
                    "selected_round": 0,
                    "val_macro_f1": round(val_f1_tf, 5),
                    **ev_tf,
                    "delta_ssl_vs_sup_macro_f1": None,
                }
            )
            log_per_intent("tfidf_lr", str(budget), seed, probs_tf)
            pred_dfs.append(extract_prediction_rows(test_df, probs_tf, id2label, "tfidf_lr", budget, seed))

            # MiniLM + LR (Supervised)
            clf_sup = LogisticRegression(
                C=tuned_minilm_c[budget], max_iter=1000, random_state=seed
            ).fit(X_l, y_l)
            val_f1_sup = float(f1_score(y_val, clf_sup.predict(emb_val), average="macro"))
            probs_sup = clf_sup.predict_proba(emb_test)
            ev_sup = evaluate_predictions(y_test, probs_sup, dedup_mask, no_overlap_mask)
            experiment_rows.append(
                {
                    "approach": "minilm_sup",
                    "budget": str(budget),
                    "seed": seed,
                    "train_labeled_count": len(y_l),
                    "pseudo_labeled_count": 0,
                    "selected_round": 0,
                    "val_macro_f1": round(val_f1_sup, 5),
                    **ev_sup,
                    "delta_ssl_vs_sup_macro_f1": 0.0,
                }
            )
            log_per_intent("minilm_sup", str(budget), seed, probs_sup)
            pred_dfs.append(extract_prediction_rows(test_df, probs_sup, id2label, "minilm_sup", budget, seed))
            for row in compute_abstain_curve(y_test, probs_sup, abstain_thresholds):
                abstain_rows.append({"approach": "minilm_sup", "budget": str(budget), "seed": seed, **row})

            # MiniLM + LR (Iterative Pseudo-Labeling)
            ssl_res = run_iterative_pseudo_labeling(
                X_l=X_l,
                y_l=y_l,
                X_u=X_u,
                X_val=emb_val,
                y_val=y_val,
                C=cfg_ssl["C"],
                tau_conf=cfg_ssl["tau_conf"],
                tau_margin=cfg_ssl["tau_margin"],
                max_per_intent=cfg_ssl["max_per_intent"],
                w_pl=cfg_ssl["w_pl"],
                seed=seed,
            )
            clf_ssl = ssl_res["best_clf"]
            probs_ssl = clf_ssl.predict_proba(emb_test)
            ev_ssl = evaluate_predictions(y_test, probs_ssl, dedup_mask, no_overlap_mask)
            delta_f1 = round(ev_ssl["test_macro_f1"] - ev_sup["test_macro_f1"], 5)
            experiment_rows.append(
                {
                    "approach": "minilm_ssl",
                    "budget": str(budget),
                    "seed": seed,
                    "train_labeled_count": len(y_l),
                    "pseudo_labeled_count": len(ssl_res["pl_u_local_indices"]),
                    "selected_round": ssl_res["best_round"],
                    "val_macro_f1": round(ssl_res["best_val_macro_f1"], 5),
                    **ev_ssl,
                    "delta_ssl_vs_sup_macro_f1": delta_f1,
                }
            )
            log_per_intent("minilm_ssl", str(budget), seed, probs_ssl)
            pred_dfs.append(extract_prediction_rows(test_df, probs_ssl, id2label, "minilm_ssl", budget, seed))
            for row in compute_abstain_curve(y_test, probs_ssl, abstain_thresholds):
                abstain_rows.append({"approach": "minilm_ssl", "budget": str(budget), "seed": seed, **row})

            # Post-freeze hidden-label diagnostics on pool U pseudo-labels
            all_idx = np.array(ssl_res["all_pl_u_local_indices"], dtype=int)
            all_preds = np.array(ssl_res["all_pl_preds"], dtype=int)
            all_confs = np.array(ssl_res["all_pl_confs"], dtype=float)
            all_rnds = np.array(ssl_res["all_pl_rounds"], dtype=int)
            for rh in ssl_res["round_history"]:
                r_num = rh["round"]
                if r_num == 0:
                    ssl_round_diag_rows.append(
                        {
                            "budget": budget,
                            "seed": seed,
                            "round": 0,
                            "new_selected": 0,
                            "cumulative_selected": 0,
                            "round_pl_accuracy": None,
                            "cumulative_pl_accuracy": None,
                            "unique_intents_covered": 0,
                            "missing_intents_count": len(categories),
                            "val_macro_f1": rh["val_macro_f1"],
                        }
                    )
                    continue
                r_mask = all_rnds == r_num
                cum_mask = all_rnds <= r_num
                r_acc = (
                    float(accuracy_score(y_u_hidden[all_idx[r_mask]], all_preds[r_mask]))
                    if r_mask.any()
                    else None
                )
                cum_acc = (
                    float(accuracy_score(y_u_hidden[all_idx[cum_mask]], all_preds[cum_mask]))
                    if cum_mask.any()
                    else None
                )
                covered = set(all_preds[cum_mask].tolist())
                missing = [id2label[i] for i in range(len(categories)) if i not in covered]
                ssl_round_diag_rows.append(
                    {
                        "budget": budget,
                        "seed": seed,
                        "round": r_num,
                        "new_selected": int(r_mask.sum()),
                        "cumulative_selected": int(cum_mask.sum()),
                        "round_pl_accuracy": round(r_acc, 5) if r_acc is not None else None,
                        "cumulative_pl_accuracy": round(cum_acc, 5) if cum_acc is not None else None,
                        "mean_round_confidence": round(float(all_confs[r_mask].mean()), 5)
                        if r_mask.any()
                        else None,
                        "unique_intents_covered": len(covered),
                        "missing_intents_count": len(missing),
                        "val_macro_f1": rh["val_macro_f1"],
                    }
                )
            # Record intents missing from the executed pseudo-label pool
            pool_covered = set(ssl_res["all_pl_preds"])
            last_executed_round = max(ssl_res["all_pl_rounds"]) if ssl_res["all_pl_rounds"] else 0
            for i in range(len(categories)):
                if i not in pool_covered:
                    ssl_missing_intent_rows.append(
                        {
                            "budget": budget,
                            "seed": seed,
                            "last_executed_round": last_executed_round,
                            "selected_best_round": ssl_res["best_round"],
                            "missing_intent": id2label[i],
                        }
                    )

            # Track best validation checkpoint per (approach, budget)
            key_ssl = f"minilm_ssl_budget_{budget}"
            if key_ssl not in best_model_candidates or ssl_res["best_val_macro_f1"] > best_model_candidates[key_ssl][0]:
                best_model_candidates[key_ssl] = (
                    ssl_res["best_val_macro_f1"],
                    clf_ssl,
                    {
                        "approach": "minilm_ssl",
                        "budget": budget,
                        "seed": seed,
                        "selected_round": ssl_res["best_round"],
                        "val_macro_f1": round(ssl_res["best_val_macro_f1"], 5),
                        **ev_ssl,
                    },
                )
            key_sup = f"minilm_sup_budget_{budget}"
            if key_sup not in best_model_candidates or val_f1_sup > best_model_candidates[key_sup][0]:
                best_model_candidates[key_sup] = (
                    val_f1_sup,
                    clf_sup,
                    {
                        "approach": "minilm_sup",
                        "budget": budget,
                        "seed": seed,
                        "selected_round": 0,
                        "val_macro_f1": round(val_f1_sup, 5),
                        **ev_sup,
                    },
                )

    # 3. Full-Label Reference Models
    set_global_seed(42)
    vec_full = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_full_tf = vec_full.fit_transform(txt_pool_all)
    clf_full_tf = LogisticRegression(C=best_full_tf_c, max_iter=1000, random_state=42).fit(
        X_full_tf, y_pool_all
    )
    val_f1_full_tf = float(
        f1_score(y_val, clf_full_tf.predict(vec_full.transform(txt_val)), average="macro")
    )
    probs_full_tf = clf_full_tf.predict_proba(vec_full.transform(test_df["text"].tolist()))
    ev_full_tf = evaluate_predictions(y_test, probs_full_tf, dedup_mask, no_overlap_mask)
    experiment_rows.append(
        {
            "approach": "tfidf_full",
            "budget": "full",
            "seed": 42,
            "train_labeled_count": len(y_pool_all),
            "pseudo_labeled_count": 0,
            "selected_round": 0,
            "val_macro_f1": round(val_f1_full_tf, 5),
            **ev_full_tf,
            "delta_ssl_vs_sup_macro_f1": None,
        }
    )
    log_per_intent("tfidf_full", "full", 42, probs_full_tf)
    pred_dfs.append(extract_prediction_rows(test_df, probs_full_tf, id2label, "tfidf_full", "full", 42))

    clf_full_ml = LogisticRegression(C=best_full_ml_c, max_iter=1000, random_state=42).fit(
        emb_pool, y_pool_all
    )
    val_f1_full_ml = float(f1_score(y_val, clf_full_ml.predict(emb_val), average="macro"))
    probs_full_ml = clf_full_ml.predict_proba(emb_test)
    ev_full_ml = evaluate_predictions(y_test, probs_full_ml, dedup_mask, no_overlap_mask)
    experiment_rows.append(
        {
            "approach": "minilm_full",
            "budget": "full",
            "seed": 42,
            "train_labeled_count": len(y_pool_all),
            "pseudo_labeled_count": 0,
            "selected_round": 0,
            "val_macro_f1": round(val_f1_full_ml, 5),
            **ev_full_ml,
            "delta_ssl_vs_sup_macro_f1": None,
        }
    )
    log_per_intent("minilm_full", "full", 42, probs_full_ml)
    pred_dfs.append(extract_prediction_rows(test_df, probs_full_ml, id2label, "minilm_full", "full", 42))
    for row in compute_abstain_curve(y_test, probs_full_ml, abstain_thresholds):
        abstain_rows.append({"approach": "minilm_full", "budget": "full", "seed": 42, **row})

    # Save checkpoints and choose Demo checkpoint
    for key, (_, clf_obj, meta) in best_model_candidates.items():
        ckpt_path = models_dir / f"{key}.pkl"
        with ckpt_path.open("wb") as f:
            pickle.dump(clf_obj, f)
        saved_checkpoints[key] = {**meta, "checkpoint_path": ckpt_path.relative_to(ROOT_DIR).as_posix()}

    full_ckpt_path = models_dir / "minilm_full.pkl"
    with full_ckpt_path.open("wb") as f:
        pickle.dump(clf_full_ml, f)
    saved_checkpoints["minilm_full"] = {
        "approach": "minilm_full",
        "budget": "full",
        "seed": 42,
        "selected_round": 0,
        "val_macro_f1": round(val_f1_full_ml, 5),
        **ev_full_ml,
        "checkpoint_path": full_ckpt_path.relative_to(ROOT_DIR).as_posix(),
    }

    # Select best few-shot model between minilm_ssl and minilm_sup at highest budget (10-shot) by val_macro_f1
    top_budget = max(budgets)
    ssl_top = best_model_candidates[f"minilm_ssl_budget_{top_budget}"]
    sup_top = best_model_candidates[f"minilm_sup_budget_{top_budget}"]
    selected_demo_key = (
        f"minilm_ssl_budget_{top_budget}" if ssl_top[0] >= sup_top[0] else f"minilm_sup_budget_{top_budget}"
    )

    model_manifest = {
        "project_title": "Pseudo-Labeling for Fine-Grained Banking Intent",
        "encoder_model": ENCODER_MODEL_NAME,
        "default_abstain_threshold": DEFAULT_ABSTAIN_THRESHOLD,
        "selected_few_shot_model_key": selected_demo_key,
        "selection_rule": (
            f"Highest validation macro-F1 at budget={top_budget} between minilm_ssl and minilm_sup; "
            "full-label reference checkpoint also bundled for comparison."
        ),
        "checkpoints": saved_checkpoints,
        "categories": categories,
        "environment": collect_environment_info(),
        "total_duration_sec": round(time.time() - t_start, 2),
    }
    save_json(model_manifest, models_dir / "model_manifest.json")

    # Save metric tables and predictions
    exp_df = pd.DataFrame(experiment_rows)
    exp_df.to_csv(metrics_dir / "experiment_results.csv", index=False, encoding="utf-8")

    summary_df = (
        exp_df.groupby(["approach", "budget"], as_index=False)
        .agg(
            runs=("seed", "count"),
            mean_val_macro_f1=("val_macro_f1", "mean"),
            std_val_macro_f1=("val_macro_f1", "std"),
            mean_test_macro_f1=("test_macro_f1", "mean"),
            std_test_macro_f1=("test_macro_f1", "std"),
            mean_test_accuracy=("test_accuracy", "mean"),
            mean_test_top3=("test_top3_accuracy", "mean"),
            mean_dedup_test_macro_f1=("dedup_test_macro_f1", "mean"),
            mean_no_overlap_test_macro_f1=("no_overlap_test_macro_f1", "mean"),
            mean_pseudo_labels=("pseudo_labeled_count", "mean"),
        )
        .round(5)
    )
    summary_df.to_csv(metrics_dir / "experiment_summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(per_intent_rows).to_csv(
        metrics_dir / "per_intent_metrics.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(abstain_rows).to_csv(
        metrics_dir / "abstain_coverage.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(ssl_round_diag_rows).to_csv(
        metrics_dir / "ssl_round_diagnostics.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(ssl_missing_intent_rows).to_csv(
        metrics_dir / "ssl_missing_intents.csv", index=False, encoding="utf-8"
    )

    all_preds_df = pd.concat(pred_dfs, ignore_index=True)
    all_preds_df.to_csv(metrics_dir / "test_predictions.csv", index=False, encoding="utf-8")

    # Compute top confused pairs from errors across minilm_ssl and minilm_sup
    err_df = all_preds_df[
        (all_preds_df["approach"].isin(["minilm_ssl", "minilm_sup", "minilm_full"]))
        & (~all_preds_df["is_correct"])
    ]
    confused_df = (
        err_df.groupby(["approach", "budget", "true_category", "pred_category"], as_index=False)
        .agg(
            error_count=("row_id", "count"),
            mean_confidence=("top1_prob", "mean"),
        )
        .sort_values(["approach", "budget", "error_count"], ascending=[True, True, False])
    )
    confused_df["mean_confidence"] = confused_df["mean_confidence"].round(4)
    confused_df.to_csv(metrics_dir / "confused_pairs.csv", index=False, encoding="utf-8")

    return {
        "summary": summary_df.to_dict(orient="records"),
        "selected_demo_key": selected_demo_key,
        "duration_sec": round(time.time() - t_start, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate BANKING77 few-shot & SSL models.")
    parser.add_argument("--smoke", action="store_true", help="Run isolated small smoke experiment.")
    args = parser.parse_args()

    try:
        res = train_and_evaluate(smoke=args.smoke)
    except Exception as exc:
        print(f"[ERROR] Training/evaluation failed: {exc}", file=sys.stderr)
        sys.exit(1)

    mode_label = "SMOKE" if args.smoke else "FULL"
    print(f"[{mode_label}] Training & evaluation complete in {res['duration_sec']}s.")
    print(f"Selected demo model: {res['selected_demo_key']}")
    for row in res["summary"]:
        print(
            f"  {row['approach']:18s} | budget={str(row['budget']):4s} | "
            f"val_F1={row['mean_val_macro_f1']:.4f} | test_F1={row['mean_test_macro_f1']:.4f} | "
            f"acc={row['mean_test_accuracy']:.4f} | top3={row['mean_test_top3']:.4f}"
        )


if __name__ == "__main__":
    main()
