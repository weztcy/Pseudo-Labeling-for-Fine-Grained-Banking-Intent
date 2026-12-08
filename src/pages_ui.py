"""Streamlit multipage UI views for Pseudo-Labeling for Fine-Grained Banking Intent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_ABSTAIN_THRESHOLD,
    MAX_INPUT_CHARS,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_TITLE,
    VISUALIZATIONS_DIR,
    load_json,
)
from src.inference import load_model_bundle, predict_intent

APPROACH_LABELS = {
    "majority_baseline": "Majority Baseline",
    "tfidf_lr": "TF-IDF + Logistic Regression",
    "minilm_sup": "MiniLM + LR (Supervised)",
    "minilm_ssl": "MiniLM + LR (Pseudo-Labeling SSL)",
    "tfidf_full": "TF-IDF + LR (Full-Label)",
    "minilm_full": "MiniLM + LR (Full-Label)",
}

SAFE_SAMPLE_QUERIES = [
    "I ordered my card two weeks ago and it still hasn't arrived.",
    "Why was I charged an extra fee when paying in foreign currency?",
    "My contactless payment stopped working at the card terminal today.",
    "Can I create a disposable virtual card for a one-time online purchase?",
    "My bank transfer has been pending since yesterday, when will it clear?",
]


def inject_dark_css() -> None:
    """Apply subtle dark-theme cards and overflow-safe layout rules."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.2rem;
            max-width: 1280px;
        }
        [data-testid="stMetric"] {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 12px 16px;
        }
        .status-card {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 12px;
        }
        .rank-card {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }
        .rank-label {
            color: #8B949E;
            font-size: 0.82rem;
            margin-bottom: 4px;
        }
        .rank-intent {
            color: #E6EDF3;
            font-size: 1.05rem;
            font-weight: 700;
            word-break: break-word;
            line-height: 1.3;
            margin-bottom: 6px;
        }
        .rank-conf {
            color: #7EE787;
            font-size: 0.88rem;
            font-weight: 600;
        }
        .badge-ok {
            display: inline-block;
            background-color: rgba(63, 185, 80, 0.18);
            color: #7EE787;
            border: 1px solid #3FB950;
            border-radius: 6px;
            padding: 4px 10px;
            font-weight: 600;
            font-size: 0.9rem;
        }
        .badge-review {
            display: inline-block;
            background-color: rgba(240, 136, 62, 0.18);
            color: #FFA657;
            border: 1px solid #F0883E;
            border-radius: 6px;
            padding: 4px 10px;
            font-weight: 600;
            font-size: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_audit_and_stats() -> tuple[dict[str, Any], pd.DataFrame]:
    """Load dataset audit JSON and per-intent stats CSV."""
    audit_path = PROCESSED_DIR / "dataset_audit.json"
    stats_path = PROCESSED_DIR / "intent_stats.csv"
    if not audit_path.is_file() or not stats_path.is_file():
        raise FileNotFoundError(
            "Data olahan belum tersedia. Jalankan `python -m src.prepare_data` dari root proyek."
        )
    return load_json(audit_path), pd.read_csv(stats_path, encoding="utf-8")


@st.cache_data
def load_metrics_tables() -> dict[str, pd.DataFrame]:
    """Load precomputed evaluation metric tables and test predictions."""
    required = {
        "results": METRICS_DIR / "experiment_results.csv",
        "summary": METRICS_DIR / "experiment_summary.csv",
        "per_intent": METRICS_DIR / "per_intent_metrics.csv",
        "abstain": METRICS_DIR / "abstain_coverage.csv",
        "round_diag": METRICS_DIR / "ssl_round_diagnostics.csv",
        "ablation": METRICS_DIR / "ssl_threshold_ablation.csv",
        "confused": METRICS_DIR / "confused_pairs.csv",
        "predictions": METRICS_DIR / "test_predictions.csv",
    }
    missing = [str(p.name) for p in required.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"File metrik belum lengkap ({', '.join(missing)}). "
            "Jalankan `python -m src.train_eval` dari root proyek terlebih dahulu."
        )
    return {k: pd.read_csv(p, encoding="utf-8") for k, p in required.items()}


@st.cache_resource
def get_cached_model_bundle(model_key: str) -> dict[str, Any]:
    """Cache loaded classifier checkpoint and MiniLM sentence encoder."""
    return load_model_bundle(model_key=model_key, models_dir=MODELS_DIR)


def _render_missing_error(err: Exception) -> None:
    st.error(f"Artefak proyek belum siap: {err}")
    st.info(
        "Urutan perintah dari root proyek:\n"
        "1. `python -m src.prepare_data`\n"
        "2. `python -m src.train_eval`\n"
        "3. `python -m scripts.export_charts`"
    )


def render_overview_page() -> None:
    """Page 1: Ikhtisar — 77 intents, dataset audit, and 5/10-shot SSL protocol."""
    st.title(PROJECT_TITLE)
    st.caption(
        "Ikhtisar dataset BANKING77, audit kebocoran split, distribusi 77 intent, serta protokol "
        "pembelajaran semi-terawasi berbasis pseudo-labeling pada anggaran 5 dan 10 contoh berlabel."
    )

    try:
        audit, stats_df = load_audit_and_stats()
    except Exception as exc:
        _render_missing_error(exc)
        return

    counts = audit["counts"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Intent", f"{counts['num_categories']} kelas")
    c2.metric("Train Bersih", f"{counts['clean_train_rows']:,} baris", f"-{counts['cross_split_overlap_train_rows_removed']} overlap test")
    c3.metric("Train Pool / Val", f"{counts['train_pool_rows']:,} / {counts['val_rows']:,}")
    c4.metric("Test Resmi", f"{counts['official_test_rows']:,} baris", "40 contoh/intent")

    st.subheader("Protokol 5 & 10 Label serta Pencegahan Kebocoran")
    st.markdown(
        """
        - **Unit observasi**: satu pertanyaan nasabah berbahasa Inggris (`text`) yang dipetakan ke 1 dari 77 intent (`category`).
        - **Sanitasi lintas split**: 7 teks unik (setelah *casefold* dan normalisasi spasi) yang muncul di `train.csv` dan `test.csv` dikeluarkan dari pool latih (`10.003 → 9.996` baris) sambil mempertahankan `test.csv` resmi (`3.080` baris).
        - **Partisi validasi terkelompok (~15%)**: `StratifiedShuffleSplit` dijalankan pada grup `norm_text` sehingga duplikat internal (`4` pasang di train) tetap berada pada satu partisi (`8.496` train pool, `1.500` val).
        - **Anggaran label & karantina pool `U`**: untuk setiap seed (`42, 123, 2026`), diambil tepat `5` (`385` baris) atau `10` (`770` baris) contoh berlabel per intent; label asli sisa pool `U` dikarantina penuh dari training, tuning, dan seleksi pseudo-label.
        - **Pseudo-labeling iteratif (maks. 3 putaran)**: memakai encoder beku `all-MiniLM-L6-v2` dan `LogisticRegression` yang sama, dengan filter *confidence* (`tau_conf`), *margin* top-1 vs top-2 (`tau_margin`), batas jumlah per intent per putaran, larangan pemilihan ulang, serta *early stopping* berbasis macro-F1 validasi.
        """
    )

    st.markdown("**10 Pasangan Intent Paling Mirip (TF-IDF Cosine pada Train Pool)**")
    sim_df = pd.DataFrame(audit["eda"]["top_similar_intent_pairs_tfidf"]).head(10)
    sim_df.columns = ["Intent A", "Intent B", "Cosine Similarity"]
    st.dataframe(
        sim_df,
        width="stretch",
        hide_index=True,
        height=310,
        column_config={"Cosine Similarity": st.column_config.NumberColumn(format="%.4f")},
    )

    st.subheader("Distribusi 77 Intent BANKING77")
    search_q = st.text_input("Cari nama intent (opsional)", placeholder="mis. card, transfer, pin, refund...")
    view_stats = stats_df.copy()
    if search_q.strip():
        view_stats = view_stats[view_stats["category"].str.contains(search_q.strip(), case=False, na=False)]
    st.dataframe(
        view_stats.rename(
            columns={
                "label_id": "ID",
                "category": "Intent",
                "raw_train_count": "Train Asli",
                "clean_train_count": "Train Bersih",
                "train_pool_count": "Train Pool",
                "val_count": "Val",
                "test_count": "Test",
                "mean_word_len": "Rata-rata Kata",
            }
        ),
        width="stretch",
        hide_index=True,
        height=360,
    )

    chart_path = VISUALIZATIONS_DIR / "dukungan-intent.png"
    if chart_path.is_file():
        st.subheader("Grafik Dukungan Per Intent (77 Kelas)")
        st.image(str(chart_path), width=860)


def render_evaluation_page() -> None:
    """Page 2: Evaluasi — interactive filters for budget, approach, seed, and intent."""
    st.title(f"{PROJECT_TITLE} — Evaluasi")
    st.caption(
        "Perbandingan terukur antar baseline, supervised encoder beku, pseudo-labeling iteratif, "
        "dan referensi full-label pada Official Test (n = 3.080)."
    )

    try:
        tables = load_metrics_tables()
    except Exception as exc:
        _render_missing_error(exc)
        return

    res_df = tables["results"].copy()
    abstain_df = tables["abstain"].copy()
    per_intent_df = tables["per_intent"].copy()
    round_df = tables["round_diag"].copy()
    ablation_df = tables["ablation"].copy()

    # Sidebar / Top Filters
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        budget_opts = ["Semua", "5", "10", "full"]
        sel_budget = st.selectbox("Anggaran Label", budget_opts, index=0)
    with f2:
        app_opts = ["Semua"] + sorted(res_df["approach"].unique().tolist())
        sel_approach = st.selectbox(
            "Pendekatan",
            app_opts,
            format_func=lambda x: "Semua Pendekatan" if x == "Semua" else APPROACH_LABELS.get(x, x),
        )
    with f3:
        seed_opts = ["Semua"] + [str(s) for s in sorted(res_df["seed"].unique().tolist())]
        sel_seed = st.selectbox("Seed", seed_opts, index=0)
    with f4:
        intent_opts = ["Semua Intent (77)"] + sorted(per_intent_df["category"].unique().tolist())
        sel_intent = st.selectbox("Filter Intent Spesifik", intent_opts, index=0)

    filt = res_df.copy()
    if sel_budget != "Semua":
        filt = filt[filt["budget"].astype(str) == sel_budget]
    if sel_approach != "Semua":
        filt = filt[filt["approach"] == sel_approach]
    if sel_seed != "Semua":
        filt = filt[filt["seed"].astype(str) == sel_seed]

    if filt.empty:
        st.warning("Tidak ada baris hasil untuk kombinasi filter yang dipilih.")
        return

    # Coverage at default threshold 0.35 (interpolated or nearest 0.3/0.4) from abstain_coverage.csv
    abs_filt = abstain_df.copy()
    if sel_budget != "Semua":
        abs_filt = abs_filt[abs_filt["budget"].astype(str) == sel_budget]
    if sel_approach != "Semua":
        abs_filt = abs_filt[abs_filt["approach"] == sel_approach]
    if sel_seed != "Semua":
        abs_filt = abs_filt[abs_filt["seed"].astype(str) == sel_seed]
    abs_th = abs_filt[abs_filt["threshold"].isin([0.3, 0.4])]
    cov_val = float(abs_th["coverage"].mean()) if not abs_th.empty else 1.0

    # Summary KPI cards
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean Test Macro-F1", f"{filt['test_macro_f1'].mean():.4f}")
    m2.metric("Mean Test Accuracy", f"{filt['test_accuracy'].mean()*100:.2f}%")
    m3.metric("Mean Top-3 Accuracy", f"{filt['test_top3_accuracy'].mean()*100:.2f}%")
    m4.metric("Coverage (th ≈ 0.35)", f"{cov_val*100:.1f}%")

    # Intent-specific KPI banner if selected
    if sel_intent != "Semua Intent (77)":
        pi_sub = per_intent_df[per_intent_df["category"] == sel_intent]
        if sel_budget != "Semua":
            pi_sub = pi_sub[pi_sub["budget"].astype(str) == sel_budget]
        if sel_approach != "Semua":
            pi_sub = pi_sub[pi_sub["approach"] == sel_approach]
        if sel_seed != "Semua":
            pi_sub = pi_sub[pi_sub["seed"].astype(str) == sel_seed]
        if not pi_sub.empty:
            st.info(
                f"Metrik untuk intent `{sel_intent}` (support test = {int(pi_sub['support'].iloc[0])} per run): "
                f"Precision = **{pi_sub['precision'].mean():.3f}**, "
                f"Recall = **{pi_sub['recall'].mean():.3f}**, "
                f"F1 = **{pi_sub['f1'].mean():.3f}**"
            )

    st.subheader("Tabel Metrik Eksperimen (Satuan: Skor 0–1)")
    display_df = filt.copy()
    short_labels = {
        "majority_baseline": "Majority",
        "tfidf_lr": "TF-IDF + LR",
        "minilm_sup": "MiniLM Sup",
        "minilm_ssl": "MiniLM SSL",
        "tfidf_full": "TF-IDF Full",
        "minilm_full": "MiniLM Full",
    }
    display_df["Pendekatan"] = display_df["approach"].map(lambda x: short_labels.get(x, x))
    rename_cols = {
        "Pendekatan": "Pendekatan",
        "budget": "Budget",
        "seed": "Seed",
        "train_labeled_count": "Labeled",
        "pseudo_labeled_count": "PL",
        "selected_round": "Round",
        "val_macro_f1": "Val F1",
        "test_macro_f1": "Test F1",
        "test_accuracy": "Acc",
        "test_top3_accuracy": "Top-3",
        "delta_ssl_vs_sup_macro_f1": "Δ SSL",
    }
    cols_show = list(rename_cols.keys())
    table_view = display_df[cols_show].rename(columns=rename_cols)
    st.dataframe(
        table_view,
        width="stretch",
        hide_index=True,
        height=340,
        column_config={
            "Val F1": st.column_config.NumberColumn(format="%.4f"),
            "Test F1": st.column_config.NumberColumn(format="%.4f"),
            "Acc": st.column_config.NumberColumn(format="%.4f"),
            "Top-3": st.column_config.NumberColumn(format="%.4f"),
            "Δ SSL": st.column_config.NumberColumn(format="%+.4f"),
        },
    )
    st.download_button(
        "Unduh Tabel Metrik Terfilter (CSV)",
        data=table_view.to_csv(index=False).encode("utf-8"),
        file_name="evaluasi_terfilter.csv",
        mime="text/csv",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Perbandingan F1", "Per-Intent F1", "Abstain & Coverage", "Dinamika & Ablasi SSL"]
    )
    with tab1:
        p = VISUALIZATIONS_DIR / "f1-per-anggaran.png"
        if p.is_file():
            st.image(str(p), width="stretch")
    with tab2:
        pi_view = per_intent_df.copy()
        if sel_budget != "Semua":
            pi_view = pi_view[pi_view["budget"].astype(str) == sel_budget]
        if sel_approach != "Semua":
            pi_view = pi_view[pi_view["approach"] == sel_approach]
        if sel_seed != "Semua":
            pi_view = pi_view[pi_view["seed"].astype(str) == sel_seed]
        if sel_intent != "Semua Intent (77)":
            pi_view = pi_view[pi_view["category"] == sel_intent]
        pi_agg = (
            pi_view.groupby(["category", "approach", "budget"], as_index=False)
            .agg(precision=("precision", "mean"), recall=("recall", "mean"), f1=("f1", "mean"), support=("support", "first"))
            .sort_values("f1", ascending=True)
            .round(4)
        )
        st.dataframe(pi_agg, width="stretch", hide_index=True, height=360)
        st.download_button(
            "Unduh Metrik Per-Intent (CSV)",
            data=pi_agg.to_csv(index=False).encode("utf-8"),
            file_name="per_intent_terfilter.csv",
            mime="text/csv",
        )
    with tab3:
        p_abs = VISUALIZATIONS_DIR / "abstain-coverage.png"
        if p_abs.is_file():
            st.image(str(p_abs), width="stretch")
        st.dataframe(abs_filt, width="stretch", hide_index=True, height=260)
    with tab4:
        p_pl = VISUALIZATIONS_DIR / "cakupan-pseudo-label.png"
        if p_pl.is_file():
            st.image(str(p_pl), width="stretch")
        c_a, c_b = st.columns(2)
        with c_a:
            st.markdown("**Diagnostik Per Putaran (Audit Pasca-Freeze)**")
            st.dataframe(round_df, width="stretch", hide_index=True, height=280)
        with c_b:
            st.markdown("**Ablasi Threshold Confidence & Margin (Validasi)**")
            st.dataframe(ablation_df.sort_values(["budget", "mean_val_ssl_macro_f1"], ascending=[True, False]), width="stretch", hide_index=True, height=280)


def render_demo_page() -> None:
    """Page 3: Demo — interactive intent routing on synthetic English queries."""
    st.title(f"{PROJECT_TITLE} — Demo")
    st.caption(
        "Uji inferensi langsung menggunakan encoder beku `all-MiniLM-L6-v2` dan checkpoint lokal. "
        "Gunakan pertanyaan sintetis tanpa nomor rekening, PIN, atau data pribadi nasabah."
    )

    manifest_path = MODELS_DIR / "model_manifest.json"
    if not manifest_path.is_file():
        _render_missing_error(FileNotFoundError("model_manifest.json tidak ditemukan."))
        return

    manifest = load_json(manifest_path)
    checkpoints = manifest["checkpoints"]
    ckpt_keys = list(checkpoints.keys())
    default_key = manifest["selected_few_shot_model_key"]

    if "demo_query" not in st.session_state:
        st.session_state["demo_query"] = SAFE_SAMPLE_QUERIES[0]
    if "demo_model_key" not in st.session_state:
        st.session_state["demo_model_key"] = default_key

    col_cfg1, col_cfg2 = st.columns([1.4, 1.0])
    with col_cfg1:
        selected_key = st.selectbox(
            "Checkpoint Lokal",
            ckpt_keys,
            index=ckpt_keys.index(st.session_state["demo_model_key"]) if st.session_state["demo_model_key"] in ckpt_keys else 0,
            key="demo_model_key",
            format_func=lambda k: (
                f"{k} (val F1={checkpoints[k]['val_macro_f1']:.4f}, "
                f"test F1={checkpoints[k]['test_macro_f1']:.4f})"
            ),
        )
    with col_cfg2:
        abstain_th = st.slider(
            "Ambang Abstain (Perlu Tinjauan)",
            min_value=0.10,
            max_value=0.90,
            value=float(manifest.get("default_abstain_threshold", DEFAULT_ABSTAIN_THRESHOLD)),
            step=0.05,
        )

    st.markdown("**Contoh Pertanyaan Aman (Tanpa Data Rekening):**")
    btn_cols = st.columns(len(SAFE_SAMPLE_QUERIES))
    for i, sample in enumerate(SAFE_SAMPLE_QUERIES):
        if btn_cols[i].button(f"Contoh {i+1}", key=f"sample_btn_{i}", width="stretch"):
            st.session_state["demo_query"] = sample

    with st.form("demo_inference_form", clear_on_submit=False):
        query_input = st.text_area(
            f"Pertanyaan Nasabah (Bahasa Inggris, maks. {MAX_INPUT_CHARS} karakter)",
            key="demo_query",
            height=96,
            max_chars=MAX_INPUT_CHARS + 50,
        )
        submitted = st.form_submit_button("Prediksi Intent", type="primary")

    # Run inference on submit OR initial load with default safe query so page is immediately usable
    if submitted or "last_demo_result" not in st.session_state:
        try:
            bundle = get_cached_model_bundle(selected_key)
            pred = predict_intent(query_input, bundle=bundle, abstain_threshold=abstain_th)
            st.session_state["last_demo_result"] = pred
            st.session_state["last_demo_error"] = None
        except Exception as exc:
            st.session_state["last_demo_error"] = str(exc)

    if st.session_state.get("last_demo_error"):
        st.error(f"Input tidak valid: {st.session_state['last_demo_error']}")
        return

    pred = st.session_state.get("last_demo_result")
    if pred is not None:
        # Refresh threshold status dynamically if slider moved
        needs_review = pred.top1_confidence < abstain_th
        status_html = (
            '<span class="badge-review">Perlu Tinjauan (Confidence Rendah)</span>'
            if needs_review
            else '<span class="badge-ok">Diterima (Auto-Route)</span>'
        )
        st.markdown(
            f'<div class="status-card">'
            f'<strong>Status Routing:</strong> {status_html} &nbsp;|&nbsp; '
            f'<strong>Model:</strong> <code>{pred.model_key}</code> &nbsp;|&nbsp; '
            f'<strong>Margin Top-1 vs Top-2:</strong> <code>{pred.margin:.4f}</code>'
            f'</div>',
            unsafe_allow_html=True,
        )

        k1, k2, k3 = st.columns(3)
        for col, item in zip([k1, k2, k3], pred.top3):
            col.markdown(
                f'<div class="rank-card">'
                f'<div class="rank-label">Top-{item["rank"]} Intent</div>'
                f'<div class="rank-intent">{item["intent"]}</div>'
                f'<div class="rank-conf">{item["confidence"]*100:.2f}% confidence</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        top3_df = pd.DataFrame(
            [
                {
                    "Peringkat": item["rank"],
                    "Intent": item["intent"],
                    "Confidence": round(item["confidence"], 5),
                    "Persentase (%)": round(item["confidence"] * 100, 2),
                }
                for item in pred.top3
            ]
        )
        st.dataframe(top3_df, width="stretch", hide_index=True)

        # Dark-theme horizontal probability bar chart for Top-3
        fig, ax = plt.subplots(figsize=(8.5, 2.6), dpi=160)
        fig.patch.set_facecolor("#0E1117")
        ax.set_facecolor("#161B22")
        intents_rev = [x["intent"] for x in pred.top3][::-1]
        confs_rev = [x["confidence"] * 100 for x in pred.top3][::-1]
        colors = ["#6E7681", "#58A6FF", "#F0883E" if needs_review else "#3FB950"]
        ax.barh(intents_rev, confs_rev, color=colors, height=0.55)
        ax.axvline(abstain_th * 100, color="#FFA657", linestyle="--", linewidth=1.2, label=f"Threshold Abstain ({abstain_th*100:.0f}%)")
        for i, v in enumerate(confs_rev):
            ax.text(v + 1.2, i, f"{v:.1f}%", va="center", color="#E6EDF3", fontsize=9)
        ax.set_xlim(0, 112)
        ax.set_xlabel("Confidence (%)", color="#E6EDF3", fontsize=9.5)
        ax.tick_params(colors="#E6EDF3", labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#30363D")
        ax.spines["bottom"].set_color("#30363D")
        ax.legend(loc="lower right", facecolor="#161B22", edgecolor="#30363D", labelcolor="#E6EDF3", fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def render_error_gallery_page() -> None:
    """Page 4: Galeri Kesalahan — confused intent pairs & filterable misclassified examples."""
    st.title(f"{PROJECT_TITLE} — Galeri Kesalahan")
    st.caption(
        "Audit kebingungan antarkelas pada Official Test: pasangan intent yang paling sering tertukar "
        "serta contoh kalimat salah klasifikasi berdasarkan kelas asli, kelas prediksi, dan confidence."
    )

    try:
        tables = load_metrics_tables()
    except Exception as exc:
        _render_missing_error(exc)
        return

    preds_df = tables["predictions"].copy()
    confused_df = tables["confused"].copy()

    chart_path = VISUALIZATIONS_DIR / "pasangan-intent-tertukar.png"
    if chart_path.is_file():
        st.image(str(chart_path), width="stretch")

    st.subheader("Filter Contoh Kesalahan Prediksi")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        app_budget_opts = [
            "minilm_ssl | 5",
            "minilm_ssl | 10",
            "minilm_sup | 5",
            "minilm_sup | 10",
            "minilm_full | full",
        ]
        sel_ab = st.selectbox("Model & Anggaran", app_budget_opts, index=1)
        sel_app, sel_bud = [x.strip() for x in sel_ab.split("|")]
    with c2:
        avail_seeds = sorted(preds_df[(preds_df["approach"] == sel_app) & (preds_df["budget"].astype(str) == sel_bud)]["seed"].unique().tolist())
        sel_seed = st.selectbox("Seed", avail_seeds, index=0)

    err_pool = preds_df[
        (preds_df["approach"] == sel_app)
        & (preds_df["budget"].astype(str) == sel_bud)
        & (preds_df["seed"] == sel_seed)
        & (~preds_df["is_correct"])
    ].copy()

    with c3:
        true_opts = ["Semua"] + sorted(err_pool["true_category"].unique().tolist())
        sel_true = st.selectbox("Kelas Asli", true_opts, index=0)
    with c4:
        pred_opts = ["Semua"] + sorted(err_pool["pred_category"].unique().tolist())
        sel_pred = st.selectbox("Kelas Prediksi", pred_opts, index=0)
    with c5:
        conf_range = st.slider("Rentang Confidence", 0.0, 1.0, (0.0, 1.0), step=0.05)

    filt_err = err_pool[
        (err_pool["top1_prob"] >= conf_range[0]) & (err_pool["top1_prob"] <= conf_range[1])
    ]
    if sel_true != "Semua":
        filt_err = filt_err[filt_err["true_category"] == sel_true]
    if sel_pred != "Semua":
        filt_err = filt_err[filt_err["pred_category"] == sel_pred]

    filt_err = filt_err.sort_values("top1_prob", ascending=False)

    k1, k2, k3 = st.columns(3)
    k1.metric("Total Error (Model & Seed ini)", f"{len(err_pool)} / 3.080")
    k2.metric("Error Terfilter", f"{len(filt_err)} contoh")
    k3.metric("Mean Confidence Error", f"{filt_err['top1_prob'].mean():.3f}" if not filt_err.empty else "0.000")

    st.markdown("**Pasangan Intent Paling Sering Tertukar (Semua Seed pada Model & Anggaran Terpilih)**")
    conf_sub = confused_df[
        (confused_df["approach"] == sel_app) & (confused_df["budget"].astype(str) == sel_bud)
    ].head(12)
    st.dataframe(
        conf_sub.rename(
            columns={
                "true_category": "Kelas Asli",
                "pred_category": "Kelas Prediksi",
                "error_count": "Jumlah Salah",
                "mean_confidence": "Rata-rata Confidence",
            }
        )[["Kelas Asli", "Kelas Prediksi", "Jumlah Salah", "Rata-rata Confidence"]],
        width="stretch",
        hide_index=True,
        height=260,
    )

    st.markdown("**Contoh Utterance Salah Klasifikasi (Paginasi 12 Baris/Halaman)**")
    page_size = 12
    total_err = len(filt_err)
    total_pages = max(1, (total_err + page_size - 1) // page_size)
    page_num = st.number_input("Halaman", min_value=1, max_value=total_pages, value=1, step=1)
    start_i = (int(page_num) - 1) * page_size
    page_slice = filt_err.iloc[start_i : start_i + page_size].copy()

    if page_slice.empty:
        st.info("Tidak ada contoh kesalahan untuk filter yang dipilih.")
    else:
        show_df = page_slice[
            ["row_id", "text", "true_category", "pred_category", "top1_prob", "margin"]
        ].rename(
            columns={
                "row_id": "ID",
                "text": "Pertanyaan",
                "true_category": "Kelas Asli",
                "pred_category": "Prediksi",
                "top1_prob": "Conf",
                "margin": "Margin",
            }
        )
        show_df["Conf"] = show_df["Conf"].map(lambda v: f"{v:.3f}")
        show_df["Margin"] = show_df["Margin"].map(lambda v: f"{v:.3f}")
        st.table(show_df.reset_index(drop=True))
    st.download_button(
        "Unduh Contoh Kesalahan Terfilter (CSV)",
        data=filt_err[["row_id", "text", "true_category", "pred_category", "top1_prob", "top2_category", "top2_prob", "margin"]].to_csv(index=False).encode("utf-8"),
        file_name="galeri_kesalahan_terfilter.csv",
        mime="text/csv",
    )
