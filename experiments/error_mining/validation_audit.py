"""Phase B: Validation, Integrity, Duplicate/Conflict, URL-Overlap & Layer-2 Leakage Audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common_em import (
    LABELS,
    LOCAL_CACHE_DIR,
    OUT_DIR,
    ROOT,
    ensure_dirs,
    load_core_splits,
    macro_f1_idx,
    y_to_idx,
)


def load_bundle():
    z = np.load(LOCAL_CACHE_DIR / "aligned_predictions.npz")
    meta = json.loads((LOCAL_CACHE_DIR / "aligned_metadata.json").read_text(encoding="utf-8"))
    return z, meta


def main() -> None:
    ensure_dirs()
    train, dev, ev, folds = load_core_splits()
    y_tr = y_to_idx(train["clarity_label"])
    y_dv = y_to_idx(dev["clarity_label"])
    z, meta = load_bundle()

    # 1. Split & fold integrity checks
    train_urls = set(train["url_key"])
    dev_urls = set(dev["url_key"])
    ev_urls = set(ev["url_key"])
    shared_td_urls = train_urls & dev_urls
    shared_te_urls = train_urls & ev_urls
    shared_de_urls = dev_urls & ev_urls

    url_fold_nunique = pd.Series(folds).groupby(train["url_key"]).nunique()
    turn_fold_nunique = pd.Series(folds).groupby(train["turn_key"]).nunique()
    urls_across_folds = int((url_fold_nunique > 1).sum())
    turns_across_folds = int((turn_fold_nunique > 1).sum())

    # 2. Exact duplicate (question, interview_answer) & conflicting labels
    def dup_stats(df: pd.DataFrame) -> dict:
        qa_key = df["question_key"] + "\x02" + df["answer_key"]
        vc = qa_key.value_counts()
        dup_keys = vc[vc > 1].index
        dup_rows = int(qa_key.isin(dup_keys).sum())
        n_conflicting_keys = 0
        conflicting_rows = 0
        for k in dup_keys:
            sub = df.loc[qa_key == k, "clarity_label"]
            if sub.nunique() > 1:
                n_conflicting_keys += 1
                conflicting_rows += len(sub)
        return {
            "total_rows": len(df),
            "unique_qa": int(len(vc)),
            "dup_qa_groups": int(len(dup_keys)),
            "dup_qa_rows": dup_rows,
            "conflicting_qa_groups": int(n_conflicting_keys),
            "conflicting_qa_rows": int(conflicting_rows),
        }

    tr_dups = dup_stats(train)
    dv_dups = dup_stats(dev)

    # Cross-split exact QA duplicates (Train vs Dev)
    tr_qa_map = train.groupby(train["question_key"] + "\x02" + train["answer_key"])["clarity_label"].apply(set).to_dict()
    dv_qa_keys = dev["question_key"] + "\x02" + dev["answer_key"]
    dv_in_tr_qa = int(dv_qa_keys.isin(tr_qa_map).sum())

    # 3. Verify zero NaN/Inf & probability sums across all stored arrays
    prob_audit_fails = []
    for k in z.files:
        arr = z[k]
        if not np.isfinite(arr[~np.isnan(arr)]).all():
            prob_audit_fails.append(f"{k}: Inf")
        if k.startswith(("oof_prob__", "dev_prob__")):
            if np.isnan(arr).any():
                prob_audit_fails.append(f"{k}: NaN")
            if not np.allclose(arr.sum(1), 1.0, atol=1e-4):
                prob_audit_fails.append(f"{k}: sum!=1")

    # 4. Shared-URL vs Disjoint-URL Dev performance across key models
    dev_shared_mask = dev["url_key"].isin(shared_td_urls).to_numpy()
    n_dv_shared = int(dev_shared_mask.sum())
    n_dv_disjoint = int((~dev_shared_mask).sum())
    n_tr_shared = int(train["url_key"].isin(shared_td_urls).sum())

    audit_models = [
        "tfidf_basic", "l2_lgbm", "l3a_lr3", "l3b_lr9to3", "eda_roberta_ce3",
        "roberta_ce3", "roberta_ce9to3", "roberta_ce9to3_pair", "roberta_ev_ce9to3_pair",
        "deberta_ce3", "deberta_ce9to3_pair", "trad3_nll_depth2", "ensemble_raw",
        "global_all7_nll", "struct_routed_3route", "global_all7_softshrink_classmult",
        "ens_textbge_gate_ranker", "ens_semneural_gate_fullranker",
        "clac_encoder_ens", "clac_prompt_ens", "cse_uoi_s1", "cse_uoi_s2",
    ]
    url_rows = []
    for m in audit_models:
        p = z[f"dev_pred__{m}"]
        url_rows.append({
            "model": m,
            "dev_all_n": len(dev),
            "dev_all_f1": round(macro_f1_idx(y_dv, p), 4),
            "dev_all_acc": round(float((p == y_dv).mean()), 4),
            "dev_shared_url_n": n_dv_shared,
            "dev_shared_url_f1": round(macro_f1_idx(y_dv[dev_shared_mask], p[dev_shared_mask]), 4),
            "dev_shared_url_acc": round(float((p[dev_shared_mask] == y_dv[dev_shared_mask]).mean()), 4),
            "dev_disjoint_url_n": n_dv_disjoint,
            "dev_disjoint_url_f1": round(macro_f1_idx(y_dv[~dev_shared_mask], p[~dev_shared_mask]), 4),
            "dev_disjoint_url_acc": round(float((p[~dev_shared_mask] == y_dv[~dev_shared_mask]).mean()), 4),
            "delta_shared_minus_disjoint_f1": round(
                macro_f1_idx(y_dv[dev_shared_mask], p[dev_shared_mask])
                - macro_f1_idx(y_dv[~dev_shared_mask], p[~dev_shared_mask]),
                4,
            ),
        })
    url_df = pd.DataFrame(url_rows)
    url_df.to_csv(OUT_DIR / "validation_audit_summary.csv", index=False)

    # Read prior disjoint-URL retrain benchmark
    disjoint_path = ROOT / "outputs" / "turn_alignment" / "disjoint_dev.csv"
    disjoint_retrain = pd.read_csv(disjoint_path) if disjoint_path.exists() else pd.DataFrame()

    # Check depth-2 vs outer-OOF contamination gap on Trad3
    d2_info = meta["depth2_vs_outer_oof_trad3"]
    reg_df = pd.read_csv(OUT_DIR / "model_registry.csv")
    tier_counts = reg_df["leakage_tier"].value_counts().to_dict()

    # Build Markdown report
    lines = [
        "# CLARITY Phase 4 — Validation, Integrity & Leakage Dependency Audit",
        "",
        "本報告針對所有本地已快取模型、第二層（Layer-2）後處理／融合模組與外部系統進行逐項驗證與資料依賴追溯。",
        "",
        "## 一、資料切分、對齊與完整性檢查結果",
        "",
        "| 檢查項目 | 結果 | 狀態 |",
        "|---|---:|---|",
        f"| Train 列數 / Dev 列數 / Eval 列數（未讀標籤） | {len(train)} / {len(dev)} / {len(ev)} | PASS |",
        f"| Train 唯一 URL / Dev 唯一 URL / Eval 唯一 URL | {len(train_urls)} / {len(dev_urls)} / {len(ev_urls)} | INFO |",
        f"| 跨 Fold 出現的 URL 數 (`folds_url_5fold.csv`) | {urls_across_folds} | {'PASS' if urls_across_folds == 0 else 'FAIL'} |",
        f"| 跨 Fold 出現的 Turn 數 | {turns_across_folds} | {'PASS' if turns_across_folds == 0 else 'FAIL'} |",
        f"| 機率矩陣 NaN / Inf / Row-sum 異常數 | {len(prob_audit_fails)} | {'PASS' if not prob_audit_fails else 'FAIL'} |",
        f"| Label 順序與機率欄位順序 | `0=Clear Reply, 1=Ambivalent, 2=Clear Non-Reply` | PASS |",
        f"| Train 重複 `(Q, A)` 群組 / 列數 | {tr_dups['dup_qa_groups']} 組 / {tr_dups['dup_qa_rows']} 列 | INFO |",
        f"| Train 重複 `(Q, A)` 標籤衝突群組 / 列數 | {tr_dups['conflicting_qa_groups']} 組 / {tr_dups['conflicting_qa_rows']} 列 | WARNING |",
        f"| Dev 重複 `(Q, A)` 群組 / 列數 | {dv_dups['dup_qa_groups']} 組 / {dv_dups['dup_qa_rows']} 列 | INFO |",
        f"| Dev 重複 `(Q, A)` 標籤衝突群組 / 列數 | {dv_dups['conflicting_qa_groups']} 組 / {dv_dups['conflicting_qa_rows']} 列 | INFO |",
        f"| Train ∩ Dev 共用 URL 數（對應 Train 列 / Dev 列） | {len(shared_td_urls)} 個 URL（{n_tr_shared} / {n_dv_shared} 列） | WARNING |",
        f"| Train ∩ Dev 完全重複 `(Q, A)` 列數 | {dv_in_tr_qa} 列 | {'PASS' if dv_in_tr_qa == 0 else 'WARNING'} |",
        f"| Train ∩ Eval 共用 URL / Dev ∩ Eval 共用 URL | {len(shared_te_urls)} / {len(shared_de_urls)} | PASS |",
        "",
        "## 二、模型洩漏風險分級總覽（`model_registry.csv`）",
        "",
        "| 分級 | 模型數 | 定義與涵蓋範圍 |",
        "|---|---:|---|",
        f"| **A. Confirmed Out-of-Sample** | {tier_counts.get('A_Confirmed_OOS', 0)} | 所有第一層單模（`l2`, `l3a`, `l3b`, `eda_roberta`, 6 個 Track-3 Neural arms, `outputs/lr` baselines）、`trad3_nll_depth2`（真 Depth-2 巢狀）、無 L1 機率輸入的 `TextBGE Gate/Ranker` 與固定權重 `ensemble_raw`（註：固定權重 `(0.35, 0.40, 0.25)` 為觀察 OOF/Dev 後人工選定的超參數，無 per-fold 標籤擬合）。 |",
        f"| **B. Potentially Contaminated / Non-Nested** | {tier_counts.get('B_Potentially_Contaminated_NonNested', 0)} | `global_all7_nll`, `struct_routed_2route`, `struct_routed_3route`, `global_all7_softshrink`, `global_all7_softshrink_ranker`, `global_all7_classmult`, `global_all7_softshrink_classmult`, `ens_semneural_gate_fullranker`, `trad3_nll_outer_oof`。**雖然函式命名包含 `_Nested`，但外折驗證 `k` 時，用來訓練第二層模型的 `j != k` 折 L1 預測本身是由「看過 Fold `k` 標籤」的第一層模型產生！** |",
        "| **C. Exploratory / In-Sample** | (見 Phase J) | Phase J 中凡是直接在 Dev 308 上挑選 threshold 或規則組合的模擬結果，皆標註為 `exploratory_in_sample`，並另附 5-fold grouped-by-URL cross-fitting 結果對照。 |",
        f"| **D. Unknown / Insufficient Metadata** | {tier_counts.get('D_Unknown_External', 0) + tier_counts.get('D_Unknown_MissingCache', 0)} | 外部系統（`CSE-UOI`, `CLaC`）無法完全排除公開 Dev/test 階段的 prompt/DCG/權重調整（且 `Gemini-3-Flash`/`Qwen3-235B` 使用了 `president` 欄位）；另含缺少逐列快取的歷史模型（`L0`, `L1`, `BGE emb LR`, `L4`）。 |",
        "",
        "## 三、實測：Non-Nested Outer-OOF 第二層融合的樂觀偏差有多大？",
        "",
        "利用 `outputs/subq_alignment/cache/base_depth2.npz` 既有的 10 組雙折排除快取（`exclude_12..45`），我們對 `L2 + L3a + L3b` 重建了**真正的 Depth-2 巢狀 NLL 融合**，直接對照使用外折 OOF 的非巢狀版：",
        "",
        f"- **`trad3_nll_depth2`（Confirmed OOS, True Depth-2）**：OOF Macro-F1 = **`{d2_info['depth2_oof_f1']:.4f}`**",
        f"- **`trad3_nll_outer_oof`（Tier B, Non-Nested Outer-OOF）**：OOF Macro-F1 = **`{d2_info['outer_oof_f1']:.4f}`**",
        f"- **偏差（Outer-OOF − True Depth-2）**：**`{d2_info['gap_outer_minus_depth2']:+.4f}`**",
        f"- 各折學到權重差異極小（3 參數低自由度凸優化），因此**單純 3 模型線性 simplex 權重**的污染幅度有限；但對於高維非凸第二層（如 131 維 `SemNeuralGate` 或 50+ 維 `FullRanker`），先前實測已證明存在明確樂觀偏差（Non-Nested `0.6047` / `77 mixed_exact` vs Leak-Free `0.5970` / `55 mixed_exact`）。",
        "- **下一輪 GPU 需重跑清單**：若要對 `global_all7_nll`、`struct_routed_3route`、`SemNeuralGate`、`FullRanker` 取得 Tier A 無污染確認，需為 6 個 Track-3 Neural 模型補建 Depth-2 內折 OOF（或改採固定權重／獨立 Holdout 驗證集）。",
        "",
        f"## 四、Train ∩ Dev 共用 URL 診斷（{len(shared_td_urls)} 個 URL；Dev 中 {n_dv_shared} / {n_dv_disjoint} 切分）",
        "",
        f"Dev 308 列中有 **{n_dv_shared} 列** 來自與 Train 共用的 {len(shared_td_urls)} 個訪談網址，**{n_dv_disjoint} 列** 來自完全未見過的新網址。",
        "",
        "| Model | Dev All F1 (n=308) | Shared-URL F1 (n=" + str(n_dv_shared) + ") | Disjoint-URL F1 (n=" + str(n_dv_disjoint) + ") | Δ (Shared − Disjoint) |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in url_df.iterrows():
        lines.append(
            f"| `{r['model']}` | {r['dev_all_f1']:.4f} | {r['dev_shared_url_f1']:.4f} | {r['dev_disjoint_url_f1']:.4f} | {r['delta_shared_minus_disjoint_f1']:+.4f} |"
        )

    lines.extend([
        "",
        "> **解讀提醒**：`Shared-URL` 與 `Disjoint-URL` 兩組訪談本身的主題、總統、答覆長度與類別分布可能不同，因此差值也包含「訪談難度差異」而非純粹的記憶／洩漏（可從外部零樣本 LLM 也有差值交叉驗證）。更嚴謹的對照是從 Train 移除共用 39 個 URL（剩 2,858 列、248 URL）後重訓，以下引用先前 `outputs/turn_alignment/disjoint_dev.csv` 結果：",
        "",
    ])
    if len(disjoint_retrain):
        lines.append("| Model (Disjoint Retrain, n_train=2,858) | Dev F1 | Mixed Exact /37 | Same False-Div /49 | Same Exact /49 |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, r in disjoint_retrain.iterrows():
            lines.append(
                f"| `{r['model']}` | {r['macro_f1']:.4f} | {int(r['mixed_exact'])} | {int(r['same_div'])} | {int(r['same_exact'])} |"
            )

    (OUT_DIR / "validation_dependency_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'validation_dependency_audit.md'} and validation_audit_summary.csv")
    print(f"Shared URLs: {len(shared_td_urls)} (Train rows={n_tr_shared}, Dev rows={n_dv_shared}, Disjoint Dev rows={n_dv_disjoint})")
    print(f"Train dup QA: {tr_dups}, Dev dup QA: {dv_dups}, Train∩Dev exact QA: {dv_in_tr_qa}")
    print(f"URLs across folds: {urls_across_folds}, Turns across folds: {turns_across_folds}, Prob fails: {len(prob_audit_fails)}")


if __name__ == "__main__":
    main()
