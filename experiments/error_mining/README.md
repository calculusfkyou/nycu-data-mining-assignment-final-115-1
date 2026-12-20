# CLARITY Phase 4 — Error Mining, Model Complementarity & Pre-LLM Architecture Discovery

本目錄包含零 GPU、零新 LLM 推論的完整錯誤探勘與前 LLM 架構診斷流程。所有分析嚴格使用本地既有快取（Train 3,448 列、Dev 308 列，固定 URL 5-fold CV），不存取官方 Eval 標籤，也不修改原始 EDA 主報告。

## 執行方式

建議使用本地 SSD 虛擬環境並限制 BLAS 單執行緒：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /tmp/venv-clarity-em/bin/python experiments/error_mining/run_all.py
```

驗證完整性測試：

```bash
/tmp/venv-clarity-em/bin/pytest -v tests/test_error_mining_integrity.py
/tmp/venv-clarity-em/bin/pytest -v tests/test_eda_integrity.py
```

## 模組結構

| 檔案 | 階段 | 主要產出 |
|---|---|---|
| `common_em.py` | 共用 | 標籤常數、模型家族配色、URL Bootstrap / Permutation / McNemar / Holm / BH |
| `inventory.py` | Phase A | `outputs/error_mining/model_registry.csv` |
| `prediction_alignment.py` | Phase A/B | `local_cache/aligned_predictions.npz`（含真 Depth-2 Trad3 巢狀融合） |
| `validation_audit.py` | Phase B | `validation_dependency_audit.md`、`validation_audit_summary.csv` |
| `build_error_matrix.py` | Phase C | `local_cache/master_error_matrix_*.parquet`、`master_error_matrix_schema.json` |
| `model_complementarity.py` | Phase D | `model_profiles_{train,dev}.csv`、`pairwise_complementarity.csv`、`family_complementarity.csv` |
| `oracle_analysis.py` | Phase E | `oracle_summary.csv`、`oracle_turn_ab.csv`、`oracle_marginal_shapley.csv`、`oracle_headroom_decomposition.csv` |
| `failure_taxonomy.py` | Phase F | `question_type_errors.csv`、`failure_taxonomy.csv`、`feature_error_mining.csv` |
| `external_llm_forensics.py` | Phase G | `external_llm_rescue.csv`、`cross_llm_complementarity.csv`、`external_llm_forensics_summary.json` |
| `uncertainty_analysis.py` | Phase I | `uncertainty_summary.csv`、`error_predictability.csv`、`rescue_predictability.csv` |
| `routing_simulation.py` | Phase J | `routing_budget_curves.csv`、`parallel_interaction_summary.csv` |
| `annotation_analysis.py` | Phase K | `annotation_analysis.csv`、`annotation_model_agreement.csv`、`annotation_summary.json` |
| `export_casebook_candidates.py` | Phase H | `local_cache/casebook_candidates.json`（供人工檢視撰寫 Casebook） |
| `architecture_synthesis.py` | Phase L | `architecture_evidence.csv` |
| `generate_figures.py` | Visual | `outputs/error_mining/figures/fig01..fig12_*.png` |

## 資料隱私與 Git 追蹤

逐題完整矩陣、原始英文逐字稿、受限制的外部預測與大型快取皆存放於 `outputs/error_mining/local_cache/`，並已列入 `.gitignore`；公開 repo 僅保留程式碼、統計彙總表、架構評估、圖表與報告。
