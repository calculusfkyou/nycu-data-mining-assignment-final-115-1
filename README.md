# NYCU Data Mining Final Project — CLARITY (`experiments-cthou` Final Freeze)

> **Status**: **RESEARCH FROZEN (2026-12-21)** ｜ **Pre-Eval Commit**: `7fda3a4` ｜ **Teammate Ref**: `origin/experiments-cpoe@2c25b22`
> **Start Here (AI Agent Fast-Absorb & 10-min Teammate Onboarding)**: [`AGENT_HANDOFF.md`](AGENT_HANDOFF.md) · [`agent_transfer_manifest.json`](outputs/phase6_final/agent_transfer_manifest.json) · [`FINAL_FREEZE.md`](FINAL_FREEZE.md) · [`CLARITY_FINAL_HANDOFF.md`](reports/CLARITY_FINAL_HANDOFF.md) · [`CLARITY_FINAL_RESEARCH_REPORT.md`](reports/CLARITY_FINAL_RESEARCH_REPORT.md) · [`CLARITY_FINAL_AUDIT.md`](reports/CLARITY_FINAL_AUDIT.md) · [`CLARITY_MODEL_CARDS.md`](reports/CLARITY_MODEL_CARDS.md) · [`CLARITY_PRESENTATION_KIT.md`](reports/CLARITY_PRESENTATION_KIT.md)
> **Core Scoreboard (Macro-F1, `Eval 237` = public-label offline reevaluation)**:
> `F6: Cond Gating (~0.883×M9 + 0.117×E1)` OOF **`0.7050`** / Dev `0.7631` / Eval **`0.8058`** (ECE **`0.0433`**; *not standalone `M9`*) · `Qwen Evidence (exp3)` Dev `0.7045` / Eval **`0.8035`** (97.47% grounded) · `F4b: Expert LR Stack` OOF `0.6932` / Dev **`0.7920`** / Eval **`0.7960`** (Brier **`0.2713`**, LL **`0.4545`**) · `F1: 3-Expert Avg` Eval `0.7808` · `E1: SG43+D0 Avg` Eval `0.7617` · `Arch C (Original)` OOF `0.6741` / Dev `0.7259` / Eval `unavailable` (Phase 3 checkpoints not saved).
> **Zero-GPU GitHub-Only Reproduction**:
> ```bash
> python experiments/phase6_final/cli.py --mode cached
> python experiments/phase6_final/cli.py --mode verify
> python experiments/phase6_final/cli.py --mode reproduce-f4b
> python experiments/phase6_final/cli.py --mode figures
> ```

---

## Historical Phase 1–2 Deep EDA Summary (`EDA` Branch Baseline)

> **Task**: SemEval-2026 Task 6 — CLARITY (Political Question-Answering Evasion Detection)  
> **Dataset**: [`ailsntua/QEvasion`](https://huggingface.co/datasets/ailsntua/QEvasion) (`Train = 3,448`, `Dev = 308`, `Eval = 237`; total `3,993` rows)  
> **Official Eval Leaderboard Background** (different split from Dev 308): `Llama 70B` (`0.82` / `0.57`), `TeleAI` (`0.89` / `0.68`), `CSE-UOI` (`0.85`), `SG-UniBuc-NLP` (`0.80`)  
> **Note**: `main` branch stays empty; all EDA code, aggregated tables, figures, PDF/MD reports, integrity tests, and modeling handoff artifacts live on branch `EDA`.  
> **Reports**: [`CLARITY_EDA_Report.md`](reports/CLARITY_EDA_Report.md) (Main Report) · [`CLARITY_EDA_Report_Extended.md`](reports/CLARITY_EDA_Report_Extended.md) (Extended 15-Hypothesis & L0–L4 Ladder) · [`CLARITY_EDA_Summary_1Page.md`](reports/CLARITY_EDA_Summary_1Page.md) (1-Page Summary) · [`CLARITY_EDA_Report.pdf`](reports/CLARITY_EDA_Report.pdf)

---

## 1. Key Findings (Round 1 + Round 2)

1. **Data Provenance & P0 Format Audit**:
   - HF `ailsntua/QEvasion` (`train` 3,448 / `test` 308) matches pinned GitHub CSVs **100% row-for-row**; Train & Dev share `39` URLs but `0` turns and `0` QA pairs.
   - Updated `SPEAKER_PREFIX_RE` matches **237/237 (100%)** of Eval rows (including `PRESIDENT:` and accented names like `President Peña Nieto.`, `President Niinistö.`); cleaned Eval median length = **57** words (mean `1.99` words removed, coverage `0.3289`).
2. **Dev (n=308) Unified Benchmark (Local Baselines vs 4 Public External Systems)**:
   - Local baselines fit on full Train (`3,448`): `Local TF-IDF+basic` = **0.4849** (`8/37` `strict_mixed` exact turns, `20/49` `strict_same` false divergence); `Local TF-IDF+adapted` = **0.4952**.
   - Public Dev predictions (100% index & text verified): `CLaC Encoder` = **0.7051** (`7/37` exact, `5/49` div), `CLaC Prompt` = **0.7815** (`14/37`, `8/49`), `CSE-UOI Stage 1` = **0.7941** (`19/37`, `13/49`), `CSE-UOI Stage 2` = **0.8100** (`18/37`, `7/49`).
3. **CSE-UOI Stage 1 → Stage 2 Audit (`code/dcg_stage2.py`)**:
   - `_DCG` triggered on `100` rows (using Gemini output length + Grok consensus, *not* president answer length), changing **33 predictions — all to `Ambivalent`** (`20` fixed, `13` broken, net `+7`).
   - It halved `strict_same` false divergence (`13/49 → 7/49`, 5,000-URL bootstrap `-12.2 pp`, 95% CI `[-24.2%, 0.0%]`), but `strict_mixed` exact turns slipped (`19/37 → 18/37`; rescued `5`, lost `6`, 95% CI `[-20.5%, +12.2%]`).
   - Crucially, **15/19 (78.9%)** of Stage 2's failed `strict_mixed` turns and **11/11 (100%)** of its failed two-question `strict_mixed_two` turns (`8/11` with human annotator disagreement) predicted the **same class for every sub-question**.
4. **RTX 3090 GPU `RoBERTa-base` Cross-Encoder & Question Info-Type Analysis**:
   - Fine-tuned `roberta-base` (`truncation="only_second", max_length=512`, balanced CE) achieves **0.5346** Train URL 5-Fold OOF (`+0.0273` vs `direct3`, 95% CI `[-0.0002, +0.0539]`, crossing zero so not statistically significant) and **0.5641** on Dev (`5-fold ensemble`), with low `strict_same` false divergence (`38/480 = 7.9%` Train, `2/49 = 4.1%` Dev) — yet **370/400 (92.5%)** of failed Train mixed turns and **33/34 (97.1%)** of failed Dev mixed turns collapse to constant predictions, showing limited sensitivity to the target sub-question!
   - By question info-type on Dev, `CSE-UOI Stage 2` errors are lowest on `Yes/No` (`12.0%`) and ~1.6–2× higher on `Method/How` (`23.5%`), `Reason/Why` (`22.2%`), `Entity/Fact` (`19.6%`), and `Time/When` (`19.1%`).
5. **Truncation (`only_second`, 512) & 9→3 Parent-Class Weight Fix**:
   - **28.57%** of Train (`985/3,448`) and **32.47%** of Dev (`100/308`) exceed 512 RoBERTa tokens; **218/985 (22.13%)** Train candidate evidence sentences are `fully_truncated` under `truncation="only_second"`.
   - Fixing 9-class `class_weight="balanced"` (implicit `1:5:3` coarse weights, `0.4127`) to equal 3-parent-class sample weights (`balanced3_weights_on9`) jumps Macro-F1 to **0.5112** (`+0.0985`, 95% CI `[+0.0769, +0.1197]`; `+0.0039` vs `direct3`, 95% CI `[-0.0071, +0.0139]`).
6. **Extended 15-Hypothesis Audit & Feature Ladder (L0–L4)**:
   - Audited non-standard cues under strict whitelist (`H2` dash density `p=2.17e-12`, `H5` first-3-words `Yes/No` `1.81×` Clear & `I don't/What` `3.27×` Non-Reply, `H10` gzip `H=202.72`, `H12` sibling subquestion lexical competition `51.54%` vs `32.26%`, `H14` filibuster ratio `H=148.54`, `H15` Dev 9-class disagreement length `270.6` vs `377.4` words), with `H1` Dev reversal, `H6` descriptive-only, `H11` unconfirmed after tie-breaking fix, and `H13` diagnostic-only caveats explicitly documented.
   - Feature-only `L2_NowDongZoo_LGBM` (no TF-IDF) reaches **0.5356** Train URL 5-Fold OOF (`0.4956` Dev); multi-view TF-IDF + features + `9→3` projection (`L3b_MultiViewTFIDF+Zoo_LR9to3`) reaches **0.5509** OOF (`+0.0416`, 95% CI `[+0.0196, +0.0634]`, Dev `0.5225`), while nested sibling stacking (`L4`) reveals the precision/divergence tradeoff motivating separate Divergence Gating and Pairwise Ranking.

---

## 2. Reproduction & Integrity Commands

```bash
conda create -n clarity-eda python=3.12 -y
conda activate clarity-eda
pip install -r requirements.txt
pip install -r requirements-gpu.txt

# 1. Prior baseline & audit
python reproduce/eda.py --data data --out outputs/eda
python reproduce/turn_diagnostics.py --data data --out outputs/turns
python reproduce/clarity_baseline.py data/train.csv --out outputs/lr
python reproduce/turn_diagnostics.py --data data --oof outputs/lr/oof.csv --out outputs/turns

# 2. Deep local EDA (CPU + RTX 3090 GPU + Dev benchmark + 9->3 experiment)
python src/verify_hf_and_format_audit.py
python src/ablation_and_splits.py
python src/tokenizer_and_truncation.py
python src/gpu_embedding_eda.py
python src/dev_benchmark_and_stage2_audit.py
python src/hierarchical_9to3_experiment.py
python src/cross_encoder_baseline.py
python src/question_info_type_analysis.py

# 3. Integrity tests, figures, and PDF/MD reports
python tests/test_eda_integrity.py
python src/generate_figures.py
python src/build_pdf_report.py

# 4. Extended hypothesis lab & feature ladder
python src/now_dong/hypothesis_lab.py
python src/now_dong/experiment_ladder.py
python src/now_dong/generate_now_dong_figures.py
```
