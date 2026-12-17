# NYCU Data Mining Final Project — CLARITY Deep EDA (`EDA` Branch)

> **Task**: SemEval-2026 Task 6 — CLARITY (Political Question-Answering Evasion Detection)  
> **Dataset**: [`ailsntua/QEvasion`](https://huggingface.co/datasets/ailsntua/QEvasion) (`Train = 3,448`, `Dev = 308`, `Eval = 237`; total `3,993` rows)  
> **Official Eval Leaderboard Background** (different split from Dev 308): `Llama 70B` (`0.82` / `0.57`), `TeleAI` (`0.89` / `0.68`), `CSE-UOI` (`0.85`), `SG-UniBuc-NLP` (`0.80`)  
> **Note**: `main` branch stays empty; all EDA code, aggregated tables, figures, PDF/MD reports, integrity tests, and modeling handoff artifacts live on branch `EDA`.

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
4. **Validation Split Leakage & Train URL 5-Fold OOF**:
   - Across 3 seeds (`QA TF-IDF`), `Random Stratified` leaks **59.41%** of validation rows from training turns (`0.5381` vs `0.4840` for `Group by URL`).
   - On fixed URL 5-fold OOF, `tfidf+basic` = **0.50727** (`60/416` exact, `156/480 = 32.5%` false div) beats `qa_tfidf` (`+0.0224`, 95% CI `[+0.0074, +0.0380]`), whereas `a_only_tfidf` (`0.5000`) gets **0/416 (0%)** exact turns.
5. **Truncation (`only_second`, 512) & RTX 3090 GPU Evidence Position (`BAAI/bge-base-en-v1.5`)**:
   - **28.57%** of Train (`985/3,448`) and **32.47%** of Dev (`100/308`) exceed 512 RoBERTa tokens. Under `truncation="only_second", max_length=512`, **218/985** Train `>512` candidate evidence sentences are `fully_truncated` and `102/985` are `partially_truncated`.
   - Frozen `BGE-base + LR` scores **0.4875** (vs `tfidf+basic` `0.5073`, 95% CI `[-0.0448, +0.0047]`).
6. **TeleAI-Style 9→3 Hierarchical Baseline (Train URL 5-Fold)**:
   - Under linear `TF-IDF+basic`, 9→3 probability summation (`0.4127` balanced / `0.4144` unweighted) significantly underperforms direct 3-class (`0.5073`, `-0.0946`, 95% CI `[-0.1154, -0.0735]`).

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

# 3. Integrity tests, figures, and PDF/MD reports
python tests/test_eda_integrity.py
python src/generate_figures.py
python src/build_pdf_report.py
```
