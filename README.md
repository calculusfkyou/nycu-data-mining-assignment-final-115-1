# NYCU Data Mining Final Project — CLARITY Deep EDA (`EDA` Branch)

> **Task**: SemEval-2026 Task 6 — CLARITY (Political Question-Answering Evasion Detection)  
> **Dataset**: [`ailsntua/QEvasion`](https://huggingface.co/datasets/ailsntua/QEvasion) (`Train = 3,448`, `Dev = 308`, `Eval = 237`; total `3,993` rows)  
> **Official Reference Baseline**: Llama 70B — Task 1 (3-class Clarity) Macro-F1 = **0.82**, Task 2 (9-class Evasion) Macro-F1 = **0.57**  
> **Note**: `main` branch is kept empty as requested; all EDA code, aggregated tables, figures, PDF report, and modeling handoff artifacts live on branch `EDA`.

---

## 1. Key Findings & Modeling Implications

1. **100% Data Provenance & Cross-Verification**:
   - Hugging Face `ailsntua/QEvasion` (`train` 3,448, `test` 308) matches the pinned GitHub CSVs (`CLaC-Lab/SemEval-2026-task6-CLARITY`) **100% row-for-row** in normalized `(question, interview_answer)` pairs and both label columns (`clarity_label`, `evasion_label`).
   - Prior `reproduce/` scripts (`eda.py`, `turn_diagnostics.py`, `clarity_baseline.py`) reproduced `reference/` locally with **0.0** numerical difference.
2. **Severe Class Imbalance & Long Tail**:
   - Predicting majority `Ambivalent` yields **59.2%** Acc (Macro-F1 **0.248**) on Train and **66.9%** Acc (Macro-F1 **0.267**) on Dev.
   - Subtask 2 (9-class Evasion) has a **13.3×** ratio (`Explicit` 1,052 vs `Partial/half-answer` 79).
3. **Same-Answer, Different-Question Phenomenon (`416` Mixed Turns)**:
   - Train has `2,062` unique turns; among `896` strict multi-question turns (no duplicate questions), **`416` turns (`1,049` rows)** assign **different** Clarity labels to the **exact same `interview_answer`** (e.g., `Train 779 vs 780`).
   - On these `416` turns, `Answer-only TF-IDF` achieves **0.0%** exact-turn accuracy (`0/416`), and the best linear model (`tfidf+basic`) reaches only **14.4%** (`60/416`).
4. **Validation Split Leakage (Why URL-Grouped 5-Fold CV is Mandatory)**:
   - Across 3 random seeds (`QA TF-IDF`), `Random Stratified` leaks **59.4%** of validation rows from training turns, inflating Macro-F1 (`0.538` vs `0.484` for `Group by URL`) while masking mixed-turn weakness (`31.0%` vs `49.6%`).
5. **Length Shift, 512-Token Truncation & RTX 3090 GPU Evidence Position**:
   - Eval answers are much shorter (median **57** cleaned words vs **213** Train / **297** Dev).
   - **28.57%** of Train (`985/3,448`) and **32.47%** of Dev (`100/308`) exceed **512 RoBERTa tokens**.
   - Using `BAAI/bge-base-en-v1.5` on RTX 3090, **21.93%** of Train >512 rows (`23.79%` for `Ambivalent`) and **22.00%** of Dev >512 rows have their highest-similarity evidence sentence starting **after token 512**.
6. **Frozen Bi-Encoder Limits vs Cross-Encoder Motivation**:
   - Within `340` Clear-vs-Ambivalent mixed turns, `cos(Q_clear, A) > cos(Q_ambiv, A)` holds in **64.71%** (Wilcoxon $p = 7.69 \times 10^{-11}$).
   - However, frozen `BGE-base + LR` achieves only **0.4875** Macro-F1 (vs `tfidf+basic` **0.5073**; paired URL-bootstrap 95% CI `[-0.0430, +0.0082]`), and `Implicit` vs `Explicit` overlap heavily in sentence-level similarity (`0.6183` vs `0.6191`). Fine-tuned Cross-Encoders with chunking/sentence selection are required.
7. **Eval Format Shifts & Forbidden Columns**:
   - **96.2%** (`228/237`) of Eval answers start with speaker tags (`THE PRESIDENT.`, `The President.`, etc.) and **97.89%** contain newlines. Strip speaker tags before inference.
   - Do **not** use `question_order` (Train/Dev = `1–73` interview-level; Eval = `0–2` turn-level), `multiple_questions` (Train has only `86` True vs `2,284` actual multi-question rows), or `gpt3.5_*` / annotator columns.

---

## 2. Repository Structure

```text
.
├── CLARITY_HANDOFF.md                 # Original handoff specification
├── README.md                          # This file
├── requirements.txt                   # Core reproducible CPU/EDA dependencies (Python 3.12)
├── requirements-gpu.txt               # GPU / Tokenizer / UMAP / PDF extensions
├── reference/                         # Prior reference outputs for parity checks
├── reproduce/                         # Prior reproduction scripts (eda.py, turn_diagnostics.py, clarity_baseline.py)
├── src/
│   ├── verify_hf_and_format_audit.py  # HF vs CSV check, Eval format audit, Dev Fleiss' Kappa & bias, case studies
│   ├── ablation_and_splits.py         # Priority A ablation, 3-seed split leakage, sensitivity, modeling handoff
│   ├── tokenizer_and_truncation.py    # roberta-base & deberta-v3-base exact token length & >512 rates
│   ├── gpu_embedding_eda.py           # RTX 3090 BGE-base sentence evidence, >512 risk, UMAP, B4/B4+, Subtask 2
│   ├── generate_figures.py            # 6 publication-quality Traditional Chinese figures (300 DPI)
│   └── build_pdf_report.py            # Builds reports/CLARITY_EDA_Report.pdf
├── outputs/
│   ├── eda/                           # Reproduced summary.json & plots
│   ├── turns/                         # Reproduced turn_counts.csv & turn_scores.csv
│   ├── lr/                            # Reproduced scores.csv & paired_deltas.csv
│   ├── deep_eda/                      # All new CPU + GPU JSON/CSV findings
│   ├── figures/                       # fig1..fig6 PNGs (300 DPI)
│   └── handoff/
│       ├── folds_url_5fold.csv        # Fixed 5-fold URL-grouped CV split (3,448 rows, 0 leakage)
│       └── column_whitelist.json      # Allowed inputs, forbidden columns, Eval regex, experiment specs
└── reports/
    ├── CLARITY_EDA_Summary_1Page.md   # 1-page Traditional Chinese summary + group message
    └── CLARITY_EDA_Report.pdf         # Full Traditional Chinese EDA report
```

*(Raw CSVs in `data/` and large `.npy` / `oof.csv` files are gitignored; scripts automatically download and SHA-verify them on run.)*

---

## 3. Environment & Reproduction Commands

```bash
conda create -n clarity-eda python=3.12 -y
conda activate clarity-eda
pip install -r requirements.txt
pip install -r requirements-gpu.txt

# 1. Reproduce prior baseline & audit (downloads & SHA-verifies data/train.csv, dev.csv, eval.csv)
python reproduce/eda.py --data data --out outputs/eda
python reproduce/turn_diagnostics.py --data data --out outputs/turns
python reproduce/clarity_baseline.py data/train.csv --out outputs/lr
python reproduce/turn_diagnostics.py --data data --oof outputs/lr/oof.csv --out outputs/turns

# 2. Run deep local EDA (CPU + RTX 3090 GPU)
python src/verify_hf_and_format_audit.py
python src/ablation_and_splits.py
python src/tokenizer_and_truncation.py
python src/gpu_embedding_eda.py

# 3. Generate figures & PDF report
python src/generate_figures.py
python src/build_pdf_report.py
```
