#!/usr/bin/env python3
"""RTX 3090 GPU Cross-Encoder baseline (roberta-base, 3-class Clarity):
1. Fine-tune on fixed Train URL 5-fold CV (outputs/handoff/folds_url_5fold.csv) with
   truncation='only_second', max_length=512, balanced CrossEntropyLoss, 3 epochs, fp16.
2. Evaluate pooled OOF (n=3,448) + 5-fold probability-averaged Dev (n=308) predictions
   using the exact same turn diagnostics (including failed_constant on mixed turns).
3. Paired URL bootstrap (5,000x, seed=42) on Train OOF vs TF-IDF+basic.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
from eda import LABELS, load, norm  # noqa: E402
from turn_diagnostics import annotate as annotate_turns  # noqa: E402
from ablation_and_splits import paired_url_bootstrap  # noqa: E402
from dev_benchmark_and_stage2_audit import evaluate_dev_system  # noqa: E402

MODEL_NAME = "roberta-base"
SEED = 42
EPOCHS = 3
BATCH_SIZE = 16
LR = 2e-5
MAX_LEN = 512


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class QADataset(Dataset):
    def __init__(self, enc: dict, labels: np.ndarray | None = None):
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict:
        item = {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def eval_turn_suite(turn_df: pd.DataFrame, pred: np.ndarray) -> dict:
    return evaluate_dev_system(turn_df, pred)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for cross_encoder_baseline.py"
    set_seed(SEED)
    device = torch.device("cuda")
    print(f"Training {MODEL_NAME} Cross-Encoder on {torch.cuda.get_device_name(0)}", flush=True)

    data_dir = Path("data")
    cache_dir = data_dir / "external_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("outputs/deep_eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load("train", data_dir)
    dev_df = load("dev", data_dir)
    train_turns = annotate_turns(train_df, labeled=True)
    dev_turns = annotate_turns(dev_df, labeled=True)

    folds_df = pd.read_csv("outputs/handoff/folds_url_5fold.csv").sort_values("row_idx").reset_index(drop=True)
    folds = folds_df["fold"].to_numpy()

    lbl_to_id = {l: i for i, l in enumerate(LABELS)}
    y_ids = np.array([lbl_to_id[l] for l in train_df["clarity_label"]], dtype=int)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tr_enc = tok(
        train_df["question"].tolist(),
        train_df["interview_answer"].tolist(),
        truncation="only_second",
        max_length=MAX_LEN,
        padding="max_length",
    )
    dv_enc = tok(
        dev_df["question"].tolist(),
        dev_df["interview_answer"].tolist(),
        truncation="only_second",
        max_length=MAX_LEN,
        padding="max_length",
    )
    dev_loader = DataLoader(QADataset(dv_enc), batch_size=32, shuffle=False)

    oof_probs = np.zeros((len(train_df), len(LABELS)), dtype=float)
    dev_probs_sum = np.zeros((len(dev_df), len(LABELS)), dtype=float)

    for fold_id in sorted(np.unique(folds)):
        print(f"--- Fold {fold_id}/5 ---", flush=True)
        tr_idx = np.where(folds != fold_id)[0]
        va_idx = np.where(folds == fold_id)[0]

        tr_sub = {k: [v[i] for i in tr_idx] for k, v in tr_enc.items()}
        va_sub = {k: [v[i] for i in va_idx] for k, v in tr_enc.items()}
        tr_loader = DataLoader(QADataset(tr_sub, y_ids[tr_idx]), batch_size=BATCH_SIZE, shuffle=True)
        va_loader = DataLoader(QADataset(va_sub), batch_size=32, shuffle=False)

        counts = Counter(y_ids[tr_idx])
        weights = torch.tensor([len(tr_idx) / (3.0 * counts[c]) for c in range(len(LABELS))], dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weights)

        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(LABELS)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        total_steps = len(tr_loader) * EPOCHS
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
        scaler = torch.amp.GradScaler("cuda")

        for ep in range(1, EPOCHS + 1):
            model.train()
            tot_loss = 0.0
            for batch in tr_loader:
                opt.zero_grad()
                input_ids = batch["input_ids"].to(device)
                attn = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast("cuda"):
                    logits = model(input_ids=input_ids, attention_mask=attn).logits
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot_loss += float(loss.item())
            print(f"  Epoch {ep}/{EPOCHS} loss={tot_loss / len(tr_loader):.4f}", flush=True)

        model.eval()
        va_probs_list = []
        with torch.no_grad():
            for batch in va_loader:
                with torch.amp.autocast("cuda"):
                    logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
                va_probs_list.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        oof_probs[va_idx] = np.vstack(va_probs_list)

        dv_probs_list = []
        with torch.no_grad():
            for batch in dev_loader:
                with torch.amp.autocast("cuda"):
                    logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
                dv_probs_list.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        dev_probs_sum += np.vstack(dv_probs_list) / 5.0

        del model, opt, sched, scaler
        torch.cuda.empty_cache()

    oof_pred = np.array([LABELS[i] for i in np.argmax(oof_probs, axis=1)], dtype=object)
    dev_pred = np.array([LABELS[i] for i in np.argmax(dev_probs_sum, axis=1)], dtype=object)

    pd.DataFrame({"row_idx": np.arange(len(train_df)), "fold": folds, "gold": train_df["clarity_label"], "pred": oof_pred}).to_csv(
        cache_dir / "roberta_oof.csv", index=False
    )
    pd.DataFrame({"index": np.arange(len(dev_df)), "gold": dev_df["clarity_label"], "pred": dev_pred}).to_csv(
        cache_dir / "roberta_dev_preds.csv", index=False
    )

    train_res = eval_turn_suite(train_turns, oof_pred)
    dev_res = eval_turn_suite(dev_turns, dev_pred)

    # Bootstrap on Train OOF vs TF-IDF+basic (reproduce/outputs/lr/oof.csv)
    lr_oof = pd.read_csv("outputs/lr/oof.csv").sort_values("row").reset_index(drop=True)
    groups = train_df["url"].map(norm).to_numpy()
    boot_vs_basic = paired_url_bootstrap(train_df["clarity_label"].to_numpy(), groups, oof_pred, lr_oof["tfidf+basic"].to_numpy())

    out = {
        "model": MODEL_NAME,
        "hyperparams": {"max_length": MAX_LEN, "truncation": "only_second", "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR, "seed": SEED, "class_weight": "balanced"},
        "train_url_5fold_oof": train_res,
        "dev_5fold_ensemble": dev_res,
        "train_oof_bootstrap_vs_tfidf_basic": boot_vs_basic,
    }
    (out_dir / "cross_encoder_baseline.json").write_text(json.dumps(out, indent=2))

    summary_rows = [
        {
            "eval_split": "Train_URL_5Fold_OOF",
            "n": len(train_df),
            "macro_f1": train_res["macro_f1"],
            "clear_reply_f1": train_res["per_class_f1"]["Clear Reply"],
            "ambivalent_f1": train_res["per_class_f1"]["Ambivalent"],
            "non_reply_f1": train_res["per_class_f1"]["Clear Non-Reply"],
            "mixed_turns": train_res["strict_mixed"]["turns"],
            "mixed_exact": train_res["strict_mixed"]["exact_turns"],
            "mixed_failed_constant": train_res["strict_mixed"]["failed_constant"],
            "same_turns": train_res["strict_same"]["turns"],
            "same_false_div": train_res["strict_same"]["varied_turns"],
        },
        {
            "eval_split": "Dev_5Fold_Ensemble",
            "n": len(dev_df),
            "macro_f1": dev_res["macro_f1"],
            "clear_reply_f1": dev_res["per_class_f1"]["Clear Reply"],
            "ambivalent_f1": dev_res["per_class_f1"]["Ambivalent"],
            "non_reply_f1": dev_res["per_class_f1"]["Clear Non-Reply"],
            "mixed_turns": dev_res["strict_mixed"]["turns"],
            "mixed_exact": dev_res["strict_mixed"]["exact_turns"],
            "mixed_failed_constant": dev_res["strict_mixed"]["failed_constant"],
            "same_turns": dev_res["strict_same"]["turns"],
            "same_false_div": dev_res["strict_same"]["varied_turns"],
        },
    ]
    pd.DataFrame(summary_rows).to_csv(out_dir / "cross_encoder_summary.csv", index=False)
    print("\n=== RoBERTa-base Cross-Encoder Summary ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("Train OOF Bootstrap vs TF-IDF+basic:", json.dumps(boot_vs_basic, indent=2))


if __name__ == "__main__":
    main()
