"""Track 3: Cross-Encoder (RoBERTa / DeBERTa-v3) + Turn-Grouped Pairwise Ranking Loss.

Runs on fixed 5-fold URL CV (`outputs/handoff/folds_url_5fold.csv`) + full-Train -> Dev.
Pure PyTorch + transformers (zero sklearn dependency).
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_utils as nd  # noqa: E402

LABELS = nd.LABELS
EVASION_LABELS = nd.EVASION_LABELS
EVASION_TO_CLARITY = nd.EVASION_TO_CLARITY
EVASION_IDX_TO_CLARITY_IDX = [LABELS.index(EVASION_TO_CLARITY[e]) for e in EVASION_LABELS]

ARM_CONFIGS = {
    "roberta_ce3": dict(model="FacebookAI/roberta-base", mode="ce3", use_ev=False, default_lr=2e-5),
    "roberta_ce9to3": dict(model="FacebookAI/roberta-base", mode="ce9to3", use_ev=False, default_lr=2e-5),
    "roberta_ce9to3_pair": dict(model="FacebookAI/roberta-base", mode="ce9to3_pair", use_ev=False, default_lr=2e-5),
    "roberta_ev_ce9to3_pair": dict(model="FacebookAI/roberta-base", mode="ce9to3_pair", use_ev=True, default_lr=2e-5),
    "deberta_ce3": dict(model="microsoft/deberta-v3-base", mode="ce3", use_ev=False, default_lr=1.5e-5),
    "deberta_ce9to3_pair": dict(model="microsoft/deberta-v3-base", mode="ce9to3_pair", use_ev=False, default_lr=1.5e-5),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def project_9to3_np(p9: np.ndarray) -> np.ndarray:
    p3 = np.zeros((p9.shape[0], 3), dtype=np.float64)
    for j, c_idx in enumerate(EVASION_IDX_TO_CLARITY_IDX):
        p3[:, c_idx] += p9[:, j]
    return p3


def project_9to3_torch(p9: torch.Tensor) -> torch.Tensor:
    p3 = torch.zeros((p9.shape[0], 3), dtype=p9.dtype, device=p9.device)
    for j, c_idx in enumerate(EVASION_IDX_TO_CLARITY_IDX):
        p3[:, c_idx] = p3[:, c_idx] + p9[:, j]
    return p3


def macro_f1_np(y_idx: np.ndarray, pred_idx: np.ndarray) -> float:
    h = np.bincount(3 * y_idx + pred_idx, minlength=9).reshape(3, 3)
    return float((2.0 * np.diag(h) / np.maximum(1, h.sum(0) + h.sum(1))).mean())


def two_q_ranking_acc(df_ann: pd.DataFrame, p3: np.ndarray) -> tuple[int, int, float]:
    y_idx = np.array([LABELS.index(s) for s in df_ann["clarity_label"]])
    margin = np.log(np.maximum(p3[:, 0], 1e-8)) - np.log(np.maximum(p3[:, 1], 1e-8))
    wins = 0.0
    total = 0
    for grp in df_ann.groupby("turn_key", sort=False).indices.values():
        g = np.asarray(grp, dtype=int)
        if len(g) == 2 and df_ann["no_repeats"].iat[g[0]] and (y_idx[g] == 0).sum() == 1 and (y_idx[g] == 1).sum() == 1:
            total += 1
            ic = g[y_idx[g] == 0][0]
            ia = g[y_idx[g] == 1][0]
            if margin[ic] > margin[ia]:
                wins += 1.0
            elif margin[ic] == margin[ia]:
                wins += 0.5
    return int(round(wins)), total, float(wins / max(1, total))


class QADataset(Dataset):
    def __init__(self, enc_list: list[dict], y3: np.ndarray, y9: np.ndarray, turn_ids: np.ndarray, weights: np.ndarray):
        self.enc_list = enc_list
        self.y3 = y3
        self.y9 = y9
        self.turn_ids = turn_ids
        self.weights = weights

    def __len__(self) -> int:
        return len(self.enc_list)

    def __getitem__(self, idx: int) -> dict:
        item = dict(self.enc_list[idx])
        item["y3"] = int(self.y3[idx])
        item["y9"] = int(self.y9[idx])
        item["turn_id"] = int(self.turn_ids[idx])
        item["weight"] = float(self.weights[idx])
        return item


class TurnGroupedBatchSampler(Sampler[list[int]]):
    """Pack complete turns into batches of up to `batch_size` rows, shuffled by turn each epoch."""

    def __init__(self, turn_ids: np.ndarray, batch_size: int, seed: int = 42):
        groups = defaultdict(list)
        for i, tid in enumerate(turn_ids):
            groups[int(tid)].append(i)
        self.turn_lists = list(groups.values())
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        turns = list(self.turn_lists)
        rng.shuffle(turns)
        batch: list[int] = []
        for t in turns:
            if batch and len(batch) + len(t) > self.batch_size:
                yield batch
                batch = []
            batch.extend(t)
        if batch:
            yield batch

    def __len__(self) -> int:
        return max(1, (sum(len(t) for t in self.turn_lists) + self.batch_size - 1) // self.batch_size)


def make_collate_fn(pad_id: int):
    def collate(items: list[dict]) -> dict:
        max_len = max(len(x["input_ids"]) for x in items)
        bs = len(items)
        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        has_tti = "token_type_ids" in items[0]
        token_type_ids = torch.zeros((bs, max_len), dtype=torch.long) if has_tti else None

        for i, x in enumerate(items):
            l = len(x["input_ids"])
            input_ids[i, :l] = torch.tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :l] = torch.tensor(x["attention_mask"], dtype=torch.long)
            if has_tti:
                token_type_ids[i, :l] = torch.tensor(x["token_type_ids"], dtype=torch.long)

        out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "y3": torch.tensor([x["y3"] for x in items], dtype=torch.long),
            "y9": torch.tensor([x["y9"] for x in items], dtype=torch.long),
            "turn_id": torch.tensor([x["turn_id"] for x in items], dtype=torch.long),
            "weight": torch.tensor([x["weight"] for x in items], dtype=torch.float32),
        }
        if token_type_ids is not None:
            out["token_type_ids"] = token_type_ids
        return out

    return collate


class ClarityEncoder(nn.Module):
    def __init__(self, model_name: str, num_classes: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name).float()
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: torch.Tensor | None = None) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.encoder(**kwargs)
        cls = self.drop(out.last_hidden_state[:, 0])
        return self.head(cls)


def tokenize_split(df_ann: pd.DataFrame, tokenizer, ans_col: str, max_length: int = 512) -> list[dict]:
    qs = df_ann["question"].astype(str).tolist()
    ans = df_ann[ans_col].astype(str).tolist()
    enc = tokenizer(qs, ans, truncation="only_second", max_length=max_length, padding=False)
    keys = list(enc.keys())
    return [{k: enc[k][i] for k in keys} for i in range(len(qs))]


def compute_sample_weights(y3: np.ndarray) -> np.ndarray:
    n = len(y3)
    counts = np.bincount(y3, minlength=3).astype(np.float64)
    w_cls = n / (3.0 * np.maximum(1.0, counts))
    return w_cls[y3].astype(np.float32)


def train_and_predict(
    model_name: str,
    mode: str,
    train_enc: list[dict],
    y3_tr: np.ndarray,
    y9_tr: np.ndarray,
    turn_ids_tr: np.ndarray,
    val_enc: list[dict],
    pad_id: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    pair_weight: float,
    margin: float,
    seed: int,
) -> np.ndarray:
    set_seed(seed)
    num_classes = 3 if mode == "ce3" else 9
    weights = compute_sample_weights(y3_tr)
    ds_tr = QADataset(train_enc, y3_tr, y9_tr, turn_ids_tr, weights)
    ds_va = QADataset(val_enc, np.zeros(len(val_enc), dtype=np.int64), np.zeros(len(val_enc), dtype=np.int64), np.arange(len(val_enc)), np.ones(len(val_enc), dtype=np.float32))

    collate = make_collate_fn(pad_id)
    if "pair" in mode:
        sampler = TurnGroupedBatchSampler(turn_ids_tr, batch_size=batch_size, seed=seed)
        dl_tr = DataLoader(ds_tr, batch_sampler=sampler, collate_fn=collate, num_workers=2, pin_memory=True)
    else:
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, collate_fn=collate, num_workers=2, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=batch_size * 2, shuffle=False, collate_fn=collate, num_workers=2, pin_memory=True)

    model = ClarityEncoder(model_name, num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, len(dl_tr) * epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    for ep in range(epochs):
        model.train()
        for batch in dl_tr:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            token_type_ids = batch["token_type_ids"].to(device, non_blocking=True) if "token_type_ids" in batch else None
            y3_b = batch["y3"].to(device, non_blocking=True)
            y9_b = batch["y9"].to(device, non_blocking=True)
            w_b = batch["weight"].to(device, non_blocking=True)
            tid_b = batch["turn_id"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids, attention_mask, token_type_ids)
                if mode == "ce3":
                    ce = F.cross_entropy(logits, y3_b, reduction="none")
                    loss = (ce * w_b).mean()
                else:
                    ce = F.cross_entropy(logits, y9_b, reduction="none")
                    loss = (ce * w_b).mean()
                    if mode == "ce9to3_pair":
                        p9 = F.softmax(logits.float(), dim=-1)
                        p3 = project_9to3_torch(p9)
                        m_score = torch.log(p3[:, 0].clamp_min(1e-6)) - torch.log(p3[:, 1].clamp_min(1e-6))
                        pair_losses = []
                        for tid in torch.unique(tid_b):
                            mask_t = tid_b == tid
                            if mask_t.sum() < 2:
                                continue
                            pos_idx = torch.where(mask_t & (y3_b == 0))[0]
                            neg_idx = torch.where(mask_t & (y3_b == 1))[0]
                            if len(pos_idx) > 0 and len(neg_idx) > 0:
                                diff = m_score[pos_idx].unsqueeze(1) - m_score[neg_idx].unsqueeze(0)
                                pair_losses.append(F.relu(margin - diff).mean())
                        if pair_losses:
                            loss = loss + pair_weight * torch.stack(pair_losses).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

    model.eval()
    probs_out = []
    with torch.no_grad():
        for batch in dl_va:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            token_type_ids = batch["token_type_ids"].to(device, non_blocking=True) if "token_type_ids" in batch else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids, attention_mask, token_type_ids)
                p = F.softmax(logits.float(), dim=-1)
            probs_out.append(p.cpu().numpy())

    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    return np.concatenate(probs_out, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=list(ARM_CONFIGS.keys()), required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--pair_weight", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ARM_CONFIGS[args.arm]
    lr = args.lr if args.lr is not None else cfg["default_lr"]
    out_dir = ROOT / "outputs" / "subq_alignment"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_raw, dev_raw, _ = nd.load_datasets(ROOT / "data")
    train = nd.annotate_turns(train_raw, labeled=True)
    dev = nd.annotate_turns(dev_raw, labeled=True)
    folds = nd.load_folds(ROOT / "outputs" / "handoff" / "folds_url_5fold.csv")

    ans_col = "interview_answer"
    if cfg["use_ev"]:
        ev_tr = pd.read_csv(out_dir / "semantic_evidence_train.csv")
        ev_dv = pd.read_csv(out_dir / "semantic_evidence_dev.csv")
        train["evidence_answer"] = ev_tr["evidence_answer"].fillna(train["interview_answer"])
        dev["evidence_answer"] = ev_dv["evidence_answer"].fillna(dev["interview_answer"])
        ans_col = "evidence_answer"

    print(f"[{args.arm}] Loading {cfg['model']} (mode={cfg['mode']}, ans_col={ans_col}, lr={lr}) on {device}", flush=True)
    try:
        use_fast = "deberta" not in cfg["model"].lower()
        tokenizer = AutoTokenizer.from_pretrained(cfg["model"], use_fast=use_fast)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model"])

    train_enc = tokenize_split(train, tokenizer, ans_col=ans_col, max_length=512)
    dev_enc = tokenize_split(dev, tokenizer, ans_col=ans_col, max_length=512)

    y3_tr = np.array([LABELS.index(s) for s in train["clarity_label"]], dtype=np.int64)
    y9_tr = np.array([EVASION_LABELS.index(s) for s in train["evasion_label"]], dtype=np.int64)
    y3_dv = np.array([LABELS.index(s) for s in dev["clarity_label"]], dtype=np.int64)
    turn_ids_tr = pd.factorize(train["turn_key"], sort=False)[0]

    num_raw = 3 if cfg["mode"] == "ce3" else 9
    oof_raw = np.zeros((len(train), num_raw), dtype=np.float64)

    t0 = time.monotonic()
    for fd in range(1, 6):
        f0 = time.monotonic()
        tr_idx = np.where(folds != fd)[0]
        va_idx = np.where(folds == fd)[0]
        preds = train_and_predict(
            model_name=cfg["model"],
            mode=cfg["mode"],
            train_enc=[train_enc[i] for i in tr_idx],
            y3_tr=y3_tr[tr_idx],
            y9_tr=y9_tr[tr_idx],
            turn_ids_tr=turn_ids_tr[tr_idx],
            val_enc=[train_enc[i] for i in va_idx],
            pad_id=tokenizer.pad_token_id,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=lr,
            pair_weight=args.pair_weight,
            margin=args.margin,
            seed=args.seed + fd,
        )
        oof_raw[va_idx] = preds
        p3_f = preds if num_raw == 3 else project_9to3_np(preds)
        f1_f = macro_f1_np(y3_tr[va_idx], p3_f.argmax(1))
        print(f"  [{args.arm}] Fold {fd} F1={f1_f:.4f} ({time.monotonic() - f0:.1f}s)", flush=True)

    # Full train -> Dev
    f0 = time.monotonic()
    dev_raw_p = train_and_predict(
        model_name=cfg["model"],
        mode=cfg["mode"],
        train_enc=train_enc,
        y3_tr=y3_tr,
        y9_tr=y9_tr,
        turn_ids_tr=turn_ids_tr,
        val_enc=dev_enc,
        pad_id=tokenizer.pad_token_id,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=lr,
        pair_weight=args.pair_weight,
        margin=args.margin,
        seed=args.seed,
    )
    print(f"  [{args.arm}] Full->Dev done ({time.monotonic() - f0:.1f}s)", flush=True)

    oof_p3 = oof_raw if num_raw == 3 else project_9to3_np(oof_raw)
    dev_p3 = dev_raw_p if num_raw == 3 else project_9to3_np(dev_raw_p)

    oof_res = nd.score_predictions(train, np.array(LABELS)[oof_p3.argmax(1)])
    dev_res = nd.score_predictions(dev, np.array(LABELS)[dev_p3.argmax(1)])
    w_tr, tot_tr, r_tr = two_q_ranking_acc(train, oof_p3)
    w_dv, tot_dv, r_dv = two_q_ranking_acc(dev, dev_p3)

    print(
        f"=== [{args.arm}] ({time.monotonic() - t0:.1f}s) ===\n"
        f"  OOF F1={oof_res['macro_f1']:.4f} | mixed={oof_res['turns']['strict_mixed']['exact_turns']}/416 | "
        f"div={oof_res['turns']['strict_same']['varied_turns']}/480 | 2Q-Rank={w_tr}/{tot_tr} ({100*r_tr:.1f}%)\n"
        f"  Dev F1={dev_res['macro_f1']:.4f} | mixed={dev_res['turns']['strict_mixed']['exact_turns']}/37 | "
        f"div={dev_res['turns']['strict_same']['varied_turns']}/49 | 2Q-Rank={w_dv}/{tot_dv} ({100*r_dv:.1f}%)",
        flush=True,
    )

    save_dict = {"oof_probs": oof_p3, "dev_probs": dev_p3}
    if num_raw == 9:
        save_dict["oof_probs9"] = oof_raw
        save_dict["dev_probs9"] = dev_raw_p
    np.savez(out_dir / f"neural_{args.arm}.npz", **save_dict)


if __name__ == "__main__":
    main()
