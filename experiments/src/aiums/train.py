"""Train one AI@UMS model (one task, one seed) and save per-example probabilities.

Usage: CUDA_VISIBLE_DEVICES=0 python -m src.aiums.train --config configs/aiums_task1.yaml --seed 42 [--limit 100 --epochs 1]
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / "model/hf"))

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from src.aiums.core import LABELS, SPECIAL, Classifier, focal_ls_loss, make_windows, qa_text

P = ROOT / "data/processed"


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def encode(df, tok, cfg):
    """Return flat window arrays + the example index of each window."""
    ids = tok([qa_text(q, a) for q, a in zip(df[cfg["question_field"]], df.interview_answer)],
              add_special_tokens=False)["input_ids"]
    wins, owner = [], []
    for i, x in enumerate(ids):
        w = make_windows(x, tok, cfg["window"], cfg["stride"], cfg["max_len"])
        wins += w; owner += [i] * len(w)
    wins = torch.tensor(wins)
    return wins, (wins != tok.pad_token_id).long(), np.array(owner), np.array([len(x) for x in ids])


@torch.no_grad()
def predict_probs(model, wins, mask, owner, n, dev, bs=32):
    model.eval()
    probs = []
    for i in range(0, len(wins), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(wins[i:i + bs].to(dev), mask[i:i + bs].to(dev))
        probs.append(torch.softmax(lg.float(), -1).cpu())
    probs = torch.cat(probs).numpy()
    out = np.zeros((n, probs.shape[1]))
    np.add.at(out, owner, probs)
    return out / np.bincount(owner, minlength=n)[:, None]  # mean over windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use first N train/val rows")
    ap.add_argument("--epochs", type=int, default=0, help="override config epochs")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.epochs: cfg["epochs"] = a.epochs
    labels = LABELS[cfg["task"]]
    name = f"{time.strftime('%Y%m%d')}_aiums_{cfg['task']}_s{a.seed}{a.tag}"
    run, ckpt = ROOT / "runs" / name, ROOT / "model/checkpoints" / name
    run.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, run / "config.yaml")
    log = open(run / "log.txt", "a")
    def say(*m):
        s = " ".join(map(str, m)); print(s, flush=True); log.write(s + "\n"); log.flush()
    say("args", vars(a), "cfg", cfg)

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "set CUDA_VISIBLE_DEVICES to one free GPU"
    dev = "cuda"
    seed_all(a.seed)

    tr = pd.read_parquet(P / "train.parquet").merge(pd.read_csv(P / "folds.csv")[["uid", "fold"]], on="uid")
    trn, val = tr[tr.fold != cfg["val_fold"]].reset_index(drop=True), tr[tr.fold == cfg["val_fold"]].reset_index(drop=True)
    if a.limit: trn, val = trn.head(a.limit), val.head(a.limit)
    ycol = "clarity_label" if cfg["task"] == "task1" else "evasion_label"
    y_trn = trn[ycol].map(labels.index).to_numpy()
    y_val = val[ycol].map(labels.index).to_numpy()

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    tok.add_special_tokens({"additional_special_tokens": SPECIAL})
    enc = AutoModel.from_pretrained(cfg["model"], add_pooling_layer=False)
    enc.resize_token_embeddings(len(tok))
    model = Classifier(enc, len(labels), cfg["dropout"]).to(dev)

    Xw, Mw, own, ntok = encode(trn, tok, cfg)
    Vw, Vm, vown, _ = encode(val, tok, cfg)
    yw = torch.tensor(y_trn[own])
    say(f"train examples {len(trn)} windows {len(Xw)} | >510 tokens {(ntok > cfg['window']).mean():.3f} | val {len(val)} / {len(Vw)} windows")

    # shortcut: class weights from example-level counts (paper does not say examples vs windows)
    present = np.unique(y_trn)
    w = np.ones(len(labels))
    w[present] = compute_class_weight("balanced", classes=present, y=y_trn)
    cw = torch.tensor(w, dtype=torch.float, device=dev)
    say("class weights", dict(zip(labels, np.round(w, 3))))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = math.ceil(len(Xw) / (cfg["batch_size"] * cfg["grad_accum"])) * cfg["epochs"]
    sch = get_cosine_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * steps), steps)
    scaler = torch.amp.GradScaler()
    g = torch.Generator().manual_seed(a.seed)
    hist, best = [], -1
    for ep in range(cfg["epochs"]):
        model.train(); t0 = time.time(); tot = 0.0
        perm = torch.randperm(len(Xw), generator=g)
        nb = math.ceil(len(perm) / cfg["batch_size"])
        for b in range(nb):
            idx = perm[b * cfg["batch_size"]:(b + 1) * cfg["batch_size"]]
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(Xw[idx].to(dev), Mw[idx].to(dev))
            loss = focal_ls_loss(lg, yw[idx].to(dev), cw, cfg["focal_gamma"], cfg["label_smoothing"])
            scaler.scale(loss / cfg["grad_accum"]).backward()
            tot += loss.item()
            if (b + 1) % cfg["grad_accum"] == 0 or b == nb - 1:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
        pv = predict_probs(model, Vw, Vm, vown, len(val), dev)
        f1 = f1_score(y_val, pv.argmax(1), average="macro", labels=range(len(labels)))
        hist.append({"epoch": ep + 1, "loss": tot / nb, "val_macro_f1": f1, "sec": time.time() - t0})
        say(json.dumps(hist[-1]))
        best = max(best, f1)
    json.dump(hist, open(run / "history.json", "w"), indent=1)

    # main result = last epoch (A3); save checkpoint for later inspection
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt / "model.pt"); tok.save_pretrained(ckpt)
    for split in ["val", "eval", "test"]:
        df = val if split == "val" else pd.read_parquet(P / f"{split}.parquet")
        if a.limit and split != "val": df = df.head(a.limit)
        W, M, o, _ = encode(df, tok, cfg)
        pr = predict_probs(model, W, M, o, len(df), dev)
        out = pd.DataFrame(pr, columns=labels); out.insert(0, "uid", df.uid.values)
        out.to_parquet(run / f"probs_{split}.parquet", index=False)
    say(f"done. best val macro-F1 {best:.4f}, last {hist[-1]['val_macro_f1']:.4f}; run={run} ckpt={ckpt}")


if __name__ == "__main__":
    main()
