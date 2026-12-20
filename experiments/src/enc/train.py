"""D05 D0: DeBERTa-v3-large with the SG-UniBuc recipe (sliding window 512/256, chunk max-pool, clarity+evasion heads).

Differences from src/sgunibuc/train_kfold.py (everything else is imported from it unchanged):
- backbone: model/pretrained/deberta-v3-large (copied from the shared hub; never written back there)
- per-fold seeding (torch.manual_seed(42+fold) before building the model) so folds can run in separate processes
- early stopping is not allowed before epoch --min_epochs (8), so the pre-registered fixed-epoch E=8 view exists
- every epoch's val probabilities are saved (fixed-epoch analysis, D05)
- per-fold outputs; the OOF/dev/eval files are assembled once all folds exist
- P5_cpoe: --backbone roberta runs the original SG model class (roberta-large) through this same loop, --seed sets the
  per-fold seed base, and dev/eval probabilities are also saved at every epoch (epoch_dev_c / epoch_eval_c)

CUDA_VISIBLE_DEVICES=0 python -m src.enc.train --folds_to_run 1 [--limit 64 --epochs 1 --tag _smoke]
"""
import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / "model/hf"))
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, TrainerCallback, TrainingArguments
from transformers.models.deberta_v2.modeling_deberta_v2 import DebertaV2Model, DebertaV2PreTrainedModel

import src.sgunibuc.train_kfold as sg

BACKBONE = str(ROOT / "model/pretrained/deberta-v3-large")
FOLDS = ROOT / "repo/outputs/handoff/folds_url_5fold.csv"
FOLDS_SHA = "8fe78e5049fe622be2e0ff7882d1bd36518db5041a440d7ed80a8d4245099f8d"
ROBERTA_TOK = sg.tokenizer  # sg loads roberta-large's tokenizer at import
DEBERTA_TOK = AutoTokenizer.from_pretrained(BACKBONE)


class DebertaMaxPool(DebertaV2PreTrainedModel):
    """Same head/pooling as sg.MultiHeadHierarchicalMaxPooling, DeBERTa encoder."""

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier_clarity = nn.Linear(config.hidden_size, 3)
        self.classifier_evasion = nn.Linear(config.hidden_size, 9)
        self.num_clarity_labels, self.num_evasion_labels = 3, 9
        self.post_init()

    create_chunks_batched = sg.MultiHeadHierarchicalMaxPooling.create_chunks_batched

    def forward(self, input_ids=None, attention_mask=None, clarity_labels=None, evasion_labels=None, **_):
        ids, mask, owner = self.create_chunks_batched(input_ids, attention_mask, max_length=512, stride=256)
        cls = self.deberta(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state[:, 0, :]
        pooled = torch.stack([cls[owner == i].max(0)[0] for i in range(input_ids.shape[0])])
        pooled = self.dropout(pooled)
        lc, le = self.classifier_clarity(pooled), self.classifier_evasion(pooled)
        loss = None
        if clarity_labels is not None and evasion_labels is not None:
            ce = nn.CrossEntropyLoss(ignore_index=-100)
            loss = ce(lc, clarity_labels) + ce(le, evasion_labels)
        return sg.MultiHeadClassifierOutput(loss=loss, logits_clarity=lc, logits_evasion=le)


class MinEpochEarlyStopping(sg.EarlyStoppingCallback):
    def __init__(self, min_epochs, **kw):
        super().__init__(**kw)
        self.min_epochs = min_epochs

    def on_evaluate(self, args, state, control, metrics, **kw):
        super().on_evaluate(args, state, control, metrics, **kw)
        if state.epoch is not None and state.epoch < self.min_epochs - 1e-6:
            control.should_training_stop = False


class EpochPredict(TrainerCallback):
    """After every evaluation, also predict dev/eval so fixed-epoch protocols exist for them (P5_cpoe)."""

    def __init__(self, sets):
        self.sets, self.trainer, self.out = sets, None, []

    def on_evaluate(self, args, state, control, **kw):
        t = self.trainer
        cm, t.compute_metrics = t.compute_metrics, None  # keep the val-metrics recorder untouched
        self.out.append([sg.softmax_np(t.predict(ds).predictions[0]) for ds in self.sets])
        t.compute_metrics = cm


def load_data(limit):
    tr = pd.read_parquet(ROOT / "data/raw/train.parquet")
    ev = pd.read_csv(ROOT / "third_party/CSE-UOI/files/clarity_task_evaluation_dataset.csv")
    ev["interview_answer"] = ev["interview_answer"].str.replace("\r\n", " ").str.replace(sg.SPEAKER_PREFIX_RE, "", n=1, regex=True)
    dev = pd.read_parquet(ROOT / "data/raw/test.parquet")
    if limit:
        tr, ev, dev = tr.head(limit), ev.head(limit), dev.head(limit)
    tok = lambda df, fn: Dataset.from_pandas(df, preserve_index=False).map(fn, batched=True, remove_columns=list(df.columns))
    return tr, tok(tr, sg.tokenize_function_train), tok(dev, sg.tokenize_function_official_test), tok(ev, sg.tokenize_function_official_test)


def assemble(run_dir, n_train, n_folds, name):
    files = [run_dir / f"fold{k}.npz" for k in range(1, n_folds + 1)]
    if not all(f.exists() for f in files):
        print("not all folds present; skip assembly")
        return
    oof_c, oof_e = np.full((n_train, 3), np.nan), np.full((n_train, 9), np.nan)
    dev_c, dev_e, ev_c, ev_e = [], [], [], []
    for f in files:
        z = np.load(f)
        oof_c[z["val_idx"]], oof_e[z["val_idx"]] = z["val_c"], z["val_e"]
        dev_c.append(z["dev_c"]), dev_e.append(z["dev_e"]), ev_c.append(z["eval_c"]), ev_e.append(z["eval_e"])
    assert not np.isnan(oof_c).any()
    uid = lambda p, n: [f"{p}_{i:04d}" for i in range(n)]
    for task, oof, dv, ev, labels in [("task1", oof_c, dev_c, ev_c, sg.clarity_labels),
                                      ("task2", oof_e, dev_e, ev_e, sg.evasion_classes)]:
        d = ROOT / "runs" / f"{name}_{task}_kfold"
        d.mkdir(parents=True, exist_ok=True)
        order = [sg.clarity_label2id[l] for l in labels] if task == "task1" else list(range(9))
        for split, probs, pre in [("val", oof, "train"), ("test", np.mean(dv, 0), "test"), ("eval", np.mean(ev, 0), "eval")]:
            df = pd.DataFrame(probs[:, order], columns=labels)
            df.insert(0, "uid", uid(pre, len(probs)))
            df.to_parquet(d / f"probs_{split}.parquet", index=False)
    print(f"assembled -> runs/{name}_task1_kfold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds_to_run", default="1,2,3,4,5")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--min_epochs", type=int, default=8)
    ap.add_argument("--name", default="", help="run name; reuse the same name to add folds to an existing run")
    ap.add_argument("--backbone", choices=["deberta", "roberta"], default="deberta")
    ap.add_argument("--seed", type=int, default=42, help="per-fold seed = seed + fold")
    a = ap.parse_args()
    tokenizer = DEBERTA_TOK if a.backbone == "deberta" else ROBERTA_TOK
    sg.tokenizer = tokenizer  # sg's tokenize functions read this module global
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "").strip().isdigit(), "set CUDA_VISIBLE_DEVICES to exactly one GPU id"
    import hashlib
    assert hashlib.sha256(open(FOLDS, "rb").read()).hexdigest() == FOLDS_SHA, "fold file changed"

    name = a.name or f"{time.strftime('%Y%m%d')}_enc_d0"
    run_dir, ckpt_dir = ROOT / "runs" / name, ROOT / "model/checkpoints/enc" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    tr, tr_tok, dev_tok, ev_tok = load_data(a.limit)
    fl = pd.read_csv(FOLDS).sort_values("row_idx")
    assert (fl.row_idx.values == np.arange(len(fl))).all()
    fl = fl.fold.values[: len(tr)]
    n_folds = len(set(fl))

    for fold in [int(x) for x in a.folds_to_run.split(",")]:
        tr_idx, val_idx = np.where(fl != fold)[0], np.where(fl == fold)[0]
        print(f"\nFold {fold}: train {len(tr_idx)} val {len(val_idx)}", flush=True)
        assert len(val_idx) > 0, f"fold {fold} has no rows (with --limit, pick a fold present in the first rows)"
        torch.manual_seed(a.seed + fold)
        np.random.seed(a.seed + fold)
        if a.backbone == "deberta":
            model = DebertaMaxPool(AutoConfig.from_pretrained(BACKBONE))
            base = AutoModel.from_pretrained(BACKBONE)
            model.deberta.load_state_dict(base.state_dict())
        else:
            model = sg.MultiHeadHierarchicalMaxPooling(AutoConfig.from_pretrained(sg.MODEL_NAME))
            base = AutoModel.from_pretrained(sg.MODEL_NAME)
            model.roberta.load_state_dict(base.state_dict())
        del base

        epoch_probs = []  # clarity/evasion probs of every epoch-end evaluation on the val fold

        def metrics(ep):
            lc, le = ep.predictions
            epoch_probs.append((sg.softmax_np(lc), sg.softmax_np(le)))
            return sg.compute_metrics(ep)

        args = TrainingArguments(
            output_dir=str(ckpt_dir / f"fold{fold}"), learning_rate=1e-5, per_device_train_batch_size=8,
            per_device_eval_batch_size=8, num_train_epochs=a.epochs, warmup_steps=0.1, weight_decay=0.01,
            max_grad_norm=1.0, gradient_checkpointing=True, bf16=True, bf16_full_eval=True, optim="adamw_torch",
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, save_only_model=True,
            load_best_model_at_end=True, metric_for_best_model="f1_combined", greater_is_better=True,
            logging_steps=50, seed=a.seed + fold, report_to="none")
        ep_pred = EpochPredict([dev_tok, ev_tok])
        trainer = sg.MultiHeadTrainer(
            model=model, args=args, train_dataset=tr_tok.select(tr_idx), eval_dataset=tr_tok.select(val_idx),
            data_collator=sg.HierarchicalMultiHeadDataCollator(tokenizer=tokenizer), compute_metrics=metrics,
            callbacks=[MinEpochEarlyStopping(a.min_epochs, patience=3, metric_name="eval_f1_combined"), ep_pred])
        ep_pred.trainer = trainer
        t0 = time.time()
        trainer.train()
        train_sec = time.time() - t0
        n_ep = len(epoch_probs)
        trainer.compute_metrics = sg.compute_metrics  # stop recording
        trainer.remove_callback(ep_pred)
        res = trainer.evaluate()
        vc, ve = map(sg.softmax_np, trainer.predict(tr_tok.select(val_idx)).predictions)
        dc, de = map(sg.softmax_np, trainer.predict(dev_tok).predictions)
        ec, ee = map(sg.softmax_np, trainer.predict(ev_tok).predictions)
        assert len(ep_pred.out) == n_ep, (len(ep_pred.out), n_ep)
        np.savez(run_dir / f"fold{fold}.npz", val_idx=val_idx, val_c=vc, val_e=ve, dev_c=dc, dev_e=de, eval_c=ec, eval_e=ee,
                 epoch_c=np.stack([p[0] for p in epoch_probs[:n_ep]]), epoch_e=np.stack([p[1] for p in epoch_probs[:n_ep]]),
                 epoch_dev_c=np.stack([o[0] for o in ep_pred.out[:n_ep]]), epoch_eval_c=np.stack([o[1] for o in ep_pred.out[:n_ep]]))
        json.dump(trainer.state.log_history, open(run_dir / f"log_history_fold{fold}.json", "w"), indent=1)
        pred = vc.argmax(1)
        info = dict(fold=fold, backbone=a.backbone, seed=a.seed + fold, epochs_run=n_ep, train_hours=train_sec / 3600, val_f1_clarity=res["eval_f1_clarity"],
                    val_f1_combined=res["eval_f1_combined"], pred_share=np.bincount(pred, minlength=3).tolist())
        json.dump(info, open(run_dir / f"fold{fold}_info.json", "w"), indent=1)
        print(f"Fold {fold} done: {json.dumps(info)}", flush=True)
        del model, trainer
        torch.cuda.empty_cache()

    assemble(run_dir, len(tr), n_folds, name)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
