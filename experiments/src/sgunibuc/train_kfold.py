"""Port of SG-UniBuc's official notebook (notebooks/final/train_roberta_maxpool_multihead_kfold.ipynb).

Reference copy of the original code: third_party/sg_unibuc/final_notebook_code.py
Logic is kept as-is; every change is marked `# MODIFIED: <reason>`.

Usage: CUDA_VISIBLE_DEVICES=1 python -m src.sgunibuc.train_kfold [--limit 64 --epochs 1 --max_folds 1 --tag _smoke]
"""
import argparse  # MODIFIED: CLI for smoke test / output naming
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # MODIFIED: project paths
os.environ.setdefault("HF_HOME", str(ROOT / "model/hf"))  # MODIFIED: models live in project model/

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModel,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from transformers.models.roberta.modeling_roberta import RobertaPreTrainedModel, RobertaModel
from dataclasses import dataclass
from typing import Optional, Tuple, Any, Dict, List
import warnings
warnings.filterwarnings('ignore')

# ===== cell 1 =====
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ===== cell 2 =====
MODEL_NAME = "roberta-large"
MAX_LENGTH = 512
N_FOLDS = 7

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

clarity_label2id = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2}
clarity_id2label = {v: k for k, v in clarity_label2id.items()}
clarity_labels = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]

evasion_classes = [
    'Declining to answer', 'Dodging', 'General', 'Explicit',
    'Claims ignorance', 'Clarification', 'Implicit',
    'Partial/half-answer', 'Deflection'
]
evasion_label2id = {label: idx for idx, label in enumerate(evasion_classes)}
evasion_id2label = {v: k for k, v in evasion_label2id.items()}


# ===== cell 4 =====
def tokenize_function_train(examples):
    inputs = [
        f"Question: {q}\nAnswer: {a}"
        for q, a in zip(examples["question"], examples["interview_answer"])
    ]
    tokenized = tokenizer(
        inputs,
        truncation=False,
        padding=False,
        max_length=None,
    )
    tokenized["clarity_labels"] = [clarity_label2id[l] for l in examples["clarity_label"]]
    tokenized["evasion_labels"] = [evasion_label2id[l] for l in examples["evasion_label"]]
    return tokenized


def tokenize_function_official_test(examples):
    inputs = [
        f"Question: {q}\nAnswer: {a}"
        for q, a in zip(examples["question"], examples["interview_answer"])
    ]
    tokenized = tokenizer(
        inputs,
        truncation=False,
        padding=False,
        max_length=None,
    )
    tokenized["clarity_labels"] = [-100] * len(examples["question"])
    tokenized["evasion_labels"] = [-100] * len(examples["question"])
    return tokenized


# ===== cell 5 =====
@dataclass
class HierarchicalMultiHeadDataCollator:
    tokenizer: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        clarity_labels = torch.tensor(
            [f.pop("clarity_labels") for f in features],
            dtype=torch.long
        )
        evasion_labels = torch.tensor(
            [f.pop("evasion_labels") for f in features],
            dtype=torch.long
        )
        batch = self.tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt"
        )
        batch["clarity_labels"] = clarity_labels
        batch["evasion_labels"] = evasion_labels
        return batch


data_collator = HierarchicalMultiHeadDataCollator(tokenizer=tokenizer)


# ===== cell 6 =====
@dataclass
class MultiHeadClassifierOutput:
    loss: Optional[torch.FloatTensor] = None
    logits_clarity: torch.FloatTensor = None
    logits_evasion: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None


class MultiHeadHierarchicalMaxPooling(RobertaPreTrainedModel):

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        return False

    def __init__(self, config):
        super().__init__(config)
        self.num_clarity_labels = 3
        self.num_evasion_labels = 9
        self.config = config

        self.roberta = RobertaModel(config)

        classifier_dropout = (
            config.classifier_dropout
            if hasattr(config, 'classifier_dropout') and config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)

        self.classifier_clarity = nn.Linear(config.hidden_size, self.num_clarity_labels)
        self.classifier_evasion = nn.Linear(config.hidden_size, self.num_evasion_labels)

        self.post_init()

    def create_chunks_batched(self, input_ids, attention_mask, max_length=512, stride=256):
        batch_size, seq_len = input_ids.shape

        all_chunk_ids = []
        all_chunk_masks = []
        chunk_to_sample = []

        for sample_idx in range(batch_size):
            sample_input_ids = input_ids[sample_idx]
            sample_attention_mask = attention_mask[sample_idx]

            actual_length = sample_attention_mask.sum().item()

            if actual_length <= max_length:
                chunk_ids = sample_input_ids[:max_length]
                chunk_mask = sample_attention_mask[:max_length]

                if len(chunk_ids) < max_length:
                    padding_length = max_length - len(chunk_ids)
                    chunk_ids = torch.cat([
                        chunk_ids,
                        torch.zeros(padding_length, dtype=torch.long, device=input_ids.device)
                    ])
                    chunk_mask = torch.cat([
                        chunk_mask,
                        torch.zeros(padding_length, dtype=torch.long, device=attention_mask.device)
                    ])

                all_chunk_ids.append(chunk_ids)
                all_chunk_masks.append(chunk_mask)
                chunk_to_sample.append(sample_idx)
            else:
                start = 0
                while start < actual_length:
                    end = min(start + max_length, actual_length)

                    chunk_ids = sample_input_ids[start:end]
                    chunk_mask = sample_attention_mask[start:end]

                    if len(chunk_ids) < max_length:
                        padding_length = max_length - len(chunk_ids)
                        chunk_ids = torch.cat([
                            chunk_ids,
                            torch.zeros(padding_length, dtype=torch.long, device=input_ids.device)
                        ])
                        chunk_mask = torch.cat([
                            chunk_mask,
                            torch.zeros(padding_length, dtype=torch.long, device=attention_mask.device)
                        ])

                    all_chunk_ids.append(chunk_ids)
                    all_chunk_masks.append(chunk_mask)
                    chunk_to_sample.append(sample_idx)

                    start += stride
                    if end >= actual_length:
                        break

        all_chunk_ids = torch.stack(all_chunk_ids, dim=0)
        all_chunk_masks = torch.stack(all_chunk_masks, dim=0)
        chunk_to_sample = torch.tensor(chunk_to_sample, dtype=torch.long, device=input_ids.device)

        return all_chunk_ids, all_chunk_masks, chunk_to_sample

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        clarity_labels=None,
        evasion_labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ) -> MultiHeadClassifierOutput:

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        batch_size = input_ids.shape[0]

        all_chunk_ids, all_chunk_masks, chunk_to_sample = self.create_chunks_batched(
            input_ids, attention_mask, max_length=512, stride=256
        )

        outputs = self.roberta(
            input_ids=all_chunk_ids,
            attention_mask=all_chunk_masks,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        all_cls_embeddings = outputs.last_hidden_state[:, 0, :]
        batch_embeddings = []
        for sample_idx in range(batch_size):
            sample_mask = chunk_to_sample == sample_idx
            sample_chunk_embeddings = all_cls_embeddings[sample_mask]

            pooled_embedding = torch.max(sample_chunk_embeddings, dim=0)[0]
            batch_embeddings.append(pooled_embedding)

        pooled_output = torch.stack(batch_embeddings, dim=0)
        pooled_output = self.dropout(pooled_output)

        logits_clarity = self.classifier_clarity(pooled_output)
        logits_evasion = self.classifier_evasion(pooled_output)

        loss = None
        if clarity_labels is not None and evasion_labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss_clarity = loss_fct(logits_clarity.view(-1, self.num_clarity_labels), clarity_labels.view(-1))
            loss_evasion = loss_fct(logits_evasion.view(-1, self.num_evasion_labels), evasion_labels.view(-1))
            loss = loss_clarity + loss_evasion

        return MultiHeadClassifierOutput(
            loss=loss,
            logits_clarity=logits_clarity,
            logits_evasion=logits_evasion,
            hidden_states=None,
            attentions=None,
        )


# ===== cell 7 =====
def compute_metrics(eval_pred):
    predictions = eval_pred.predictions
    labels = eval_pred.label_ids

    if isinstance(predictions, tuple):
        logits_clarity, logits_evasion = predictions
        if hasattr(logits_clarity, 'cpu'):
            logits_clarity = logits_clarity.cpu().numpy()
        if hasattr(logits_evasion, 'cpu'):
            logits_evasion = logits_evasion.cpu().numpy()
    else:
        logits_clarity = predictions[:, :3]
        logits_evasion = predictions[:, 3:]
    preds_clarity = np.argmax(logits_clarity, axis=-1)
    preds_evasion = np.argmax(logits_evasion, axis=-1)
    if isinstance(labels, tuple):
        labels_clarity, labels_evasion = labels
        if hasattr(labels_clarity, 'cpu'):
            labels_clarity = labels_clarity.cpu().numpy()
        if hasattr(labels_evasion, 'cpu'):
            labels_evasion = labels_evasion.cpu().numpy()
    else:
        labels_clarity = labels[:, 0] if labels.ndim > 1 else labels
        labels_evasion = labels[:, 1] if labels.ndim > 1 else labels

    valid_evasion_mask = labels_evasion != -100

    accuracy_clarity = accuracy_score(labels_clarity, preds_clarity)
    f1_clarity = f1_score(labels_clarity, preds_clarity, average='macro')

    if valid_evasion_mask.sum() > 0:
        accuracy_evasion = accuracy_score(labels_evasion[valid_evasion_mask], preds_evasion[valid_evasion_mask])
        f1_evasion = f1_score(labels_evasion[valid_evasion_mask], preds_evasion[valid_evasion_mask], average='macro')
    else:
        accuracy_evasion = 0.0
        f1_evasion = 0.0

    return {
        'accuracy_clarity': accuracy_clarity,
        'f1_clarity': f1_clarity,
        'accuracy_evasion': accuracy_evasion,
        'f1_evasion': f1_evasion,
        'f1_combined': (f1_clarity + f1_evasion) / 2,
    }


# ===== cell 8 =====
class MultiHeadTrainer(Trainer):

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        clarity_labels = inputs.get('clarity_labels')
        evasion_labels = inputs.get('evasion_labels')

        with torch.no_grad():
            outputs = model(**inputs)
            loss = outputs.loss
            logits_clarity = outputs.logits_clarity
            logits_evasion = outputs.logits_evasion

        if prediction_loss_only:
            return (loss, None, None)

        logits = (logits_clarity.detach().float(), logits_evasion.detach().float())

        if clarity_labels is not None and evasion_labels is not None:
            labels = (clarity_labels.detach(), evasion_labels.detach())
        else:
            labels = None

        return (loss, logits, labels)


class EarlyStoppingCallback(TrainerCallback):
    def __init__(self, patience: int = 3, metric_name: str = "eval_f1_combined", greater_is_better: bool = True):
        self.patience = patience
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better
        self.best_metric = None
        self.patience_counter = 0

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        current_metric = metrics.get(self.metric_name)

        if current_metric is None:
            return

        if self.best_metric is None:
            self.best_metric = current_metric
            self.patience_counter = 0
        else:
            if self.greater_is_better:
                improved = current_metric > self.best_metric
            else:
                improved = current_metric < self.best_metric

            if improved:
                self.best_metric = current_metric
                self.patience_counter = 0
            else:
                self.patience_counter += 1

        if self.patience_counter >= self.patience:
            print(f"\nEarly stopping triggered!")
            print(f"Best {self.metric_name}: {self.best_metric:.4f}")
            control.should_training_stop = True


SPEAKER_PREFIX_RE = '^\\s*(?:THE\\s+PRESIDENT\\.|The\\s+President\\.|PRESIDENT:|President\\s+[^\\W\\d_]+(?:\\s+[^\\W\\d_]+)?\\.|Vice\\s+President(?:\\s+[^\\W\\d_]+)?\\.|Prime\\s+Minister(?:\\s+[^\\W\\d_]+)?\\.|Secretary\\s+[^\\W\\d_]+\\.|Q\\.|A\\.)\\s*'  # MODIFIED (P3): from repo outputs/handoff/column_whitelist.json


def softmax_np(x):  # MODIFIED: helper, same as torch.nn.functional.softmax(torch.tensor(x), dim=-1)
    return torch.nn.functional.softmax(torch.tensor(x), dim=-1).numpy()


def main():
    ap = argparse.ArgumentParser()  # MODIFIED: CLI
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N train rows, first N eval/test rows")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max_folds", type=int, default=N_FOLDS, help="smoke: stop after this many folds")
    ap.add_argument("--tag", default="")
    ap.add_argument("--folds", default="", help="MODIFIED: fold CSV (row_idx,fold); default = official StratifiedKFold")
    a = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "").strip().isdigit(), "set CUDA_VISIBLE_DEVICES to exactly one GPU id"  # MODIFIED: single shared GPU (multi-GPU would turn on DataParallel)

    name = f"{time.strftime('%Y%m%d')}_sgunibuc{a.tag}"
    run_dir = ROOT / "runs" / name
    ckpt_dir = ROOT / "model/checkpoints/sgunibuc" / name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ===== cell 3 =====
    # MODIFIED: read the same HF parquet from disk instead of load_dataset("ailsntua/QEvasion")
    train_full_df = pd.read_parquet(ROOT / "data/raw/train.parquet")
    # MODIFIED: same file as their official_test_dataset/clarity_task_evaluation_dataset.csv (git blob 4c9b85bc)
    official_test_df = pd.read_csv(ROOT / "third_party/CSE-UOI/files/clarity_task_evaluation_dataset.csv")
    if a.folds:  # MODIFIED (P3): strip eval speaker prefix (team EDA whitelist; train/dev have none)
        official_test_df["interview_answer"] = official_test_df["interview_answer"].str.replace("\r\n", " ").str.replace(SPEAKER_PREFIX_RE, "", n=1, regex=True)
    # MODIFIED: also predict the HF test split (their "dev"), not done in the notebook
    hf_test_df = pd.read_parquet(ROOT / "data/raw/test.parquet")
    if a.limit:
        train_full_df = train_full_df.head(a.limit)
        official_test_df, hf_test_df = official_test_df.head(a.limit), hf_test_df.head(a.limit)
    print(f"Train size: {len(train_full_df)} | eval {len(official_test_df)} | hf test {len(hf_test_df)}")

    # ===== cell 4 (dataset building) =====
    train_full_dataset = Dataset.from_pandas(train_full_df, preserve_index=False)
    train_tokenized_full = train_full_dataset.map(
        tokenize_function_train, batched=True, remove_columns=train_full_dataset.column_names)
    official_test_dataset = Dataset.from_pandas(official_test_df, preserve_index=False)
    official_test_tokenized = official_test_dataset.map(
        tokenize_function_official_test, batched=True, remove_columns=official_test_dataset.column_names)
    hf_test_dataset = Dataset.from_pandas(hf_test_df, preserve_index=False)  # MODIFIED: HF test
    hf_test_tokenized = hf_test_dataset.map(
        tokenize_function_official_test, batched=True, remove_columns=hf_test_dataset.column_names)

    # ===== cell 9 =====
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_test_probs_clarity, fold_test_probs_evasion = [], []
    fold_hf_probs_clarity, fold_hf_probs_evasion = [], []  # MODIFIED: HF test
    fold_oof_probs_clarity, fold_oof_probs_evasion, fold_oof_indices = [], [], []
    fold_metrics = []

    splits = list(skf.split(train_full_df, train_full_df['clarity_label']))
    if a.folds:  # MODIFIED (P3): team URL-grouped folds instead of StratifiedKFold
        fl = pd.read_csv(a.folds).sort_values("row_idx")
        assert (fl.row_idx.values == np.arange(len(fl))).all()
        fl = fl.fold.values[:len(train_full_df)]
        splits = [(np.where(fl != k)[0], np.where(fl == k)[0]) for k in sorted(set(fl))]
    for fold, (train_idx, val_idx) in enumerate(splits, 1):
        if fold > a.max_folds:  # MODIFIED: smoke test
            break
        print(f"\nFold {fold}/{N_FOLDS}\n{'='*30}", flush=True)
        train_dataset = train_tokenized_full.select(train_idx)
        val_dataset = train_tokenized_full.select(val_idx)
        print(f"Train samples: {len(train_dataset)}\nVal samples: {len(val_dataset)}", flush=True)

        config = AutoConfig.from_pretrained(MODEL_NAME)
        model = MultiHeadHierarchicalMaxPooling(config)
        base_model = AutoModel.from_pretrained(MODEL_NAME)
        model.roberta.load_state_dict(base_model.state_dict())
        del base_model

        training_args = TrainingArguments(
            output_dir=str(ckpt_dir / f"fold{fold}"),  # MODIFIED: checkpoints under model/
            learning_rate=1e-5,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            num_train_epochs=a.epochs,  # MODIFIED: CLI (default 15 as in notebook)
            warmup_steps=0.1,  # MODIFIED: transformers 5.x removed warmup_ratio; a float < 1 is the same ratio (ceil(steps*0.1))
            weight_decay=0.01,
            max_grad_norm=1.0,
            gradient_checkpointing=True,
            bf16=True,
            bf16_full_eval=True,
            optim="adamw_torch",
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            save_only_model=True,  # MODIFIED: skip optimizer state to save disk; no effect on training
            load_best_model_at_end=True,
            metric_for_best_model="f1_combined",
            greater_is_better=True,
            logging_steps=50,
            seed=SEED + fold,
            report_to="none",
        )
        trainer = MultiHeadTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(patience=3, metric_name="eval_f1_combined")],
        )
        trainer.train()

        val_results = trainer.evaluate()
        fold_metrics.append({
            'fold': fold,
            'val_accuracy_clarity': val_results['eval_accuracy_clarity'],
            'val_f1_clarity': val_results['eval_f1_clarity'],
            'val_accuracy_evasion': val_results['eval_accuracy_evasion'],
            'val_f1_evasion': val_results['eval_f1_evasion'],
            'val_f1_combined': val_results['eval_f1_combined'],
        })
        print(f"Fold {fold} Results: {json.dumps(fold_metrics[-1])}", flush=True)
        # MODIFIED: per-epoch log history saved for inspection
        json.dump(trainer.state.log_history, open(run_dir / f"log_history_fold{fold}.json", "w"), indent=1)

        oof_output = trainer.predict(val_dataset)
        lc, le = oof_output.predictions
        fold_oof_probs_clarity.append(softmax_np(lc))
        fold_oof_probs_evasion.append(softmax_np(le))
        fold_oof_indices.append(val_idx)

        lc, le = trainer.predict(official_test_tokenized).predictions
        fold_test_probs_clarity.append(softmax_np(lc))
        fold_test_probs_evasion.append(softmax_np(le))

        lc, le = trainer.predict(hf_test_tokenized).predictions  # MODIFIED: HF test
        fold_hf_probs_clarity.append(softmax_np(lc))
        fold_hf_probs_evasion.append(softmax_np(le))

        # MODIFIED: best fp32 weights stay in fold{k}/checkpoint-* (save_total_limit=1 + load_best_model_at_end)
        del model, trainer
        torch.cuda.empty_cache()

    # ===== cell 10 =====
    metrics_df = pd.DataFrame(fold_metrics)
    print(metrics_df.to_string(index=False))
    metrics_df.to_csv(run_dir / "fold_metrics.csv", index=False)  # MODIFIED: save
    for k in ["val_f1_clarity", "val_f1_evasion", "val_f1_combined"]:
        print(f"{k}: {metrics_df[k].mean():.4f} ± {metrics_df[k].std():.4f}")

    # ===== cell 11 / 13 ===== MODIFIED: save probabilities in the layout src/aiums/evaluate.py reads
    uid = lambda prefix, n: [f"{prefix}_{i:04d}" for i in range(n)]
    oof_c = np.full((len(train_full_df), 3), np.nan)
    oof_e = np.full((len(train_full_df), 9), np.nan)
    for pc, pe, idxs in zip(fold_oof_probs_clarity, fold_oof_probs_evasion, fold_oof_indices):
        oof_c[idxs], oof_e[idxs] = pc, pe
    done = ~np.isnan(oof_c[:, 0])
    for task, oof, ev, hf, labels in [
        ("task1", oof_c, fold_test_probs_clarity, fold_hf_probs_clarity, clarity_labels),
        ("task2", oof_e, fold_test_probs_evasion, fold_hf_probs_evasion, evasion_classes),
    ]:
        d = ROOT / "runs" / f"{name}_{task}_kfold"
        d.mkdir(parents=True, exist_ok=True)
        order = [clarity_label2id[l] for l in labels] if task == "task1" else list(range(9))
        for split, probs, n_prefix in [("val", oof[done], None), ("eval", np.mean(ev, 0), "eval"),
                                       ("test", np.mean(hf, 0), "test")]:
            ids = list(np.array(uid("train", len(train_full_df)))[done]) if split == "val" else uid(n_prefix, len(probs))
            df = pd.DataFrame(probs[:, order], columns=labels)
            df.insert(0, "uid", ids)
            df.to_parquet(d / f"probs_{split}.parquet", index=False)
    print(f"done. run={run_dir} ckpt={ckpt_dir}")


if __name__ == "__main__":
    main()
