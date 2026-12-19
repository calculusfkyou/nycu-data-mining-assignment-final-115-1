"""Track 2: Question-Aware Semantic Evidence Selection using BAAI/bge-base-en-v1.5.

Computes sentence-level question-answer cosine similarity matrices per turn,
row-level & turn-level competition features (sentence collision, top-2 Jaccard,
exclusive semantic gap, sibling question similarity), and extracts `evidence_answer`
(lead sentence + top-3 highest-similarity sentences in chronological order).
Pure PyTorch + transformers (no sklearn dependency).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_utils as nd  # noqa: E402

MODEL_NAME = "BAAI/bge-base-en-v1.5"


@torch.no_grad()
def encode_texts(
    texts: list[str],
    tokenizer,
    model: AutoModel,
    device: torch.device,
    batch_size: int = 256,
    max_length: int = 256,
) -> np.ndarray:
    embs = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            cls = out.last_hidden_state[:, 0].float()
            cls = F.normalize(cls, p=2, dim=-1)
        embs.append(cls.cpu().numpy())
    return np.concatenate(embs, axis=0)


def process_split(
    split_name: str,
    df_ann: pd.DataFrame,
    tokenizer,
    model: AutoModel,
    device: torch.device,
) -> pd.DataFrame:
    t0 = time.monotonic()
    n = len(df_ann)
    turn_groups = list(df_ann.groupby("turn_key", sort=False).indices.values())

    # Collect unique sentences & questions & full answers
    turn_sents: dict[int, list[str]] = {}
    unique_texts: dict[str, int] = {}

    def reg(txt: str) -> int:
        if txt not in unique_texts:
            unique_texts[txt] = len(unique_texts)
        return unique_texts[txt]

    q_ids = [reg(str(q)) for q in df_ann["question"]]
    a_ids = [reg(str(a)) for a in df_ann["interview_answer"]]
    turn_sent_ids: list[list[int]] = []
    for grp in turn_groups:
        a_txt = str(df_ann["interview_answer"].iat[grp[0]])
        sents = nd.split_sentences(a_txt)
        if not sents:
            sents = [a_txt]
        s_ids = [reg(s) for s in sents]
        turn_sents[int(grp[0])] = sents
        turn_sent_ids.append(s_ids)

    all_texts = list(unique_texts.keys())
    print(f"[{split_name}] Encoding {len(all_texts)} unique strings on {device}...", flush=True)
    emb_table = encode_texts(all_texts, tokenizer, model, device, batch_size=256, max_length=256)

    rows: list[dict] = [{} for _ in range(n)]
    for grp, s_ids in zip(turn_groups, turn_sent_ids):
        g = np.asarray(grp, dtype=int)
        k_q = len(g)
        sents = turn_sents[int(g[0])]
        m_s = len(sents)

        q_mat = emb_table[[q_ids[i] for i in g]]  # (k_q, D)
        s_mat = emb_table[s_ids]  # (m_s, D)
        a_vec = emb_table[a_ids[int(g[0])]]  # (D,)

        sim = q_mat @ s_mat.T  # (k_q, m_s)
        full_qa_sim = q_mat @ a_vec  # (k_q,)
        q_sim = q_mat @ q_mat.T  # (k_q, k_q)

        best_idx = sim.argmax(axis=1)  # (k_q,)
        max_sim = sim.max(axis=1)  # (k_q,)
        mean_sim = sim.mean(axis=1)  # (k_q,)

        top2_mean = np.zeros(k_q, dtype=np.float64)
        for r in range(k_q):
            k2 = min(2, m_s)
            top2_mean[r] = np.sort(sim[r])[-k2:].mean()
        peak_sharpness = max_sim - mean_sim
        best_rel_pos = best_idx / max(1, m_s - 1) if m_s > 1 else np.zeros(k_q, dtype=np.float64)

        if k_q > 1:
            excl_gap = np.zeros(k_q, dtype=np.float64)
            sib_mean = np.zeros(k_q, dtype=np.float64)
            sib_min = np.zeros(k_q, dtype=np.float64)
            for r in range(k_q):
                other_mask = np.arange(k_q) != r
                other_max_per_s = sim[other_mask].max(axis=0)
                excl_gap[r] = float((sim[r] - other_max_per_s).max())
                sib_vals = q_sim[r, other_mask]
                sib_mean[r] = float(sib_vals.mean())
                sib_min[r] = float(sib_vals.min())

            # Turn-level competition & collision metrics
            top2_sets = [set(np.argsort(sim[r])[-min(2, m_s) :].tolist()) for r in range(k_q)]
            collisions = []
            jaccards = []
            for r1 in range(k_q):
                for r2 in range(r1 + 1, k_q):
                    collisions.append(float(best_idx[r1] == best_idx[r2]))
                    u = len(top2_sets[r1] | top2_sets[r2])
                    jaccards.append(len(top2_sets[r1] & top2_sets[r2]) / max(1, u))
            turn_collision = float(np.mean(collisions))
            turn_top2_jacc = float(np.mean(jaccards))
            upper = q_sim[np.triu_indices(k_q, k=1)]
            turn_q_min_sim = float(upper.min())
            turn_q_mean_sim = float(upper.mean())
            turn_max_sim_range = float(np.ptp(max_sim))
            turn_excl_gap_range = float(np.ptp(excl_gap))
        else:
            excl_gap = np.zeros(k_q, dtype=np.float64)
            sib_mean = np.ones(k_q, dtype=np.float64)
            sib_min = np.ones(k_q, dtype=np.float64)
            turn_collision = 0.0
            turn_top2_jacc = 0.0
            turn_q_min_sim = 1.0
            turn_q_mean_sim = 1.0
            turn_max_sim_range = 0.0
            turn_excl_gap_range = 0.0

        turn_best_max = float(max_sim.max())
        turn_best_mean = float(max_sim.mean())

        for r, row_i in enumerate(g):
            # Question-aware evidence answer: lead sentence 0 + top-3 highest-sim sentences
            top_k = np.argsort(sim[r])[-min(3, m_s) :][::-1].tolist()
            keep_idx = sorted({0, *top_k})
            ev_text = " ".join(sents[j] for j in keep_idx)
            rows[int(row_i)] = {
                "sem_max_sim": float(max_sim[r]),
                "sem_top2_mean": float(top2_mean[r]),
                "sem_mean_sim": float(mean_sim[r]),
                "sem_peak_sharpness": float(peak_sharpness[r]),
                "sem_best_sent_rel_pos": float(best_rel_pos[r]),
                "sem_exclusive_gap": float(excl_gap[r]),
                "sem_sim_vs_turn_best": float(max_sim[r] - turn_best_max),
                "sem_sim_vs_turn_mean": float(max_sim[r] - turn_best_mean),
                "sem_full_qa_sim": float(full_qa_sim[r]),
                "sem_q_to_sibling_mean_sim": float(sib_mean[r]),
                "sem_q_to_sibling_min_sim": float(sib_min[r]),
                "turn_best_sent_collision": turn_collision,
                "turn_top2_sent_jaccard": turn_top2_jacc,
                "turn_sem_q_min_sim": turn_q_min_sim,
                "turn_sem_q_mean_sim": turn_q_mean_sim,
                "turn_sem_max_sim_range": turn_max_sim_range,
                "turn_sem_exclusive_gap_range": turn_excl_gap_range,
                "turn_sents_per_q": float(m_s / k_q),
                "turn_n_sents": float(m_s),
                "evidence_answer": ev_text,
            }

    out_df = pd.DataFrame(rows)
    num_cols = [c for c in out_df.columns if c != "evidence_answer"]
    assert np.isfinite(out_df[num_cols].to_numpy()).all(), f"Non-finite values in {split_name}"
    print(f"[{split_name}] Done in {time.monotonic() - t0:.1f}s -> shape {out_df.shape}", flush=True)
    return out_df


def main() -> None:
    out_dir = ROOT / "outputs" / "subq_alignment"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_raw, dev_raw, _ = nd.load_datasets(ROOT / "data")
    train = nd.annotate_turns(train_raw, labeled=True)
    dev = nd.annotate_turns(dev_raw, labeled=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    for split_name, df_ann in [("train", train), ("dev", dev)]:
        ev_df = process_split(split_name, df_ann, tokenizer, model, device)
        ev_df.to_csv(out_dir / f"semantic_evidence_{split_name}.csv", index=False)


if __name__ == "__main__":
    main()
