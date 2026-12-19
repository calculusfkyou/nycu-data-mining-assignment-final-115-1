"""P5 pilot: score the concept questionnaire on a 300-row train sample with one model.

python -m src.pcq.pilot --config configs/p5_pilot.yaml --model qwen25_7b [--smoke]
Train only; Dev/Eval are never read here.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import time

import numpy as np
import pandas as pd
import torch
import yaml

from src.pcq.score import Scorer, load_concepts, load_model, truncate


def lcs_rouge_l(a, b):
    a, b = a.lower().split(), b.lower().split()
    if not a or not b:
        return 0.0
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    l = dp[-1]
    p, r = l / len(a), l / len(b)
    return 0.0 if l == 0 else 2 * p * r / (p + r)


assert abs(lcs_rouge_l("a b c", "a b c") - 1) < 1e-9 and lcs_rouge_l("a", "b") == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    ccfg, items = load_concepts(cfg["concepts"])
    sha = hashlib.sha256(open(cfg["concepts"], "rb").read()).hexdigest()

    tr = pd.read_parquet("data/processed/train.parquet").reset_index(drop=True)
    fo = pd.read_csv(cfg["folds"]).sort_values("row_idx")
    assert len(fo) == len(tr)
    tr["fold"] = fo["fold"].values
    rng = np.random.default_rng(cfg["seed"])
    rows = np.sort(np.concatenate([rng.choice(np.where(tr.fold == k)[0], cfg["n_per_fold"], replace=False)
                                   for k in sorted(tr.fold.unique())]))
    if args.smoke:
        rows = rows[:5]

    tag = "smoke" if args.smoke else "pilot"
    out = os.path.join(cfg["out_root"], f"{time.strftime('%Y%m%d')}_p5_{tag}_{args.model}")
    os.makedirs(out, exist_ok=True)
    shutil.copy(args.config, out)
    shutil.copy(cfg["concepts"], out)
    path = cfg["models"][args.model]
    tok, model = load_model(path)
    sc = Scorer(tok, model, ccfg, items)

    def prep(i, answer=None):
        r = tr.iloc[i]
        iq, _, _ = truncate(tok, r.interview_question, cfg["max_iq_tokens"])
        a, cut, n = truncate(tok, answer if answer is not None else r.interview_answer, cfg["max_answer_tokens"])
        return iq, r.question, a, cut, n

    # correctness self-check: shared-prefix batch must match a plain full forward
    # (bf16 kernels differ between the cached and full paths: ~0.25 mean / <=1.0 max abs diff on a +-25 scale is expected)
    from src.pcq.score import context, full_ids
    iq, q, a, _, _ = prep(rows[0])
    f, _, _ = sc.score(iq, q, a)
    pairs = []
    for name, _, text, kind in items:
        if kind != "yn":
            continue
        ids = torch.tensor([full_ids(tok, ccfg["system"], context(iq, q, a), text)], device=model.device)
        with torch.no_grad():
            lp = torch.log_softmax(model(ids).logits[0, -1].float(), -1)
        pairs.append((f[name], (torch.logsumexp(lp[sc.yes], 0) - torch.logsumexp(lp[sc.no], 0)).item()))
    pairs = np.array(pairs)
    corr, mx = np.corrcoef(pairs.T)[0, 1], np.abs(pairs[:, 0] - pairs[:, 1]).max()
    print(f"self-check over {len(pairs)} concepts: corr {corr:.4f}, max|diff| {mx:.2f}", flush=True)
    assert corr >= 0.99 and mx <= 1.5, "shared-prefix scoring disagrees with full forward"

    t0 = time.time()
    recs, hid = [], []
    for k, i in enumerate(rows):
        iq, q, a, cut, n = prep(i)
        f, h, p = sc.score(iq, q, a)
        recs.append(dict(row=int(i), fold=int(tr.fold[i]), clarity=tr.clarity_label[i], evasion=tr.evasion_label[i],
                         truncated=cut, answer_tokens=n, prefix_tokens=p, **f))
        hid.append(h)
        if k % 50 == 0:
            print(f"{k}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    sec_per_row = (time.time() - t0) / len(rows)
    pd.DataFrame(recs).to_parquet(f"{out}/concepts.parquet")
    np.save(f"{out}/hidden.npy", np.stack(hid).astype(np.float16))

    # control: answer replaced by an answer from a different URL
    swap = []
    for i in rows[:cfg["n_swap"]]:
        j = rng.choice(np.where(tr.url != tr.url[i])[0])
        iq, q, a, _, _ = prep(i, answer=tr.interview_answer[j])
        f, _, _ = sc.score(iq, q, a)
        swap.append(dict(row=int(i), clarity=tr.clarity_label[i], **f))
    pd.DataFrame(swap).to_parquet(f"{out}/swap.parquet")

    # memorization probe: reproduce the annotator-written sub-question (single-question turns only)
    n_sub = tr.groupby("interview_question").question.transform("nunique")
    cand = np.where(n_sub == 1)[0]
    crow = rng.choice(cand, min(cfg["n_contam"], len(cand)) if not args.smoke else 3, replace=False)
    con = []
    for i in crow:
        r = tr.iloc[i]
        iq, _, _ = truncate(tok, r.interview_question, cfg["max_iq_tokens"])
        a, _, _ = truncate(tok, r.interview_answer, 512)
        g = sc.generate("A reporter asked a politician the following, and the politician answered.\n\n"
                        f"Reporter: {iq}\n\nPolitician: {a}\n\n"
                        "Rewrite the reporter's question as one short standalone question. Output only the question.")
        con.append(dict(row=int(i), gold=r.question, gen=g, rougeL=lcs_rouge_l(g, r.question),
                        exact=re.sub(r"\W", "", g.lower()) == re.sub(r"\W", "", r.question.lower())))
    pd.DataFrame(con).to_parquet(f"{out}/contam.parquet")

    meta = dict(model=args.model, path=path, concepts_sha256=sha, n_rows=len(rows), sec_per_row=sec_per_row,
                est_full_hours=sec_per_row * 3993 / 3600, gpu=torch.cuda.get_device_name(0),
                cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    print(json.dumps(meta), flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
