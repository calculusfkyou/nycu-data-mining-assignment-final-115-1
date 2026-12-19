"""E1: score the concept questionnaire on every row of train / dev(test) / eval with one model.

python -m src.pcq.infer --config configs/p5_pilot.yaml --model llama31_8b [--limit 5]
Reads only the input text columns; labels are never read here. Resumable per split.
"""
import argparse
import hashlib
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import yaml

from src.pcq.score import Scorer, load_concepts, load_model, truncate

SPLITS = {"train": "data/processed/train.parquet", "dev": "data/processed/test.parquet",
          "eval": "data/processed/eval.parquet"}
# copied from src/sgunibuc/train_kfold.py (importing it would load a tokenizer)
SPEAKER_PREFIX_RE = '^\\s*(?:THE\\s+PRESIDENT\\.|The\\s+President\\.|PRESIDENT:|President\\s+[^\\W\\d_]+(?:\\s+[^\\W\\d_]+)?\\.|Vice\\s+President(?:\\s+[^\\W\\d_]+)?\\.|Prime\\s+Minister(?:\\s+[^\\W\\d_]+)?\\.|Secretary\\s+[^\\W\\d_]+\\.|Q\\.|A\\.)\\s*'
TEXT = ["uid", "interview_question", "interview_answer", "question"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    ccfg, items = load_concepts(cfg["concepts"])
    tag = f"_limit{args.limit}" if args.limit else ""
    out = args.out or os.path.join(cfg["out_root"], f"{time.strftime('%Y%m%d')}_p5_concepts_{args.model}{tag}")
    os.makedirs(out, exist_ok=True)
    shutil.copy(args.config, out)
    shutil.copy(cfg["concepts"], out)
    tok, model = load_model(cfg["models"][args.model])
    sc = Scorer(tok, model, ccfg, items)
    meta = dict(model=args.model, path=cfg["models"][args.model],
                concepts_sha256=hashlib.sha256(open(cfg["concepts"], "rb").read()).hexdigest(),
                cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
    for split, path in SPLITS.items():
        dst = f"{out}/{split}.parquet"
        if os.path.exists(dst):
            print(f"skip {split} (exists)", flush=True)
            continue
        d = pd.read_parquet(path, columns=TEXT).reset_index(drop=True)
        if split == "eval":  # same speaker-prefix strip as SG / src.enc.train (train and dev have none)
            d["interview_answer"] = d.interview_answer.str.replace("\r\n", " ").str.replace(SPEAKER_PREFIX_RE, "", n=1, regex=True)
        if args.limit:
            d = d.iloc[: args.limit]
        t0, recs, hid = time.time(), [], []
        for k, r in enumerate(d.itertuples()):
            iq, _, _ = truncate(tok, r.interview_question, cfg["max_iq_tokens"])
            a, cut, n = truncate(tok, r.interview_answer, cfg["max_answer_tokens"])
            f, h, p = sc.score(iq, r.question, a)
            recs.append(dict(uid=r.uid, truncated=cut, answer_tokens=n, prefix_tokens=p, **f))
            hid.append(h)
            if k % 200 == 0:
                print(f"{split} {k}/{len(d)} {time.time() - t0:.0f}s", flush=True)
        res = pd.DataFrame(recs)
        assert len(res) == len(d) and res.uid.is_unique and np.isfinite(res.select_dtypes("number").values).all()
        np.save(f"{out}/{split}_hidden.npy", np.stack(hid).astype(np.float16))
        res.to_parquet(dst)  # written last: its existence marks the split complete
        meta[f"{split}_rows"], meta[f"{split}_sec"] = len(res), time.time() - t0
        print(f"{split} done {len(res)} rows {time.time() - t0:.0f}s", flush=True)
    json.dump(meta, open(f"{out}/meta.json", "a"), indent=1)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
