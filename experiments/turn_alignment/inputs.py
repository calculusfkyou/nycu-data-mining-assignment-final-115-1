"""Read only the pinned project tree. The cache is local to this experiment."""

from pathlib import Path
import os, sys, hashlib
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CLARITY_ROOT", ".")).resolve()
CACHE = Path(
    os.environ.get("CLARITY_CACHE", ROOT / "data/external_cache/turn_alignment_af04a15")
).resolve()
OUT = Path(os.environ.get("CLARITY_OUT", "outputs/turn_alignment")).resolve()
CACHE.mkdir(exist_ok=True, parents=True)
OUT.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(ROOT / "src/now_dong"))
sys.path.insert(0, str(ROOT / "reproduce"))
import common as nd
import clarity_baseline as old  # noqa: F401
import experiment_ladder as ladder  # noqa: F401
from eda import load, gitsha
from turn_diagnostics import annotate
from functools import lru_cache

LABELS = nd.LABELS


def verify_sources():
    for path, sha in {
        "src/now_dong/common.py": "15272fb61417990fc8560e1e6e72e1584d5adb5199567c1349d2e2f558938af4",
        "src/now_dong/experiment_ladder.py": "eed4b5b952bb7238262f8951128461e609fbafef6154edf47d121ceb3ec8499d",
        "reproduce/eda.py": "111a1fdf1b36caa54a30cbf14b658f75c698de6adf8834aca78eff93a76de855",
        "reproduce/turn_diagnostics.py": "567c775a21ac79c8b6b4e8478c38a8b2299e660d3ecdc706c7a98e84a02a94f8",
    }.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != sha:
            raise ValueError(
                f"{path} differs from af04a15. Use the pinned checkout for reproduction."
            )


@lru_cache(None)
def read(split):
    verify_sources()
    df = nd.annotate_turns(load(split, ROOT / "data"), labeled=True)
    ref = annotate(df, True)
    for col in ("turn_key", "strict_same", "strict_mixed", "strict_mixed_two"):
        assert (df[col] == ref[col]).all()
    if split == "train":
        path = ROOT / "outputs/handoff/folds_url_5fold.csv"
        assert gitsha(path.read_bytes()) == "93db904fd6353bc6d8b4413ada79cf6683c9b410"
        assert (
            gitsha((ROOT / "reproduce/clarity_baseline.py").read_bytes())
            == "8cb3f121a83321301523294a22ff19e46e9d57f6"
        )
        f = pd.read_csv(path)
        assert np.array_equal(f.row_idx, df.index) and set(f.fold) == set(range(1, 6))
        assert f.fold.groupby(df.url_key).nunique().max() == 1
        assert (df.evasion_label.map(nd.EVASION_TO_CLARITY) == df.clarity_label).all()
    return df


@lru_cache(None)
def dense(split):
    df = read(split)
    path = CACHE / (split + "_dense.csv")
    if not path.exists():
        raw = df[["url", "question", "interview_question", "interview_answer"]]
        z = nd.extract_now_dong_features(nd.annotate_turns(raw, labeled=False))
        z.to_csv(path, index=False)
    z = pd.read_csv(path, float_precision="round_trip")
    assert len(z) == len(df) and np.isfinite(z.values).all()
    return z


def folds():
    return nd.load_folds(ROOT / "outputs/handoff/folds_url_5fold.csv")


def eligible(df):
    return [
        np.array(idx, dtype=int)
        for idx in df.groupby("turn_key", sort=False).indices.values()
        if len(idx) > 1 and df.no_repeats.to_numpy()[idx[0]]
    ]


def train_model_table():
    return read("train"), read("dev"), dense("train"), dense("dev")


if __name__ == "__main__":
    for s in ("train", "dev"):
        print(s, dense(s).shape, flush=True)
