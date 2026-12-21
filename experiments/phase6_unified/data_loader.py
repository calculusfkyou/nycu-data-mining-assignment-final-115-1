"""Read-only unified data loader for CLARITY Phase 6 (cross-branch mirror + zero-Eval-gold guard)."""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config_p6 import (  # noqa: E402
    CPOE_FILES,
    CPOE_MIRROR_DIR,
    CPOE_REF,
    EXPECTED_FOLDS_SHA,
    FOLDS_PATH,
    FORBIDDEN_EVAL_TOKENS,
    LABELS,
    P5_CACHE_DIR,
    PLACEBO_X_COLS,
    PROBE_T_COLS,
    RCN_COLS,
    ensure_p6_dirs,
)
from evaluate_phase5 import (  # noqa: E402
    load_dev_matrices,
    load_predictions_from_jsonl,
    load_train_matrices,
)
from uncertainty_analysis import build_inference_signals  # noqa: E402


def assert_no_eval_gold_access(path_or_str: str | Path) -> None:
    """Strictly forbid touching Eval 237 gold labels or Eval predictions in Phase 6 T0-T3."""
    s = str(path_or_str).lower()
    for tok in FORBIDDEN_EVAL_TOKENS:
        if tok in s:
            raise PermissionError(f"Zero-Eval-Peeking guard triggered on '{path_or_str}' (matched '{tok}')")


def verify_cross_branch_folds_sha() -> tuple[str, str]:
    """Verify folds_url_5fold.csv Git Blob SHA is identical across HEAD and origin/experiments-cpoe."""
    local_sha = subprocess.check_output(
        ["git", "hash-object", str(FOLDS_PATH)], cwd=ROOT, text=True
    ).strip()
    remote_sha = subprocess.check_output(
        ["git", "rev-parse", f"{CPOE_REF}:outputs/handoff/folds_url_5fold.csv"], cwd=ROOT, text=True
    ).strip()
    if local_sha != EXPECTED_FOLDS_SHA or remote_sha != EXPECTED_FOLDS_SHA:
        raise RuntimeError(
            f"Folds SHA mismatch! expected={EXPECTED_FOLDS_SHA}, local={local_sha}, remote={remote_sha}"
        )
    return local_sha, remote_sha


def mirror_cpoe_parquets(force: bool = False) -> dict[str, Path]:
    """Extract committed parquets from origin/experiments-cpoe once into gitignored local cache."""
    ensure_p6_dirs()
    out_paths: dict[str, Path] = {}
    for key, rel_path in CPOE_FILES.items():
        assert_no_eval_gold_access(rel_path)
        dst = CPOE_MIRROR_DIR / f"{key}.parquet"
        if force or not dst.exists() or dst.stat().st_size == 0:
            raw = subprocess.check_output(
                ["git", "show", f"{CPOE_REF}:{rel_path}"], cwd=ROOT
            )
            dst.write_bytes(raw)
        out_paths[key] = dst
    return out_paths


def _validate_probs(p: np.ndarray, name: str, expected_n: int) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (expected_n, 3):
        raise ValueError(f"{name}: expected shape ({expected_n}, 3), got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError(f"{name}: contains NaN or Inf!")
    if (p < -1e-6).any() or (p > 1.0 + 1e-6).any():
        raise ValueError(f"{name}: probabilities out of [0, 1] range: [{p.min()}, {p.max()}]")
    p = np.clip(p, 0.0, 1.0)
    row_sums = p.sum(axis=1)
    if np.max(np.abs(row_sums - 1.0)) > 1e-2:
        raise ValueError(f"{name}: row sums deviate from 1.0 (max err={np.max(np.abs(row_sums - 1.0)):.6f})")
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    return p


def load_encoder_probs(
    name: str,
    split: str,
    uids: list[str],
    protocol: str = "sel",
    npz_dir: Path | None = None,
) -> np.ndarray:
    """Load encoder probabilities ('sg42', 'sg43', 'd0', 'sg43_t2', 'd0_t2') for train/dev.

    Supports future `protocol='avg4-8'` when teammate provides `fold{1..5}.npz`.
    """
    assert_no_eval_gold_access(name)
    assert_no_eval_gold_access(split)
    if protocol == "sel":
        key = f"{name}_{'val' if split == 'train' else 'dev'}"
        p_path = CPOE_MIRROR_DIR / f"{key}.parquet"
        if not p_path.exists():
            mirror_cpoe_parquets()
        df = pd.read_parquet(p_path)
        for c in LABELS:
            if c not in df.columns:
                raise ValueError(f"{key}: missing probability column '{c}'; got {list(df.columns)}")
        if "uid" not in df.columns:
            raise ValueError(f"{key}: missing 'uid' column")
        df = df.set_index("uid")
        missing = [u for u in uids if u not in df.index]
        if missing:
            raise ValueError(f"{key}: missing {len(missing)} uids (first={missing[:3]})")
        arr = df.loc[uids, LABELS].to_numpy(dtype=np.float64)
        return _validate_probs(arr, f"{name}/{split}/{protocol}", len(uids))
    if protocol == "avg4-8":
        if npz_dir is None or not Path(npz_dir).exists():
            raise FileNotFoundError(
                f"protocol='avg4-8' requested for {name} but npz_dir={npz_dir} not provided/found. "
                "Use protocol='sel' with git-committed parquets until fold{{1..5}}.npz arrive."
            )
        if split != "train":
            raise NotImplementedError("avg4-8 dev npz loader hook awaits teammate NPZ schema confirmation.")
        out = np.full((len(uids), 3), np.nan, dtype=np.float64)
        for k in range(1, 6):
            z = np.load(Path(npz_dir) / f"fold{k}.npz")
            out[z["val_idx"]] = z["epoch_c"][3:8].mean(axis=0)
        return _validate_probs(out, f"{name}/{split}/{protocol}", len(uids))
    raise ValueError(f"Unsupported encoder protocol: {protocol}")


@dataclass
class UnifiedData:
    tr: pd.DataFrame
    dv: pd.DataFrame
    disj_mask: np.ndarray
    sigs_tr: dict[str, np.ndarray]
    sigs_dv: dict[str, np.ndarray]
    tr_evid: pd.DataFrame
    dv_evid: pd.DataFrame
    dv_judge: pd.DataFrame
    concepts_tr: pd.DataFrame
    concepts_dv: pd.DataFrame
    enc_tr: dict[str, np.ndarray]
    enc_dv: dict[str, np.ndarray]
    folds_sha: str
    encoder_protocol: str


def load_unified_data(encoder_protocol: str = "sel", force_mirror: bool = False) -> UnifiedData:
    """Load and strictly validate all Phase 4/5 + cross-branch cpoe datasets (0 GPU, 0 Eval gold)."""
    ensure_p6_dirs()
    local_sha, _ = verify_cross_branch_folds_sha()
    mirror_cpoe_parquets(force=force_mirror)

    tr, sem_tr, qt_tr = load_train_matrices()
    dv, sem_dv, qt_dv, disj_mask = load_dev_matrices()

    # Enforce strict canonical row ordering matching uid='train_0000..' and 'test_0000..'
    tr = tr.sort_values("row_idx").reset_index(drop=True)
    dv = dv.sort_values("row_idx").reset_index(drop=True)
    assert np.array_equal(tr["row_idx"].to_numpy(int), np.arange(len(tr)))
    assert np.array_equal(dv["row_idx"].to_numpy(int), np.arange(len(dv)))
    assert len(tr) == 3448 and len(dv) == 308 and int(disj_mask.sum()) == 190

    # Rebuild disj_mask aligned after sort (already sorted, assert for safety)
    tr_urls = set(tr["url_key"].unique())
    disj_mask = ~dv["url_key"].isin(tr_urls).to_numpy(bool)
    assert int(disj_mask.sum()) == 190

    # Re-align semantic evidence & qtype if needed
    if "row_idx" in sem_tr.columns:
        sem_tr = sem_tr.sort_values("row_idx").reset_index(drop=True)
    if "row_idx" in sem_dv.columns:
        sem_dv = sem_dv.sort_values("row_idx").reset_index(drop=True)
    if "row_idx" in qt_tr.columns:
        qt_tr = qt_tr.sort_values("row_idx").reset_index(drop=True)
    if "row_idx" in qt_dv.columns:
        qt_dv = qt_dv.sort_values("row_idx").reset_index(drop=True)

    sigs_tr = build_inference_signals(tr, sem_tr, qt_tr, "ensemble_raw")
    sigs_dv = build_inference_signals(dv, sem_dv, qt_dv, "ensemble_raw")

    tr_evid, _ = load_predictions_from_jsonl(
        P5_CACHE_DIR / "exp3_evidence_train_qwen3.5-9b.jsonl", "exp3_evidence", expected_n=3448
    )
    dv_evid, _ = load_predictions_from_jsonl(
        P5_CACHE_DIR / "exp3_evidence_dev_qwen3.5-9b.jsonl", "exp3_evidence", expected_n=308
    )
    dv_judge, _ = load_predictions_from_jsonl(
        P5_CACHE_DIR / "exp5_judge_dev_qwen3.5-9b.jsonl", "exp5_judge", expected_n=308
    )
    assert np.array_equal(tr_evid["row_idx"].to_numpy(int), tr["row_idx"].to_numpy(int))
    assert np.array_equal(dv_evid["row_idx"].to_numpy(int), dv["row_idx"].to_numpy(int))
    assert np.array_equal(dv_judge["row_idx"].to_numpy(int), dv["row_idx"].to_numpy(int))

    tr_uids = [f"train_{i:04d}" for i in range(len(tr))]
    dv_uids = [f"test_{i:04d}" for i in range(len(dv))]

    enc_names = ["sg42", "sg43", "d0"]
    enc_tr = {nm: load_encoder_probs(nm, "train", tr_uids, protocol=encoder_protocol) for nm in enc_names}
    enc_dv = {nm: load_encoder_probs(nm, "dev", dv_uids, protocol=encoder_protocol) for nm in enc_names}

    concepts_tr = pd.read_parquet(CPOE_MIRROR_DIR / "concepts_tr.parquet").set_index("uid").loc[tr_uids].reset_index()
    concepts_dv = pd.read_parquet(CPOE_MIRROR_DIR / "concepts_dv.parquet").set_index("uid").loc[dv_uids].reset_index()

    req_concept_cols = RCN_COLS + PLACEBO_X_COLS + PROBE_T_COLS
    for nm, cdf in (("concepts_tr", concepts_tr), ("concepts_dv", concepts_dv)):
        miss = [c for c in req_concept_cols if c not in cdf.columns]
        if miss:
            raise ValueError(f"{nm}: missing columns {miss}")
        vals = cdf[req_concept_cols].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"{nm}: NaN/Inf detected in concept columns!")

    # Verify our Phase 4/5 folds match official folds_url_5fold.csv
    folds_df = pd.read_csv(FOLDS_PATH)
    if "row_idx" in folds_df.columns and "fold" in folds_df.columns:
        f_sorted = folds_df.sort_values("row_idx").reset_index(drop=True)
        # Allow 0-indexed or 1-indexed fold labels
        f_tr = tr["fold"].to_numpy(int)
        f_file = f_sorted["fold"].to_numpy(int)
        if not (np.array_equal(f_tr, f_file) or np.array_equal(f_tr, f_file + 1)):
            raise ValueError("Train fold column disagrees with folds_url_5fold.csv!")

    return UnifiedData(
        tr=tr,
        dv=dv,
        disj_mask=disj_mask,
        sigs_tr=sigs_tr,
        sigs_dv=sigs_dv,
        tr_evid=tr_evid,
        dv_evid=dv_evid,
        dv_judge=dv_judge,
        concepts_tr=concepts_tr,
        concepts_dv=concepts_dv,
        enc_tr=enc_tr,
        enc_dv=enc_dv,
        folds_sha=local_sha,
        encoder_protocol=encoder_protocol,
    )
