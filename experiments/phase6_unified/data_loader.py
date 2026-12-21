"""Read-only unified data loader for CLARITY Phase 6 (cross-branch mirror + zero-Eval-gold guard)."""
from __future__ import annotations

import json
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
    ALLOWED_ENCODER_PROTOCOLS,
    CPOE_FILES,
    CPOE_MIRROR_DIR,
    CPOE_REF,
    EXPECTED_FOLDS_SHA,
    FOLDS_PATH,
    FORBIDDEN_EVAL_TOKENS,
    LABELS,
    NPZ_RUN_CANDIDATES,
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


def resolve_encoder_npz_dir(
    name: str,
    npz_dirs: dict[str, Path] | None = None,
    npz_root: Path | None = None,
) -> Path | None:
    """Resolve an encoder's fold1..5.npz directory from explicit mapping or npz_root candidates."""
    if npz_dirs and name in npz_dirs and npz_dirs[name] is not None:
        return Path(npz_dirs[name])
    if npz_root is not None:
        root_p = Path(npz_root)
        for cand in NPZ_RUN_CANDIDATES.get(name, (name,)):
            cand_p = root_p / cand
            if cand_p.exists() and (cand_p / "fold1.npz").exists():
                return cand_p
    return None


def load_encoder_probs(
    name: str,
    split: str,
    uids: list[str],
    protocol: str = "sel",
    npz_dir: Path | None = None,
    expected_folds: np.ndarray | None = None,
    allow_dev_sel_fallback: bool = False,
    resolved_protocol_out: dict[str, str] | None = None,
) -> np.ndarray:
    """Load encoder probabilities ('sg42', 'sg43', 'd0', 'sg43_t2', 'd0_t2') for train/dev.

    Supports `protocol` in ('sel', 'avg4-8', 'E8'). For 'avg4-8'/'E8', reads teammate
    `fold1.npz`..`fold5.npz` schema:
      - train: val_idx (n_fold,), val_c (n_fold, 3), epoch_c (n_ep>=8, n_fold, 3)
      - dev:   dev_c (308, 3), epoch_dev_c (n_ep>=8, 308, 3) [optional fallback to dev_c]
    Class column order in all NPZ clarity arrays matches LABELS 1-to-1:
    ['Clear Reply', 'Ambivalent', 'Clear Non-Reply'].
    """
    assert_no_eval_gold_access(name)
    assert_no_eval_gold_access(split)
    if "eval" in str(split).lower():
        raise PermissionError(f"Zero-Eval-Peeking guard triggered on split='{split}'")
    if split not in ("train", "dev"):
        raise ValueError(f"Unsupported split='{split}'; expected 'train' or 'dev'.")
    if protocol not in ALLOWED_ENCODER_PROTOCOLS:
        raise ValueError(f"Unsupported encoder protocol: {protocol} (allowed={ALLOWED_ENCODER_PROTOCOLS})")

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
        if resolved_protocol_out is not None:
            resolved_protocol_out[split] = "sel"
        return _validate_probs(arr, f"{name}/{split}/sel", len(uids))

    # protocol in ('avg4-8', 'E8')
    if npz_dir is None or not Path(npz_dir).exists():
        raise FileNotFoundError(
            f"protocol='{protocol}' requested for {name} but npz_dir={npz_dir} not provided/found. "
            "Provide --npz-root or --npz-dir NAME=PATH containing fold1.npz..fold5.npz."
        )
    npz_path = Path(npz_dir)
    fold_files = [npz_path / f"fold{k}.npz" for k in range(1, 6)]
    missing_files = [p.name for p in fold_files if not p.exists()]
    if missing_files:
        raise FileNotFoundError(f"{name} ({protocol}): missing NPZ files in {npz_path}: {missing_files}")

    ep_slice = slice(3, 8) if protocol == "avg4-8" else 7

    if split == "train":
        n = len(uids)
        out = np.full((n, 3), np.nan, dtype=np.float64)
        seen = np.zeros(n, dtype=int)
        exp_f_arr = None
        if expected_folds is not None:
            exp_f_arr = np.asarray(expected_folds, dtype=int)
            if len(exp_f_arr) != n:
                raise ValueError(f"{name}/train/{protocol}: expected_folds len {len(exp_f_arr)} != {n}")
            # Normalize to 1..5 if folds are 0..4
            if exp_f_arr.min() == 0 and exp_f_arr.max() == 4:
                exp_f_arr = exp_f_arr + 1
        for k, fp in enumerate(fold_files, start=1):
            with np.load(fp, allow_pickle=False) as z:
                req = ("val_idx", "epoch_c")
                miss_k = [rk for rk in req if rk not in z.files]
                if miss_k:
                    raise KeyError(f"{fp.name}: missing required keys {miss_k}; available={sorted(z.files)}")
                v_idx = np.asarray(z["val_idx"], dtype=int)
                ep_c = np.asarray(z["epoch_c"], dtype=np.float64)
                if v_idx.min() < 0 or v_idx.max() >= n:
                    raise ValueError(f"{fp.name}: val_idx out of bounds [0, {n - 1}]")
                if ep_c.ndim != 3 or ep_c.shape[0] < 8 or ep_c.shape[2] != 3:
                    raise ValueError(f"{fp.name}: epoch_c expected shape (>=8, n_fold, 3), got {ep_c.shape}")
                if ep_c.shape[1] != len(v_idx):
                    raise ValueError(f"{fp.name}: epoch_c len {ep_c.shape[1]} != len(val_idx) {len(v_idx)}")
                if exp_f_arr is not None:
                    expected_idx = np.flatnonzero(exp_f_arr == k)
                    if not np.array_equal(np.sort(v_idx), np.sort(expected_idx)):
                        raise ValueError(
                            f"{fp.name}: val_idx does not match folds_url_5fold.csv fold {k} "
                            f"(got n={len(v_idx)}, expected n={len(expected_idx)})"
                        )
                if (seen[v_idx] > 0).any():
                    raise ValueError(f"{fp.name}: duplicate val_idx across folds detected")
                seen[v_idx] += 1
                probs_k = ep_c[ep_slice].mean(axis=0) if isinstance(ep_slice, slice) else ep_c[ep_slice]
                out[v_idx] = probs_k
        if not np.all(seen == 1):
            raise ValueError(f"{name}/train/{protocol}: val_idx did not strictly partition 0..{n - 1}")
        if resolved_protocol_out is not None:
            resolved_protocol_out[split] = protocol
        return _validate_probs(out, f"{name}/train/{protocol}", n)

    # split == "dev"
    n = len(uids)
    fold_file_keys: list[list[str]] = []
    has_all_epoch_dev = True
    for fp in fold_files:
        with np.load(fp, allow_pickle=False) as z:
            fold_file_keys.append(sorted(z.files))
            if "epoch_dev_c" not in z.files:
                has_all_epoch_dev = False

    if has_all_epoch_dev:
        dev_folds: list[np.ndarray] = []
        for fp in fold_files:
            with np.load(fp, allow_pickle=False) as z:
                ep_d = np.asarray(z["epoch_dev_c"], dtype=np.float64)
                if ep_d.ndim != 3 or ep_d.shape[0] < 8 or ep_d.shape[1:] != (n, 3):
                    raise ValueError(f"{fp.name}: epoch_dev_c expected shape (>=8, {n}, 3), got {ep_d.shape}")
                d_k = ep_d[ep_slice].mean(axis=0) if isinstance(ep_slice, slice) else ep_d[ep_slice]
                dev_folds.append(d_k)
        dev_mean = np.mean(dev_folds, axis=0)
        if resolved_protocol_out is not None:
            resolved_protocol_out[split] = protocol
        return _validate_probs(dev_mean, f"{name}/dev/{protocol}", n)

    if not allow_dev_sel_fallback:
        raise KeyError(
            f"{name}/dev/{protocol}: 'epoch_dev_c' is required for strict {protocol} dev loading "
            f"but missing in {npz_path} (keys={fold_file_keys[0]}). "
            "Pass allow_dev_sel_fallback=True (--allow-sel-fallback) to fall back to 'dev_c' explicitly."
        )

    dev_folds = []
    for fp in fold_files:
        with np.load(fp, allow_pickle=False) as z:
            if "dev_c" not in z.files:
                raise KeyError(f"{fp.name}: fallback requested but 'dev_c' missing (keys={sorted(z.files)})")
            dc = np.asarray(z["dev_c"], dtype=np.float64)
            if dc.shape != (n, 3):
                raise ValueError(f"{fp.name}: dev_c expected shape ({n}, 3), got {dc.shape}")
            dev_folds.append(dc)
    dev_mean = np.mean(dev_folds, axis=0)
    if resolved_protocol_out is not None:
        resolved_protocol_out[split] = "sel_fallback_no_epoch_dev_c"
    return _validate_probs(dev_mean, f"{name}/dev/sel_fallback_no_epoch_dev_c", n)


def load_qwen_turn_costs_from_jsonl(
    cache_path: Path,
    exp_name: str,
    df_meta: pd.DataFrame,
) -> pd.DataFrame:
    """Load exact per-turn measured Qwen token/latency stats from JSONL cache, keyed by turn_key."""
    assert_no_eval_gold_access(cache_path)
    row_to_turn = dict(zip(df_meta["row_idx"].to_numpy(int), df_meta["turn_key"].astype(str).to_numpy()))
    expected_turns = set(row_to_turn.values())
    rows: list[dict[str, Any]] = []
    seen_turns: set[str] = set()
    with Path(cache_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("exp_name") != exp_name:
                continue
            r_preds = rec.get("row_predictions", [])
            if not r_preds:
                raise ValueError(f"{cache_path}: record unit_id={rec.get('unit_id')} has empty row_predictions")
            t_keys = {row_to_turn[int(rp["row_idx"])] for rp in r_preds}
            if len(t_keys) != 1:
                raise ValueError(f"{cache_path}: record unit_id={rec.get('unit_id')} spans multiple turns: {t_keys}")
            tk = next(iter(t_keys))
            if tk in seen_turns:
                raise ValueError(f"{cache_path}: duplicate turn_key '{tk}' in JSONL cache for {exp_name}")
            seen_turns.add(tk)
            pt = float(rec.get("prompt_tokens", 0.0))
            ct = float(rec.get("completion_tokens", 0.0))
            lat = float(rec.get("latency_ms", 0.0))
            if not (np.isfinite(pt) and np.isfinite(ct) and np.isfinite(lat)) or pt < 0 or ct < 0 or lat < 0:
                raise ValueError(f"{cache_path}: invalid cost values for turn_key='{tk}': pt={pt}, ct={ct}, lat={lat}")
            rows.append({
                "turn_key": tk,
                "n_calls": int(rec.get("n_calls", 1)),
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "latency_ms": lat,
                "reasoning_chars": int(rec.get("reasoning_chars", 0)),
            })
    if seen_turns != expected_turns:
        miss = len(expected_turns - seen_turns)
        extra = len(seen_turns - expected_turns)
        raise ValueError(f"{cache_path} ({exp_name}): turn_key mismatch (missing={miss}, extra={extra})")
    cost_df = pd.DataFrame(rows).set_index("turn_key").sort_index()
    if cost_df["prompt_tokens"].sum() <= 0 or cost_df["completion_tokens"].sum() <= 0:
        raise ValueError(f"{cache_path} ({exp_name}): measured prompt/completion tokens unexpectedly sum to 0")
    return cost_df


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
    enc_protocols: dict[str, dict[str, str]]
    qwen_turn_costs: dict[str, pd.DataFrame]


def load_unified_data(
    encoder_protocol: str = "sel",
    force_mirror: bool = False,
    npz_dirs: dict[str, Path] | None = None,
    npz_root: Path | None = None,
    allow_sel_fallback: bool = False,
) -> UnifiedData:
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

    tr_evid_path = P5_CACHE_DIR / "exp3_evidence_train_qwen3.5-9b.jsonl"
    dv_evid_path = P5_CACHE_DIR / "exp3_evidence_dev_qwen3.5-9b.jsonl"
    dv_judge_path = P5_CACHE_DIR / "exp5_judge_dev_qwen3.5-9b.jsonl"
    tr_evid, _ = load_predictions_from_jsonl(tr_evid_path, "exp3_evidence", expected_n=3448)
    dv_evid, _ = load_predictions_from_jsonl(dv_evid_path, "exp3_evidence", expected_n=308)
    dv_judge, _ = load_predictions_from_jsonl(dv_judge_path, "exp5_judge", expected_n=308)
    assert np.array_equal(tr_evid["row_idx"].to_numpy(int), tr["row_idx"].to_numpy(int))
    assert np.array_equal(dv_evid["row_idx"].to_numpy(int), dv["row_idx"].to_numpy(int))
    assert np.array_equal(dv_judge["row_idx"].to_numpy(int), dv["row_idx"].to_numpy(int))

    qwen_turn_costs = {
        "train_evid": load_qwen_turn_costs_from_jsonl(tr_evid_path, "exp3_evidence", tr),
        "dev_evid": load_qwen_turn_costs_from_jsonl(dv_evid_path, "exp3_evidence", dv),
        "dev_judge": load_qwen_turn_costs_from_jsonl(dv_judge_path, "exp5_judge", dv),
    }

    tr_uids = [f"train_{i:04d}" for i in range(len(tr))]
    dv_uids = [f"test_{i:04d}" for i in range(len(dv))]
    tr_folds = tr["fold"].to_numpy(int)

    enc_names = ["sg42", "sg43", "d0"]
    enc_tr: dict[str, np.ndarray] = {}
    enc_dv: dict[str, np.ndarray] = {}
    enc_protocols: dict[str, dict[str, str]] = {}
    for nm in enc_names:
        res_p: dict[str, str] = {}
        if encoder_protocol == "sel":
            enc_tr[nm] = load_encoder_probs(nm, "train", tr_uids, protocol="sel", resolved_protocol_out=res_p)
            enc_dv[nm] = load_encoder_probs(nm, "dev", dv_uids, protocol="sel", resolved_protocol_out=res_p)
        else:
            npzd = resolve_encoder_npz_dir(nm, npz_dirs=npz_dirs, npz_root=npz_root)
            if nm == "sg42" and npzd is None:
                enc_tr[nm] = load_encoder_probs(nm, "train", tr_uids, protocol="sel", resolved_protocol_out=res_p)
                enc_dv[nm] = load_encoder_probs(nm, "dev", dv_uids, protocol="sel", resolved_protocol_out=res_p)
                res_p = {"train": "sel_parquet_only", "dev": "sel_parquet_only"}
            else:
                enc_tr[nm] = load_encoder_probs(
                    nm, "train", tr_uids, protocol=encoder_protocol, npz_dir=npzd,
                    expected_folds=tr_folds, resolved_protocol_out=res_p,
                )
                enc_dv[nm] = load_encoder_probs(
                    nm, "dev", dv_uids, protocol=encoder_protocol, npz_dir=npzd,
                    allow_dev_sel_fallback=allow_sel_fallback, resolved_protocol_out=res_p,
                )
        enc_protocols[nm] = res_p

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
        enc_protocols=enc_protocols,
        qwen_turn_costs=qwen_turn_costs,
    )
