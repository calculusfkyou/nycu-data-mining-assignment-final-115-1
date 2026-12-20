"""CLI runner for CLARITY Phase 5 controlled LLM experiments (multi-GPU concurrent + resume-safe + --dry-run)."""
from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config import (  # noqa: E402
    BASE9_DISPLAY,
    CACHE_P5_DIR,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    EM_LOCAL_CACHE,
    EXPERIMENTS,
    LABELS,
    OUT_P5_DIR,
    ensure_p5_dirs,
)
from evaluate_phase5 import evaluate_experiment_cache  # noqa: E402
from prompts import (  # noqa: E402
    build_exp1_messages,
    build_exp2_messages,
    build_exp3_messages,
    build_exp5_judge_messages,
    build_exp6_stage_messages,
    group_turns_for_inference,
    prompt_hash,
)
from schemas import get_response_format, validate_single_prediction, validate_turn_predictions  # noqa: E402
from vllm_client import JSONLCache, MockDryRunClient, VLLMClient  # noqa: E402


def _format_base_model_summary(row: pd.Series) -> str:
    p_cr = float(row["p_cr__ensemble_raw"])
    p_amb = float(row["p_amb__ensemble_raw"])
    p_cnr = float(row["p_cnr__ensemble_raw"])
    ens_pred = LABELS[int(row["pred__ensemble_raw"])]
    dis = float(row["b9_disagreement_rate"])
    votes = [f"{disp}={LABELS[int(row[f'pred__{m}'])]}" for m, disp in BASE9_DISPLAY]
    return (
        f"EnsRaw={ens_pred} (P=[CR:{p_cr:.2f}, Amb:{p_amb:.2f}, CNR:{p_cnr:.2f}], "
        f"Base9_disagree={dis:.2f}); votes: " + ", ".join(votes)
    )


def _load_split_df(split: str) -> pd.DataFrame:
    if split == "dev":
        df = pd.read_parquet(EM_LOCAL_CACHE / "master_error_matrix_dev.parquet").reset_index(drop=True)
    elif split == "train":
        df = pd.read_parquet(EM_LOCAL_CACHE / "master_error_matrix_train_oof.parquet").reset_index(drop=True)
    else:
        raise ValueError(f"Unsupported split '{split}'. (Eval is intentionally locked until final run.)")
    if "row_idx" not in df.columns:
        df["row_idx"] = df.index
    return df


def _est_prompt_tokens(messages: list[dict[str, str]]) -> int:
    words = sum(len(str(m.get("content", "")).split()) for m in messages)
    return int(words * 1.45) + 64


def _dynamic_max_tokens(n_subqs: int, enable_thinking: bool, messages: list[dict[str, str]], ctx_limit: int = 8192) -> int:
    if enable_thinking:
        target = max(2048, min(4608, 350 * n_subqs + 1536))
    else:
        target = max(1024, min(3584, 320 * n_subqs + 256))
    est_in = _est_prompt_tokens(messages)
    headroom = max(512, (ctx_limit - 292) - est_in)
    return int(min(target, headroom))


def _default_cache_path(exp_name: str, split: str, model: str, enable_thinking: bool) -> Path:
    suffix = "_think" if enable_thinking else ""
    safe_model = model.replace("/", "_")
    return CACHE_P5_DIR / f"{exp_name}_{split}_{safe_model}{suffix}.jsonl"


def run_experiment(
    exp_name: str,
    split: str = "dev",
    dry_run: bool = False,
    limit: int | None = None,
    base_url: str = DEFAULT_BASE_URL,
    base_urls: list[str] | None = None,
    workers: int = 1,
    model: str = DEFAULT_MODEL,
    enable_thinking: bool = False,
    cache_path: Path | None = None,
    out_dir: Path = OUT_P5_DIR,
    evaluate_after: bool = False,
    prior_exp3_cache: Path | None = None,
) -> Path:
    ensure_p5_dirs(out_dir, cache_path.parent if cache_path else CACHE_P5_DIR)
    df = _load_split_df(split)
    turns = group_turns_for_inference(df)
    if limit is not None:
        if exp_name == "exp1_direct":
            df_run = df.iloc[:limit].copy()
            turns = group_turns_for_inference(df_run)
        else:
            turns = turns[:limit]

    # Build endpoint pool (data-parallel vLLM instances across GPUs)
    urls = [u.strip() for u in (base_urls if base_urls else [base_url]) if u.strip()]
    effective_model = "mock-dry-run" if dry_run else model
    clients: list[Any] = (
        [MockDryRunClient(model=effective_model)]
        if dry_run
        else [VLLMClient(base_url=u, model=model, enable_thinking=enable_thinking) for u in urls]
    )
    cpath = cache_path or _default_cache_path(exp_name, split, effective_model, enable_thinking)
    cache = JSONLCache(cpath)

    # Pre-index base-model summaries & optional prior evidence for exp5_judge (thread-safe read-only dicts)
    base_summary_by_row: dict[int, str] = {}
    prior_by_row: dict[int, dict[str, Any]] = {}
    if exp_name == "exp5_judge":
        for _, r in df.iterrows():
            base_summary_by_row[int(r["row_idx"])] = _format_base_model_summary(r)
        if prior_exp3_cache and prior_exp3_cache.exists():
            p_cache = JSONLCache(prior_exp3_cache)
            for rec in p_cache.all_records():
                for item in rec.get("row_predictions", []):
                    prior_by_row[int(item["row_idx"])] = item

    # Build work queue, skipping cached entries immediately
    pending: list[tuple[int, dict[str, Any]]] = []
    n_skipped = 0
    if exp_name == "exp1_direct":
        rf_single = get_response_format(exp_name)
        turn_map = {sq["row_idx"]: t for t in turns for sq in t["subqs"]}
        for sq in [s for t in turns for s in t["subqs"]]:
            ridx = sq["row_idx"]
            t = turn_map[ridx]
            msgs = build_exp1_messages(sq["question"], t["interview_question"], t["interview_answer"])
            ph = prompt_hash(msgs)
            uid = f"row_{ridx}"
            ckey = cache.make_key(exp_name, effective_model, split, uid, ph, enable_thinking=enable_thinking)
            if cache.get(ckey) is not None:
                n_skipped += 1
            else:
                pending.append((len(pending), {
                    "kind": "single",
                    "ckey": ckey,
                    "uid": uid,
                    "turn_id": int(t["turn_id"]),
                    "row_idx": ridx,
                    "msgs": msgs,
                    "rf": rf_single,
                    "ph": ph,
                }))
    else:
        for t in turns:
            tid = str(t["turn_id"])
            uid = f"turn_{tid}"
            if exp_name == "exp2_joint":
                msgs = build_exp2_messages(t)
                rf = get_response_format(exp_name)
                req_ev = False
            elif exp_name == "exp3_evidence":
                msgs = build_exp3_messages(t)
                rf = get_response_format(exp_name)
                req_ev = True
            elif exp_name == "exp5_judge":
                bsums = [base_summary_by_row[sq["row_idx"]] for sq in t["subqs"]]
                pe = [prior_by_row.get(sq["row_idx"], {}) for sq in t["subqs"]] if prior_by_row else None
                msgs = build_exp5_judge_messages(t, bsums, prior_evidence=pe)
                rf = get_response_format(exp_name)
                req_ev = True
            elif exp_name == "exp6_multirole":
                msgs = build_exp6_stage_messages("analyst", t)
                rf = None
                req_ev = True
            else:
                raise ValueError(f"Unsupported exp_name: {exp_name}")
            ph = prompt_hash(msgs)
            ckey = cache.make_key(exp_name, effective_model, split, uid, ph, enable_thinking=enable_thinking)
            if cache.get(ckey) is not None:
                n_skipped += 1
            else:
                pending.append((len(pending), {
                    "kind": "multirole" if exp_name == "exp6_multirole" else "turn",
                    "ckey": ckey,
                    "uid": uid,
                    "turn_id": int(t["turn_id"]),
                    "turn": t,
                    "msgs": msgs,
                    "rf": rf,
                    "ph": ph,
                    "req_ev": req_ev,
                }))

    def _exec_item(idx: int, task: dict[str, Any]) -> dict[str, Any]:
        client = clients[idx % len(clients)]
        if task["kind"] == "single":
            mt = _dynamic_max_tokens(1, enable_thinking, task["msgs"])
            res = client.complete_json(
                task["msgs"],
                task["rf"],
                max_tokens=mt,
                validator_fn=validate_single_prediction,
            )
            val = res["validated"] if res.get("validated") is not None else validate_single_prediction(res["parsed"])
            val["row_idx"] = task["row_idx"]
            return {
                "cache_key": task["ckey"],
                "exp_name": exp_name,
                "model": effective_model,
                "split": split,
                "unit_id": task["uid"],
                "turn_id": task["turn_id"],
                "prompt_hash": task["ph"],
                "enable_thinking": bool(enable_thinking),
                "n_calls": 1,
                "reasoning_chars": int(res.get("reasoning_chars", 0)),
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "latency_ms": res["latency_ms"],
                "row_predictions": [val],
            }

        t = task["turn"]
        n_q = len(t["subqs"])
        ans_txt = t["interview_answer"]

        def _val_turn(payload: dict[str, Any]) -> list[dict[str, Any]]:
            return validate_turn_predictions(payload, n_q, ans_txt, require_evidence=task["req_ev"])

        if task["kind"] == "turn":
            mt = _dynamic_max_tokens(n_q, enable_thinking, task["msgs"])
            res = client.complete_json(
                task["msgs"],
                task["rf"],
                max_tokens=mt,
                validator_fn=_val_turn,
            )
            preds = res["validated"] if res.get("validated") is not None else _val_turn(res["parsed"])
            n_calls = 1
            ptok, ctok, lat = res["prompt_tokens"], res["completion_tokens"], res["latency_ms"]
            rchars = int(res.get("reasoning_chars", 0))
        else:
            def _val_req(p: dict[str, Any]) -> dict[str, Any]:
                arr = p.get("requirements")
                if not isinstance(arr, list) or len(arr) < n_q:
                    raise ValueError(f"Expected {n_q} requirements, got {0 if not isinstance(arr, list) else len(arr)}")
                return p

            def _val_ev(p: dict[str, Any]) -> dict[str, Any]:
                arr = p.get("evidence")
                if not isinstance(arr, list) or len(arr) < n_q:
                    raise ValueError(f"Expected {n_q} evidence entries, got {0 if not isinstance(arr, list) else len(arr)}")
                return p

            mt1 = _dynamic_max_tokens(n_q, enable_thinking, task["msgs"])
            r1 = client.complete_json(task["msgs"], get_response_format(exp_name, "analyst"), max_tokens=mt1, validator_fn=_val_req)
            m2 = build_exp6_stage_messages("extractor", t, stage_context=r1["parsed"])
            mt2 = _dynamic_max_tokens(n_q, enable_thinking, m2)
            r2 = client.complete_json(m2, get_response_format(exp_name, "extractor"), max_tokens=mt2, validator_fn=_val_ev)
            ctx3 = {**r1["parsed"], **r2["parsed"]}
            m3 = build_exp6_stage_messages("judge", t, stage_context=ctx3)
            mt3 = _dynamic_max_tokens(n_q, enable_thinking, m3)
            r3 = client.complete_json(m3, get_response_format(exp_name, "judge"), max_tokens=mt3, validator_fn=_val_turn)
            preds = r3["validated"] if r3.get("validated") is not None else _val_turn(r3["parsed"])
            n_calls = 3
            ptok = r1["prompt_tokens"] + r2["prompt_tokens"] + r3["prompt_tokens"]
            ctok = r1["completion_tokens"] + r2["completion_tokens"] + r3["completion_tokens"]
            lat = r1["latency_ms"] + r2["latency_ms"] + r3["latency_ms"]
            rchars = int(r1.get("reasoning_chars", 0)) + int(r2.get("reasoning_chars", 0)) + int(r3.get("reasoning_chars", 0))

        for p, sq in zip(preds, t["subqs"]):
            p["row_idx"] = sq["row_idx"]
        return {
            "cache_key": task["ckey"],
            "exp_name": exp_name,
            "model": effective_model,
            "split": split,
            "unit_id": task["uid"],
            "turn_id": task["turn_id"],
            "prompt_hash": task["ph"],
            "enable_thinking": bool(enable_thinking),
            "n_calls": n_calls,
            "reasoning_chars": rchars,
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
            "latency_ms": round(lat, 1),
            "row_predictions": preds,
        }

    t_start = time.monotonic()
    n_total = len(pending)
    n_done = 0
    errors: list[str] = []
    err_lock = threading.Lock()
    n_workers = 1 if dry_run else max(1, int(workers))

    if n_total > 0:
        if n_workers == 1:
            for idx, task in pending:
                rec = _exec_item(idx, task)
                cache.put(rec)
                n_done += 1
                if n_done % 25 == 0 or n_done == n_total:
                    el = max(time.monotonic() - t_start, 1e-3)
                    rate = n_done / el * 60.0
                    eta = (n_total - n_done) / max(n_done / el, 1e-6)
                    print(f"  [{exp_name}|think={int(enable_thinking)}] {n_done}/{n_total} ({rate:.1f}/min, ETA {eta:.0f}s)", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = {pool.submit(_exec_item, idx, task): task["uid"] for idx, task in pending}
                for fut in as_completed(futs):
                    uid = futs[fut]
                    try:
                        rec = fut.result()
                        cache.put(rec)
                        n_done += 1
                    except Exception as exc:
                        with err_lock:
                            errors.append(f"{uid}: {exc}")
                        print(f"  [ERROR] {exp_name} {uid}: {exc}", flush=True)
                    if (n_done + len(errors)) % 25 == 0 or (n_done + len(errors)) == n_total:
                        el = max(time.monotonic() - t_start, 1e-3)
                        done_all = n_done + len(errors)
                        rate = done_all / el * 60.0
                        eta = (n_total - done_all) / max(done_all / el, 1e-6)
                        print(f"  [{exp_name}|think={int(enable_thinking)}] {n_done}/{n_total} ok, {len(errors)} err ({rate:.1f}/min, ETA {eta:.0f}s)", flush=True)

    elapsed = time.monotonic() - t_start
    print(
        f"[{exp_name}] split={split} think={enable_thinking} dry_run={dry_run} "
        f"new={n_done} err={len(errors)} cached={n_skipped} elapsed={elapsed:.1f}s "
        f"endpoints={len(clients)} workers={n_workers} cache={cpath}",
        flush=True,
    )
    if errors:
        raise RuntimeError(f"{exp_name} encountered {len(errors)} errors (sample: {errors[:3]})")
    if evaluate_after and split == "dev" and limit is None:
        summary_df, _, _ = evaluate_experiment_cache(cpath, exp_name, out_dir=out_dir)
        print(summary_df.to_string(index=False))
    return cpath


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CLARITY Phase 5 controlled LLM experiments.")
    parser.add_argument("--exp", required=True, choices=EXPERIMENTS)
    parser.add_argument("--split", default="dev", choices=["dev", "train"])
    parser.add_argument("--dry-run", action="store_true", help="Run CPU-only mock client without GPU/vLLM")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of units (rows for exp1, turns otherwise)")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--base-urls", default=None, help="Comma-separated vLLM endpoints for multi-GPU parallelism")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent request worker threads")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_P5_DIR)
    parser.add_argument("--prior-exp3-cache", type=Path, default=None)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    urls = [u.strip() for u in args.base_urls.split(",") if u.strip()] if args.base_urls else None
    run_experiment(
        exp_name=args.exp,
        split=args.split,
        dry_run=args.dry_run,
        limit=args.limit,
        base_url=args.base_url,
        base_urls=urls,
        workers=args.workers,
        model=args.model,
        enable_thinking=args.enable_thinking,
        cache_path=args.cache_path,
        out_dir=args.out_dir,
        evaluate_after=args.evaluate,
        prior_exp3_cache=args.prior_exp3_cache,
    )


if __name__ == "__main__":
    main()
