"""GOAL 3C: Standalone single-GPU Eval 237 inference runner for Qwen3.5-9B.

Strictly uses blind Eval inputs (`load_eval_inputs_blind`), exact Phase 5 prompts/schemas/decoding
(`think=False`, `temperature=0.0`, `top_p=1.0`, `seed=42`), and leaves Track 0-3 Eval-gold guards untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_final"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))

from common_final import (  # noqa: E402
    CACHE_FINAL_DIR,
    OUT_FINAL_DIR,
    ensure_final_dirs,
    load_eval_inputs_blind,
    sha256_file,
)
from config import DEFAULT_MODEL, DEFAULT_MODEL_REVISION, DEFAULT_SEED, DEFAULT_TEMPERATURE, DEFAULT_TOP_P  # noqa: E402
from prompts import (  # noqa: E402
    build_exp1_messages,
    build_exp3_messages,
    group_turns_for_inference,
    prompt_hash,
)
from run_experiment import _dynamic_max_tokens  # noqa: E402
from schemas import get_response_format, validate_single_prediction, validate_turn_predictions  # noqa: E402
from vllm_client import JSONLCache, VLLMClient  # noqa: E402


def run_eval_exp(
    exp_name: str,
    base_url: str,
    model: str = DEFAULT_MODEL,
    workers: int = 4,
    limit: int | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    assert exp_name in ("exp3_evidence", "exp1_direct"), f"Unsupported Eval exp: {exp_name}"
    ensure_final_dirs()
    df = load_eval_inputs_blind()
    turns = group_turns_for_inference(df)
    if limit is not None:
        if exp_name == "exp1_direct":
            turns = group_turns_for_inference(df.iloc[:limit].copy())
        else:
            turns = turns[:limit]

    cache_path = CACHE_FINAL_DIR / f"{exp_name}_eval_{model.replace('/', '_')}.jsonl"
    cache = JSONLCache(cache_path)
    client = VLLMClient(base_url=base_url, model=model, api_key=api_key, timeout=240, enable_thinking=False)

    pending: list[dict[str, Any]] = []
    n_skipped = 0
    if exp_name == "exp1_direct":
        rf = get_response_format("exp1_direct")
        turn_map = {sq["row_idx"]: t for t in turns for sq in t["subqs"]}
        for sq in [s for t in turns for s in t["subqs"]]:
            ridx = sq["row_idx"]
            t = turn_map[ridx]
            msgs = build_exp1_messages(sq["question"], t["interview_question"], t["interview_answer"])
            ph = prompt_hash(msgs)
            uid = f"row_{ridx}"
            ckey = cache.make_key(exp_name, model, "eval", uid, ph, enable_thinking=False)
            if cache.get(ckey) is not None:
                n_skipped += 1
            else:
                pending.append({
                    "kind": "single",
                    "ckey": ckey,
                    "uid": uid,
                    "turn_id": int(t["turn_id"]),
                    "row_idx": ridx,
                    "msgs": msgs,
                    "rf": rf,
                    "ph": ph,
                })
    else:
        rf = get_response_format("exp3_evidence")
        for t in turns:
            tid = int(t["turn_id"])
            uid = f"turn_{tid}"
            msgs = build_exp3_messages(t)
            ph = prompt_hash(msgs)
            ckey = cache.make_key(exp_name, model, "eval", uid, ph, enable_thinking=False)
            if cache.get(ckey) is not None:
                n_skipped += 1
            else:
                pending.append({
                    "kind": "turn",
                    "ckey": ckey,
                    "uid": uid,
                    "turn_id": tid,
                    "turn": t,
                    "msgs": msgs,
                    "rf": rf,
                    "ph": ph,
                })

    print(f"[EVAL-QWEN] exp={exp_name} total_pending={len(pending)} cached_skipped={n_skipped} url={base_url} workers={workers}", flush=True)

    def _exec(task: dict[str, Any]) -> dict[str, Any]:
        if task["kind"] == "single":
            mt = _dynamic_max_tokens(1, False, task["msgs"])
            res = client.complete_json(
                task["msgs"],
                task["rf"],
                temperature=DEFAULT_TEMPERATURE,
                top_p=DEFAULT_TOP_P,
                seed=DEFAULT_SEED,
                max_tokens=mt,
                max_retries=3,
                validator_fn=validate_single_prediction,
            )
            val = res["validated"] if res.get("validated") is not None else validate_single_prediction(res["parsed"])
            val["row_idx"] = task["row_idx"]
            return {
                "cache_key": task["ckey"],
                "exp_name": exp_name,
                "model": model,
                "model_revision": DEFAULT_MODEL_REVISION,
                "split": "eval",
                "unit_id": task["uid"],
                "turn_id": task["turn_id"],
                "prompt_hash": task["ph"],
                "enable_thinking": False,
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
            return validate_turn_predictions(payload, n_q, ans_txt, require_evidence=True)

        mt = _dynamic_max_tokens(n_q, False, task["msgs"])
        res = client.complete_json(
            task["msgs"],
            task["rf"],
            temperature=DEFAULT_TEMPERATURE,
            top_p=DEFAULT_TOP_P,
            seed=DEFAULT_SEED,
            max_tokens=mt,
            max_retries=3,
            validator_fn=_val_turn,
        )
        preds = res["validated"] if res.get("validated") is not None else _val_turn(res["parsed"])
        # Attach exact row_idx per q_idx
        by_qi = {sq["q_idx"]: sq["row_idx"] for sq in t["subqs"]}
        for item in preds:
            item["row_idx"] = int(by_qi[int(item["q_idx"])])
        return {
            "cache_key": task["ckey"],
            "exp_name": exp_name,
            "model": model,
            "model_revision": DEFAULT_MODEL_REVISION,
            "split": "eval",
            "unit_id": task["uid"],
            "turn_id": task["turn_id"],
            "prompt_hash": task["ph"],
            "enable_thinking": False,
            "n_calls": 1,
            "reasoning_chars": int(res.get("reasoning_chars", 0)),
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "latency_ms": res["latency_ms"],
            "row_predictions": preds,
        }

    t0 = time.monotonic()
    failures: list[dict[str, str]] = []
    done = 0
    if pending:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {ex.submit(_exec, task): task for task in pending}
            for fut in as_completed(futs):
                task = futs[fut]
                try:
                    rec = fut.result()
                    cache.put(rec)
                    done += 1
                    if done % 25 == 0 or done == len(pending):
                        el = time.monotonic() - t0
                        print(f"  [{exp_name}] {done}/{len(pending)} done ({el:.1f}s)", flush=True)
                except Exception as exc:
                    failures.append({"unit_id": task["uid"], "error": str(exc)[:300]})
                    print(f"  [ERROR] {exp_name} {task['uid']}: {exc}", flush=True)

    # Summarize coverage & measured tokens
    recs = cache.all_records()
    seen_rows = set()
    pt_sum = ct_sum = lat_sum = 0.0
    qg_hits = qg_tot = 0
    for rec in recs:
        if rec.get("exp_name") != exp_name or rec.get("split") != "eval":
            continue
        pt_sum += float(rec.get("prompt_tokens", 0))
        ct_sum += float(rec.get("completion_tokens", 0))
        lat_sum += float(rec.get("latency_ms", 0))
        for item in rec.get("row_predictions", []):
            seen_rows.add(int(item["row_idx"]))
            if "quote_grounded" in item:
                qg_tot += 1
                qg_hits += int(bool(item["quote_grounded"]))

    summary = {
        "exp_name": exp_name,
        "model": model,
        "model_revision": DEFAULT_MODEL_REVISION,
        "enable_thinking": False,
        "temperature": DEFAULT_TEMPERATURE,
        "top_p": DEFAULT_TOP_P,
        "seed": DEFAULT_SEED,
        "cache_path": str(cache_path.relative_to(ROOT)),
        "cache_sha256": sha256_file(cache_path) if cache_path.exists() else "",
        "n_units_cached": len(recs),
        "n_rows_covered": len(seen_rows),
        "expected_rows": int(len(df) if limit is None else len(seen_rows)),
        "n_failures": len(failures),
        "failures": failures,
        "prompt_tokens_total": int(pt_sum),
        "completion_tokens_total": int(ct_sum),
        "latency_ms_sum": round(lat_sum, 1),
        "wall_sec_this_run": round(time.monotonic() - t0, 1),
        "quote_grounded_hits": qg_hits,
        "quote_grounded_total": qg_tot,
        "quote_grounded_rate": round(qg_hits / qg_tot, 4) if qg_tot else None,
        "eval_gold_accessed": False,
    }
    if limit is None:
        meta_path = OUT_FINAL_DIR / f"eval_qwen_{exp_name}_stats.json"
        meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[EVAL-QWEN SUMMARY] {json.dumps({k: v for k, v in summary.items() if k != 'failures'})}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["exp3_evidence", "exp1_direct", "both"], default="both")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    exps = ["exp3_evidence", "exp1_direct"] if args.exp == "both" else [args.exp]
    for ex in exps:
        res = run_eval_exp(ex, base_url=args.base_url, model=args.model, workers=args.workers, limit=args.limit, api_key=args.api_key)
        if args.limit is None and (res["n_rows_covered"] != 237 or res["n_failures"] > 0):
            raise RuntimeError(f"Incomplete Eval run for {ex}: covered={res['n_rows_covered']}/237, failures={res['n_failures']}")


if __name__ == "__main__":
    main()
