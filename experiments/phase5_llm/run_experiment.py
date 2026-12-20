"""CLI runner for CLARITY Phase 5 controlled LLM experiments (supports --dry-run on CPU)."""
from __future__ import annotations

import argparse
import sys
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
    votes = []
    for m, disp in BASE9_DISPLAY:
        votes.append(f"{disp}={LABELS[int(row[f'pred__{m}'])]}")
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


def run_experiment(
    exp_name: str,
    split: str = "dev",
    dry_run: bool = False,
    limit: int | None = None,
    base_url: str = DEFAULT_BASE_URL,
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

    effective_model = "mock-dry-run" if dry_run else model
    client = MockDryRunClient(model=effective_model) if dry_run else VLLMClient(
        base_url=base_url, model=model, enable_thinking=enable_thinking
    )
    cpath = cache_path or (CACHE_P5_DIR / f"{exp_name}_{split}_{effective_model.replace('/', '_')}.jsonl")
    cache = JSONLCache(cpath)

    # Optional prior evidence lookup for exp5_judge
    prior_by_row: dict[int, dict[str, Any]] = {}
    if exp_name == "exp5_judge" and prior_exp3_cache and prior_exp3_cache.exists():
        p_cache = JSONLCache(prior_exp3_cache)
        for rec in p_cache.all_records():
            for item in rec.get("row_predictions", []):
                prior_by_row[int(item["row_idx"])] = item

    n_done = 0
    n_skipped = 0
    if exp_name == "exp1_direct":
        rows_iter = [sq for t in turns for sq in t["subqs"]]
        turn_map = {sq["row_idx"]: t for t in turns for sq in t["subqs"]}
        rf = get_response_format(exp_name)
        for sq in rows_iter:
            ridx = sq["row_idx"]
            t = turn_map[ridx]
            msgs = build_exp1_messages(sq["question"], t["interview_question"], t["interview_answer"])
            ph = prompt_hash(msgs)
            uid = f"row_{ridx}"
            ckey = cache.make_key(exp_name, effective_model, split, uid, ph)
            if cache.get(ckey) is not None:
                n_skipped += 1
                continue
            res = client.complete_json(msgs, rf)
            val = validate_single_prediction(res["parsed"])
            val["row_idx"] = ridx
            cache.put({
                "cache_key": ckey,
                "exp_name": exp_name,
                "model": effective_model,
                "split": split,
                "unit_id": uid,
                "turn_id": int(t["turn_id"]),
                "prompt_hash": ph,
                "n_calls": 1,
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "latency_ms": res["latency_ms"],
                "row_predictions": [val],
            })
            n_done += 1
    else:
        for t in turns:
            tid = str(t["turn_id"])
            uid = f"turn_{tid}"
            if exp_name == "exp2_joint":
                msgs = build_exp2_messages(t)
                rf = get_response_format(exp_name)
                ph = prompt_hash(msgs)
                ckey = cache.make_key(exp_name, effective_model, split, uid, ph)
                if cache.get(ckey) is not None:
                    n_skipped += 1
                    continue
                res = client.complete_json(msgs, rf)
                preds = validate_turn_predictions(res["parsed"], len(t["subqs"]), t["interview_answer"], require_evidence=False)
                n_calls = 1
                ptok, ctok, lat = res["prompt_tokens"], res["completion_tokens"], res["latency_ms"]
            elif exp_name == "exp3_evidence":
                msgs = build_exp3_messages(t)
                rf = get_response_format(exp_name)
                ph = prompt_hash(msgs)
                ckey = cache.make_key(exp_name, effective_model, split, uid, ph)
                if cache.get(ckey) is not None:
                    n_skipped += 1
                    continue
                res = client.complete_json(msgs, rf)
                preds = validate_turn_predictions(res["parsed"], len(t["subqs"]), t["interview_answer"], require_evidence=True)
                n_calls = 1
                ptok, ctok, lat = res["prompt_tokens"], res["completion_tokens"], res["latency_ms"]
            elif exp_name == "exp5_judge":
                bsums = [_format_base_model_summary(df.loc[df["row_idx"] == sq["row_idx"]].iloc[0]) for sq in t["subqs"]]
                pe = [prior_by_row.get(sq["row_idx"], {}) for sq in t["subqs"]] if prior_by_row else None
                msgs = build_exp5_judge_messages(t, bsums, prior_evidence=pe)
                rf = get_response_format(exp_name)
                ph = prompt_hash(msgs)
                ckey = cache.make_key(exp_name, effective_model, split, uid, ph)
                if cache.get(ckey) is not None:
                    n_skipped += 1
                    continue
                res = client.complete_json(msgs, rf)
                preds = validate_turn_predictions(res["parsed"], len(t["subqs"]), t["interview_answer"], require_evidence=True)
                n_calls = 1
                ptok, ctok, lat = res["prompt_tokens"], res["completion_tokens"], res["latency_ms"]
            elif exp_name == "exp6_multirole":
                m1 = build_exp6_stage_messages("analyst", t)
                ph = prompt_hash(m1)
                ckey = cache.make_key(exp_name, effective_model, split, uid, ph)
                if cache.get(ckey) is not None:
                    n_skipped += 1
                    continue
                r1 = client.complete_json(m1, get_response_format(exp_name, "analyst"))
                m2 = build_exp6_stage_messages("extractor", t, stage_context=r1["parsed"])
                r2 = client.complete_json(m2, get_response_format(exp_name, "extractor"))
                ctx3 = {**r1["parsed"], **r2["parsed"]}
                m3 = build_exp6_stage_messages("judge", t, stage_context=ctx3)
                r3 = client.complete_json(m3, get_response_format(exp_name, "judge"))
                preds = validate_turn_predictions(r3["parsed"], len(t["subqs"]), t["interview_answer"], require_evidence=True)
                n_calls = 3
                ptok = r1["prompt_tokens"] + r2["prompt_tokens"] + r3["prompt_tokens"]
                ctok = r1["completion_tokens"] + r2["completion_tokens"] + r3["completion_tokens"]
                lat = r1["latency_ms"] + r2["latency_ms"] + r3["latency_ms"]
            else:
                raise ValueError(f"Unsupported exp_name: {exp_name}")

            for p, sq in zip(preds, t["subqs"]):
                p["row_idx"] = sq["row_idx"]
            cache.put({
                "cache_key": ckey,
                "exp_name": exp_name,
                "model": effective_model,
                "split": split,
                "unit_id": uid,
                "turn_id": int(t["turn_id"]),
                "prompt_hash": ph,
                "n_calls": n_calls,
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "latency_ms": round(lat, 1),
                "row_predictions": preds,
            })
            n_done += 1

    print(f"[{exp_name}] split={split} dry_run={dry_run} new={n_done} cached={n_skipped} cache={cpath}")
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
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_P5_DIR)
    parser.add_argument("--prior-exp3-cache", type=Path, default=None)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    run_experiment(
        exp_name=args.exp,
        split=args.split,
        dry_run=args.dry_run,
        limit=args.limit,
        base_url=args.base_url,
        model=args.model,
        enable_thinking=args.enable_thinking,
        cache_path=args.cache_path,
        out_dir=args.out_dir,
        evaluate_after=args.evaluate,
        prior_exp3_cache=args.prior_exp3_cache,
    )


if __name__ == "__main__":
    main()
