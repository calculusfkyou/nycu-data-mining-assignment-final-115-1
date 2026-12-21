"""GOAL 4F: Build representative 8-10 case error casebook (`outputs/phase6_final/error_casebook.csv`).

Uses short license-safe excerpts (<=110 chars) + UID, probabilities, gold, and concise diagnostic explanation.
Covers all 7 required archetypes:
  1. Same answer, different sub-questions with different gold labels (strict_mixed)
  2. Encoder (E1) right, LLM (E2/E3) wrong
  3. LLM (E2/E3) right, Encoder (E1) wrong
  4. Qwen Evidence successfully grounding sub-question-specific quote
  5. F4b successfully integrating experts (rescuing E1 and/or F1)
  6. F4b erroneously overturning a correct E1/F1 prediction
  7. Hard unanimous-wrong case where all experts fail
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_final"))
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))

from common_final import LABELS, OUT_FINAL_DIR, PORTABLE_DIR, ensure_final_dirs  # noqa: E402
from data_loader import load_unified_data  # noqa: E402


def _short(s: object, n: int = 105) -> str:
    txt = " ".join(str("" if s is None else s).split())
    return txt[:n] + ("..." if len(txt) > n else "")


def _fmt_p(row: pd.Series, prefix: str) -> str:
    return f"[{row[f'{prefix}__cr']:.2f},{row[f'{prefix}__amb']:.2f},{row[f'{prefix}__cnr']:.2f}]"


def _pred(row: pd.Series, prefix: str) -> int:
    return int(np.argmax([row[f"{prefix}__cr"], row[f"{prefix}__amb"], row[f"{prefix}__cnr"]]))


def main() -> None:
    ensure_final_dirs()
    data = load_unified_data()
    dv = data.dv.reset_index(drop=True)
    dv_ev = data.dv_evid.reset_index(drop=True)
    probs = pd.read_csv(PORTABLE_DIR / "dev_probs_locked.csv").reset_index(drop=True)
    assert len(dv) == len(probs) == 308

    y = dv["gold_3class_idx"].to_numpy(int)
    p_e1 = np.array([_pred(probs.iloc[i], "M3a_sg43_d0_avg_raw") for i in range(len(dv))])
    p_e2 = np.array([_pred(probs.iloc[i], "E2u_llama_concepts_lr") for i in range(len(dv))])
    p_e3 = np.array([_pred(probs.iloc[i], "E3u_qwen_evid_sib_lr") for i in range(len(dv))])
    p_f1 = np.array([_pred(probs.iloc[i], "F1_avg_3exp_E1_E2_E3") for i in range(len(dv))])
    p_f4 = np.array([_pred(probs.iloc[i], "F4b_lr_stack_expert_probs") for i in range(len(dv))])
    p_ac = np.array([_pred(probs.iloc[i], "our_arch_c_nested_clean") for i in range(len(dv))])

    c_e1 = p_e1 == y
    c_e2 = p_e2 == y
    c_e3 = p_e3 == y
    c_f1 = p_f1 == y
    c_f4 = p_f4 == y

    cases: list[dict[str, Any]] = []
    used_idx: set[int] = set()

    def _add(idx: int, archetype: str, note: str) -> None:
        if idx in used_idx:
            return
        used_idx.add(idx)
        r_d = dv.iloc[idx]
        r_e = dv_ev.iloc[idx]
        r_p = probs.iloc[idx]
        cases.append({
            "case_id": f"C{len(cases)+1:02d}",
            "split": "dev_308",
            "uid": str(r_p["uid"]),
            "is_disjoint_url": int(r_p["is_disjoint_url"]),
            "turn_size": int(r_d["turn_size"]),
            "archetype": archetype,
            "gold_label": LABELS[int(y[idx])],
            "e1_pred": LABELS[int(p_e1[idx])],
            "e1_probs": _fmt_p(r_p, "M3a_sg43_d0_avg_raw"),
            "e2_pred": LABELS[int(p_e2[idx])],
            "e2_probs": _fmt_p(r_p, "E2u_llama_concepts_lr"),
            "e3_pred": LABELS[int(p_e3[idx])],
            "e3_probs": _fmt_p(r_p, "E3u_qwen_evid_sib_lr"),
            "f1_pred": LABELS[int(p_f1[idx])],
            "f1_probs": _fmt_p(r_p, "F1_avg_3exp_E1_E2_E3"),
            "f4b_pred": LABELS[int(p_f4[idx])],
            "f4b_probs": _fmt_p(r_p, "F4b_lr_stack_expert_probs"),
            "arch_c_pred": LABELS[int(p_ac[idx])],
            "qwen_sufficiency": str(r_e["evidence_sufficiency"]),
            "qwen_quote_grounded": int(bool(r_e["quote_grounded"])),
            "question_excerpt": _short(r_d["question"], 100),
            "quote_excerpt": _short(r_e["answer_evidence_quote"], 95),
            "explanation": note,
        })

    # 1. Same answer, different sub-questions with different gold labels (a pair!)
    mixed_tks = dv.loc[dv["strict_mixed"], "turn_key"].unique()
    chosen_pair = None
    for tk in mixed_tks:
        idxs = np.flatnonzero((dv["turn_key"] == tk).to_numpy())
        if len(idxs) == 2 and c_f4[idxs].all() and (not c_e1[idxs].all()):
            chosen_pair = idxs
            break
    if chosen_pair is None:
        for tk in mixed_tks:
            idxs = np.flatnonzero((dv["turn_key"] == tk).to_numpy())
            if len(idxs) == 2:
                chosen_pair = idxs
                break
    if chosen_pair is not None:
        _add(int(chosen_pair[0]), "1_same_answer_diff_subq_pair_A",
             "Same interview answer paired with sub-question B; different gold clarity labels within the same turn.")
        _add(int(chosen_pair[1]), "1_same_answer_diff_subq_pair_B",
             "Paired with case C01 (identical answer); demonstrates why sub-question-specific evidence is essential.")

    # 2. Encoder (E1) right, BOTH LLMs (E2 & E3) wrong
    cand = np.flatnonzero(c_e1 & ~c_e2 & ~c_e3)
    if len(cand) > 0:
        _add(int(cand[0]), "2_encoder_right_llms_wrong",
             "Fine-tuned encoder E1 predicts correctly while both Llama (E2) and Qwen (E3) miss.")

    # 3. LLM right, Encoder (E1) wrong (prefer both E2 & E3 right and F4b rescuing)
    cand = np.flatnonzero(~c_e1 & c_e2 & c_e3 & c_f4)
    if len(cand) == 0:
        cand = np.flatnonzero(~c_e1 & (c_e2 | c_e3) & c_f4)
    if len(cand) > 0:
        _add(int(cand[0]), "3_llm_right_encoder_wrong",
             "E1 fails while LLM expert(s) capture the true clarity signal; F4b follows LLM evidence to correct prediction.")

    # 4. Qwen Evidence successfully grounding sub-question-specific quote (grounded=1, E3 right, E1 wrong)
    qg_arr = dv_ev["quote_grounded"].astype(int).to_numpy()
    cand = np.flatnonzero((qg_arr == 1) & (dv["strict_mixed"].to_numpy()) & c_e3 & ~c_e1 & np.array([i not in used_idx for i in range(len(dv))]))
    if len(cand) == 0:
        cand = np.flatnonzero((qg_arr == 1) & c_e3 & np.array([i not in used_idx for i in range(len(dv))]))
    if len(cand) > 0:
        _add(int(cand[0]), "4_qwen_evidence_grounded_subq",
             "Verbatim grounded quote extracted by Qwen3.5-9B aligns directly with the target sub-question slot.")

    # 5. F4b rescues F1 and E1
    cand = np.flatnonzero(c_f4 & ~c_f1 & ~c_e1 & np.array([i not in used_idx for i in range(len(dv))]))
    if len(cand) == 0:
        cand = np.flatnonzero(c_f4 & ~c_f1 & np.array([i not in used_idx for i in range(len(dv))]))
    if len(cand) > 0:
        _add(int(cand[0]), "5_f4b_rescues_f1_and_e1",
             "Learned 9x3 LR stacking in F4b integrates correlated expert probabilities to beat equal-average F1.")

    # 6. F4b erroneously overturns a correct E1 or F1 prediction
    cand = np.flatnonzero(~c_f4 & c_e1 & c_f1 & np.array([i not in used_idx for i in range(len(dv))]))
    if len(cand) == 0:
        cand = np.flatnonzero(~c_f4 & (c_e1 | c_f1) & np.array([i not in used_idx for i in range(len(dv))]))
    if len(cand) > 0:
        _add(int(cand[0]), "6_f4b_harmful_override",
             "Stacking meta-learner over-corrects and flips a correct E1/F1 prediction into an error.")

    # 7. Hard unanimous-wrong case (E1, E2, E3, F1, F4b all wrong)
    cand = np.flatnonzero(~c_e1 & ~c_e2 & ~c_e3 & ~c_f1 & ~c_f4 & np.array([i not in used_idx for i in range(len(dv))]))
    if len(cand) > 0:
        # Prefer minority class CNR if present
        cnr_cand = [i for i in cand if y[i] == 2]
        pick = cnr_cand[0] if cnr_cand else cand[0]
        _add(int(pick), "7_all_experts_wrong_hard",
             "Unanimous failure across E1, E2, E3, F1, and F4b — likely subtle pragmatic boundary or annotator ambiguity.")

    # Extra high-signal CNR case if available
    cand = np.flatnonzero((y == 2) & ~c_e1 & c_f4 & np.array([i not in used_idx for i in range(len(dv))]))
    if len(cand) > 0:
        _add(int(cand[0]), "8_minority_cnr_rescue",
             "Minority Clear Non-Reply example rescued from E1 miss by multi-expert fusion.")

    out_df = pd.DataFrame(cases)
    out_df.to_csv(OUT_FINAL_DIR / "error_casebook.csv", index=False)
    print(f"[CASEBOOK] Saved {len(out_df)} representative cases -> outputs/phase6_final/error_casebook.csv")
    print(out_df[["case_id", "uid", "archetype", "gold_label", "e1_pred", "e2_pred", "e3_pred", "f1_pred", "f4b_pred"]].to_string(index=False))


if __name__ == "__main__":
    main()
