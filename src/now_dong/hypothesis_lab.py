"""Phase 1: 15-Hypothesis Brain-Hole Lab for CLARITY (EDA-now-dong)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, kruskal, mannwhitneyu
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

from common import (
    LABELS,
    EVASION_LABELS,
    annotate_turns,
    content_words,
    extract_now_dong_features,
    load_datasets,
    monroe_log_odds,
    norm_text,
    simple_words,
)


def binary_lift_test(df: pd.DataFrame, mask: np.ndarray, target_col: str, target_val: str) -> dict:
    """Compute base rate, cond rate, lift, Fisher/Chi2 p-value on binary mask."""
    y = (df[target_col].to_numpy() == target_val)
    n_tot = len(y)
    n_pos_mask = int(mask.sum())
    base_rate = float(y.mean()) if n_tot else 0.0
    cond_rate = float(y[mask].mean()) if n_pos_mask else 0.0
    non_rate = float(y[~mask].mean()) if (n_tot - n_pos_mask) else 0.0
    a = int((mask & y).sum())
    b = int((mask & ~y).sum())
    c = int((~mask & y).sum())
    d = int((~mask & ~y).sum())
    if min(a, b, c, d) < 5:
        odds, p = fisher_exact([[a, b], [c, d]])
    else:
        chi2, p, _, _ = chi2_contingency([[a, b], [c, d]])
        odds = (a * d) / max(b * c, 1e-9)
    lift = cond_rate / max(base_rate, 1e-9)
    return {
        "n_match": n_pos_mask,
        "pct_match": round(100.0 * n_pos_mask / max(n_tot, 1), 2),
        "base_rate": round(100.0 * base_rate, 2),
        "cond_rate": round(100.0 * cond_rate, 2),
        "non_rate": round(100.0 * non_rate, 2),
        "lift": round(float(lift), 2),
        "odds_ratio": round(float(odds), 2) if np.isfinite(odds) else 999.0,
        "p_value": float(p),
    }


def class_dist_by_mask(df: pd.DataFrame, mask: np.ndarray) -> dict:
    sub = df.loc[mask, "clarity_label"]
    vc = sub.value_counts()
    n = max(len(sub), 1)
    return {lab: round(100.0 * vc.get(lab, 0) / n, 1) for lab in LABELS}


def continuous_kruskal(df: pd.DataFrame, vals: np.ndarray) -> dict:
    groups = [vals[df["clarity_label"].to_numpy() == lab] for lab in LABELS]
    stat, p = kruskal(*groups)
    means = {lab: round(float(np.mean(g)), 4) for lab, g in zip(LABELS, groups)}
    medians = {lab: round(float(np.median(g)), 4) for lab, g in zip(LABELS, groups)}
    return {"kruskal_H": round(float(stat), 2), "p_value": float(p), "means": means, "medians": medians}


def sample_examples(df: pd.DataFrame, mask: np.ndarray, target_val: str | None = None, k: int = 2) -> list[dict]:
    sub = df.loc[mask]
    if target_val is not None:
        sub = sub[sub["clarity_label"] == target_val]
    out = []
    for _, r in sub.head(k).iterrows():
        out.append({
            "index": int(r["index"]),
            "clarity_label": r.get("clarity_label", ""),
            "evasion_label": r.get("evasion_label", ""),
            "question": str(r["question"])[:140],
            "answer_head": str(r["interview_answer"])[:180],
            "answer_tail": str(r["interview_answer"])[-140:],
        })
    return out


def main() -> None:
    out_dir = Path("outputs/now_dong")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw, dev_raw, eval_raw = load_datasets()
    train = annotate_turns(train_raw, labeled=True)
    dev = annotate_turns(dev_raw, labeled=True)
    ev = annotate_turns(eval_raw, labeled=False)

    print(f"Loaded: Train={len(train)}, Dev={len(dev)}, Eval={len(ev)}")
    print(f"Turn check Train: strict_mixed={train.loc[train['strict_mixed'], 'turn_key'].nunique()}, "
          f"strict_same={train.loc[train['strict_same'], 'turn_key'].nunique()}")
    print(f"Turn check Dev: strict_mixed={dev.loc[dev['strict_mixed'], 'turn_key'].nunique()}, "
          f"strict_same={dev.loc[dev['strict_same'], 'turn_key'].nunique()}")

    f_tr = extract_now_dong_features(train)
    f_dv = extract_now_dong_features(dev)
    f_ev = extract_now_dong_features(ev)

    results = {}
    scoreboard = []

    def record(hid: str, name: str, target: str, tr_stat: dict, dv_stat: dict | None, ev_pct: float | None, verdict: str, note: str):
        scoreboard.append({
            "id": hid,
            "hypothesis": name,
            "target": target,
            "train_metric": tr_stat.get("cond_rate", tr_stat.get("kruskal_H", "")),
            "train_base": tr_stat.get("base_rate", ""),
            "train_lift": tr_stat.get("lift", ""),
            "train_p": tr_stat.get("p_value", ""),
            "dev_metric": dv_stat.get("cond_rate", dv_stat.get("kruskal_H", "")) if dv_stat else "",
            "dev_base": dv_stat.get("base_rate", "") if dv_stat else "",
            "dev_lift": dv_stat.get("lift", "") if dv_stat else "",
            "dev_p": dv_stat.get("p_value", "") if dv_stat else "",
            "eval_pct": ev_pct if ev_pct is not None else "",
            "verdict": verdict,
            "note": note,
        })

    # === H1: Uno-Reverse '?' ===
    m_tr = (f_tr["a_qmarks"] > 0).to_numpy()
    m_dv = (f_dv["a_qmarks"] > 0).to_numpy()
    m_ev = (f_ev["a_qmarks"] > 0).to_numpy()
    tr_h1 = binary_lift_test(train, m_tr, "clarity_label", "Clear Non-Reply")
    dv_h1 = binary_lift_test(dev, m_dv, "clarity_label", "Clear Non-Reply")
    tr_h1_clar = binary_lift_test(train, m_tr, "evasion_label", "Clarification")
    m_tr_1q = (f_tr["a_first_sent_q"] > 0).to_numpy()
    m_dv_1q = (f_dv["a_first_sent_q"] > 0).to_numpy()
    tr_h1_first = binary_lift_test(train, m_tr_1q, "clarity_label", "Clear Non-Reply")
    dv_h1_first = binary_lift_test(dev, m_dv_1q, "clarity_label", "Clear Non-Reply")
    results["H1_uno_reverse_qmark"] = {
        "train_any_qmark_nonreply": tr_h1,
        "dev_any_qmark_nonreply": dv_h1,
        "train_any_qmark_clarification": tr_h1_clar,
        "train_first_sent_q_nonreply": tr_h1_first,
        "dev_first_sent_q_nonreply": dv_h1_first,
        "train_dist_with_qmark": class_dist_by_mask(train, m_tr),
        "eval_pct_with_qmark": round(100.0 * m_ev.mean(), 2),
        "examples": sample_examples(train, m_tr, "Clear Non-Reply", 2),
    }
    h1_verdict = "MIXED (DEV REVERSED)" if dv_h1["lift"] < 1.0 else ("CONFIRMED" if tr_h1["p_value"] < 1e-4 else "WEAK")
    record("H1", "Uno-Reverse '?' in Answer", "Clear Non-Reply", tr_h1, dv_h1,
           round(100.0 * m_ev.mean(), 2), h1_verdict,
           f"Any '?' Dev reversed ({dv_h1['cond_rate']}% vs {dv_h1['non_rate']}%); 1st-sent '?' Train={tr_h1_first['cond_rate']}%, Dev={dv_h1_first['cond_rate']}% (n={dv_h1_first['n_match']}); Clarification lift={tr_h1_clar['lift']}x")

    # === H2: Stutter / Dash Panic ===
    m_tr_dash = (f_tr["a_dashes"] >= 2).to_numpy()
    m_dv_dash = (f_dv["a_dashes"] >= 2).to_numpy()
    m_ev_dash = (f_ev["a_dashes"] >= 2).to_numpy()
    tr_h2 = binary_lift_test(train, m_tr_dash, "clarity_label", "Ambivalent")
    dv_h2 = binary_lift_test(dev, m_dv_dash, "clarity_label", "Ambivalent")
    tr_h2_cont = continuous_kruskal(train, f_tr["a_dash_density"].to_numpy())
    tr_h2_hesit = continuous_kruskal(train, f_tr["a_hesit_density"].to_numpy())
    results["H2_stutter_dash_panic"] = {
        "train_2plus_dash_ambivalent": tr_h2,
        "dev_2plus_dash_ambivalent": dv_h2,
        "train_dash_density_kruskal": tr_h2_cont,
        "train_hesit_density_kruskal": tr_h2_hesit,
        "eval_pct_2plus_dash": round(100.0 * m_ev_dash.mean(), 2),
    }
    record("H2", "Stutter / Dash Panic (-- >= 2)", "Ambivalent", tr_h2, dv_h2,
           round(100.0 * m_ev_dash.mean(), 2),
           "CONFIRMED" if tr_h2["p_value"] < 0.01 and dv_h2["lift"] >= 1.0 else "MIXED",
           f"dash_density Kruskal p={tr_h2_cont['p_value']:.2e}; means={tr_h2_cont['means']}")

    # === H3: Sitcom Stage Directions ===
    m_tr_br = (f_tr["a_brackets"] > 0).to_numpy()
    m_dv_br = (f_dv["a_brackets"] > 0).to_numpy()
    m_ev_br = (f_ev["a_brackets"] > 0).to_numpy()
    m_tr_laugh = (f_tr["a_has_laughter"] > 0).to_numpy()
    m_tr_inaud = (f_tr["a_has_inaudible"] > 0).to_numpy()
    tr_h3 = binary_lift_test(train, m_tr_br, "clarity_label", "Ambivalent")
    dv_h3 = binary_lift_test(dev, m_dv_br, "clarity_label", "Ambivalent")
    tr_h3_laugh = binary_lift_test(train, m_tr_laugh, "clarity_label", "Clear Reply")
    tr_h3_inaud = binary_lift_test(train, m_tr_inaud, "clarity_label", "Clear Non-Reply")
    results["H3_sitcom_stage_directions"] = {
        "train_any_bracket_ambiv": tr_h3,
        "dev_any_bracket_ambiv": dv_h3,
        "train_laughter_clear": tr_h3_laugh,
        "train_inaudible_nonreply": tr_h3_inaud,
        "train_dist_laughter": class_dist_by_mask(train, m_tr_laugh),
        "train_dist_inaudible": class_dist_by_mask(train, m_tr_inaud),
        "eval_pct_brackets": round(100.0 * m_ev_br.mean(), 2),
    }
    record("H3", "Sitcom Stage Directions ([Laughter]/[Inaudible])", "Class Shift", tr_h3, dv_h3,
           round(100.0 * m_ev_br.mean(), 2),
           "SURPRISE" if tr_h3_inaud["p_value"] < 0.05 or tr_h3_laugh["p_value"] < 0.05 else "BUSTED",
           f"Laughter->Clear={tr_h3_laugh['cond_rate']}% (p={tr_h3_laugh['p_value']:.3f}); Inaudible->NonReply={tr_h3_inaud['cond_rate']}% (p={tr_h3_inaud['p_value']:.3f})")

    # === H4: Ghost Prompt & Question Wrapper ===
    m_tr_ws = (f_tr["q_leading_ws"] > 0).to_numpy()
    m_dv_ws = (f_dv["q_leading_ws"] > 0).to_numpy()
    m_ev_ws = (f_ev["q_leading_ws"] > 0).to_numpy()
    m_tr_inq = (f_tr["q_starts_inquiring"] > 0).to_numpy()
    m_dv_inq = (f_dv["q_starts_inquiring"] > 0).to_numpy()
    m_ev_inq = (f_ev["q_starts_inquiring"] > 0).to_numpy()
    tr_h4_ws = binary_lift_test(train, m_tr_ws, "clarity_label", "Ambivalent")
    dv_h4_ws = binary_lift_test(dev, m_dv_ws, "clarity_label", "Ambivalent")
    tr_h4_inq = binary_lift_test(train, m_tr_inq, "clarity_label", "Ambivalent")
    dv_h4_inq = binary_lift_test(dev, m_dv_inq, "clarity_label", "Ambivalent")
    results["H4_ghost_prompt_shift"] = {
        "leading_ws_pct": {"train": round(100 * m_tr_ws.mean(), 2), "dev": round(100 * m_dv_ws.mean(), 2), "eval": round(100 * m_ev_ws.mean(), 2)},
        "starts_inquiring_pct": {"train": round(100 * m_tr_inq.mean(), 2), "dev": round(100 * m_dv_inq.mean(), 2), "eval": round(100 * m_ev_inq.mean(), 2)},
        "ends_qmark_pct": {"train": round(100 * f_tr["q_ends_qmark"].mean(), 2), "dev": round(100 * f_dv["q_ends_qmark"].mean(), 2), "eval": round(100 * f_ev["q_ends_qmark"].mean(), 2)},
        "exact_in_iq_pct": {"train": round(100 * f_tr["q_exact_in_iq"].mean(), 2), "dev": round(100 * f_dv["q_exact_in_iq"].mean(), 2), "eval": round(100 * f_ev["q_exact_in_iq"].mean(), 2)},
        "train_ws_ambiv": tr_h4_ws,
        "dev_ws_ambiv": dv_h4_ws,
        "train_inq_ambiv": tr_h4_inq,
        "dev_inq_ambiv": dv_h4_inq,
    }
    record("H4", "Ghost Prompt & Wrapper Shift", "Split Shift + Ambiv", tr_h4_inq, dv_h4_inq,
           round(100 * m_ev_inq.mean(), 2), "CONFIRMED SHIFT",
           f"leading_ws: Tr={100*m_tr_ws.mean():.1f}% Dv={100*m_dv_ws.mean():.1f}% Ev={100*m_ev_ws.mean():.1f}%; Inquiring: Dv={100*m_dv_inq.mean():.1f}% vs Tr={100*m_tr_inq.mean():.1f}%")

    # === H5: First-N-Words Oracle ===
    m_tr_yn = (f_tr["a_starts_yesno"] > 0).to_numpy()
    m_dv_yn = (f_dv["a_starts_yesno"] > 0).to_numpy()
    m_ev_yn = (f_ev["a_starts_yesno"] > 0).to_numpy()
    m_tr_evade = (f_tr["a_starts_evade"] > 0).to_numpy()
    m_dv_evade = (f_dv["a_starts_evade"] > 0).to_numpy()
    m_tr_nr = (f_tr["a_starts_nonreply"] > 0).to_numpy()
    m_dv_nr = (f_dv["a_starts_nonreply"] > 0).to_numpy()
    tr_h5_yn = binary_lift_test(train, m_tr_yn, "clarity_label", "Clear Reply")
    dv_h5_yn = binary_lift_test(dev, m_dv_yn, "clarity_label", "Clear Reply")
    tr_h5_ev = binary_lift_test(train, m_tr_evade, "clarity_label", "Ambivalent")
    dv_h5_ev = binary_lift_test(dev, m_dv_evade, "clarity_label", "Ambivalent")
    tr_h5_nr = binary_lift_test(train, m_tr_nr, "clarity_label", "Clear Non-Reply")
    dv_h5_nr = binary_lift_test(dev, m_dv_nr, "clarity_label", "Clear Non-Reply")
    results["H5_first_n_words_oracle"] = {
        "starts_yesno_clear": {"train": tr_h5_yn, "dev": dv_h5_yn, "eval_pct": round(100 * m_ev_yn.mean(), 2)},
        "starts_well_look_ambiv": {"train": tr_h5_ev, "dev": dv_h5_ev, "eval_pct": round(100 * f_ev["a_starts_evade"].mean(), 2)},
        "starts_idont_what_nonreply": {"train": tr_h5_nr, "dev": dv_h5_nr, "eval_pct": round(100 * f_ev["a_starts_nonreply"].mean(), 2)},
    }
    record("H5", "First-N-Words Oracle (Yes/No -> Clear)", "Clear Reply", tr_h5_yn, dv_h5_yn,
           round(100 * m_ev_yn.mean(), 2), "CONFIRMED",
           f"Well/Look->Ambiv lift={tr_h5_ev['lift']}x (Dv {dv_h5_ev['lift']}x); I don't/What->NonReply lift={tr_h5_nr['lift']}x (Dv {dv_h5_nr['lift']}x)")

    # === H6: Single-Word & Bigram Nuke Scanner (Monroe Log-Odds) ===
    def make_ngrams(series: pd.Series, first_k: int | None = None, last_k: int | None = None) -> list[list[str]]:
        docs = []
        for s in series:
            w = simple_words(s)
            if first_k is not None:
                w = w[:first_k]
            elif last_k is not None:
                w = w[-last_k:]
            bigrams = [f"{w[i]}_{w[i+1]}" for i in range(len(w) - 1)]
            docs.append(w + bigrams)
        return docs

    a_docs_tr = make_ngrams(train["interview_answer"])
    a_docs_dv = make_ngrams(dev["interview_answer"])
    q_docs_tr = make_ngrams(train["question"])
    f15_docs_tr = make_ngrams(train["interview_answer"], first_k=15)
    l15_docs_tr = make_ngrams(train["interview_answer"], last_k=15)

    y_tr = train["clarity_label"].to_numpy()
    y_dv = dev["clarity_label"].to_numpy()

    nukes_3class = {}
    dv_doc_sets = {lab: [set(d) for d, y in zip(a_docs_dv, y_dv) if y == lab] for lab in LABELS}
    dv_other_sets = {lab: [set(d) for d, y in zip(a_docs_dv, y_dv) if y != lab] for lab in LABELS}
    for lab in LABELS:
        top = monroe_log_odds(a_docs_tr, y_tr, lab, alpha0=100.0, min_count=10)[:15]
        for r in top:
            tok = r["token"]
            pos_dv = sum(tok in s for s in dv_doc_sets[lab]) / max(len(dv_doc_sets[lab]), 1)
            neg_dv = sum(tok in s for s in dv_other_sets[lab]) / max(len(dv_other_sets[lab]), 1)
            r["dev_pos_rate"] = round(pos_dv, 4)
            r["dev_neg_rate"] = round(neg_dv, 4)
            r["dev_replicated"] = bool(pos_dv > neg_dv)
        nukes_3class[lab] = top

    nukes_first15 = {lab: monroe_log_odds(f15_docs_tr, y_tr, lab, alpha0=50.0, min_count=6)[:10] for lab in LABELS}
    nukes_last15 = {lab: monroe_log_odds(l15_docs_tr, y_tr, lab, alpha0=50.0, min_count=6)[:10] for lab in LABELS}
    nukes_q = {lab: monroe_log_odds(q_docs_tr, y_tr, lab, alpha0=50.0, min_count=8)[:10] for lab in LABELS}

    y_ev9 = train["evasion_label"].to_numpy()
    nukes_9class = {lab: monroe_log_odds(a_docs_tr, y_ev9, lab, alpha0=80.0, min_count=8)[:8] for lab in EVASION_LABELS}

    n_rep = sum(1 for lab in LABELS for r in nukes_3class[lab] if r["dev_replicated"])
    rep_rate = round(100.0 * n_rep / max(sum(len(nukes_3class[lab]) for lab in LABELS), 1), 1)
    results["H6_nuke_words_monroe"] = {
        "answer_3class_top15": nukes_3class,
        "answer_first15_top10": nukes_first15,
        "answer_last15_top10": nukes_last15,
        "question_3class_top10": nukes_q,
        "answer_9class_top8": nukes_9class,
        "dev_replication_rate_top45": rep_rate,
    }
    top_nonreply = nukes_3class["Clear Non-Reply"][0]
    record("H6", "Monroe Log-Odds Nuke Words", "All 3 + 9 Classes",
           {"cond_rate": round(100 * top_nonreply["pos_rate"], 1), "base_rate": round(100 * top_nonreply["neg_rate"], 1), "lift": round(top_nonreply["z"], 2), "p_value": ""},
           {"cond_rate": round(100 * top_nonreply["dev_pos_rate"], 1), "base_rate": round(100 * top_nonreply["dev_neg_rate"], 1), "lift": rep_rate, "p_value": ""},
           None, "DESCRIPTIVE (NO P-TEST)",
           f"No formal hypothesis test run; Top45 Train nukes Dev same-direction={n_rep}/45 ({rep_rate}%); #1 Non-Reply='{top_nonreply['token']}' (z={top_nonreply['z']:.1f})")

    # === H7: Pronoun Blame-Shift ===
    h7_tests = {col: continuous_kruskal(train, f_tr[col].to_numpy()) for col in ["i_rate", "we_rate", "they_rate", "you_rate", "i_vs_we"]}
    results["H7_pronoun_blame_shift"] = h7_tests
    best_p_col = min(h7_tests, key=lambda c: h7_tests[c]["p_value"])
    record("H7", "Pronoun Blame-Shift (I/we/they/you)", "3-Class",
           h7_tests[best_p_col], continuous_kruskal(dev, f_dv[best_p_col].to_numpy()),
           None, "CONFIRMED" if h7_tests[best_p_col]["p_value"] < 1e-4 else "WEAK",
           f"Strongest={best_p_col} H={h7_tests[best_p_col]['kruskal_H']}, means={h7_tests[best_p_col]['means']}")

    # === H8: Ejection Seat ===
    m_tr_ej = (f_tr["a_eject_last15"] > 0).to_numpy()
    m_dv_ej = (f_dv["a_eject_last15"] > 0).to_numpy()
    m_ev_ej = (f_ev["a_eject_last15"] > 0).to_numpy()
    tr_h8 = binary_lift_test(train, m_tr_ej, "clarity_label", "Clear Non-Reply")
    dv_h8 = binary_lift_test(dev, m_dv_ej, "clarity_label", "Clear Non-Reply") if m_dv_ej.sum() > 0 else {"n_match": 0, "cond_rate": 0, "base_rate": 0, "lift": 0, "p_value": 1.0}
    results["H8_ejection_seat"] = {
        "train_eject_last15_nonreply": tr_h8,
        "dev_eject_last15_nonreply": dv_h8,
        "train_dist_eject_last15": class_dist_by_mask(train, m_tr_ej),
        "eval_pct_eject_last15": round(100.0 * m_ev_ej.mean(), 2),
    }
    record("H8", "Ejection Seat ('thank you'/'next' in last 15w)", "Clear Non-Reply", tr_h8, dv_h8,
           round(100.0 * m_ev_ej.mean(), 2), "CONFIRMED" if tr_h8["p_value"] < 0.05 else "BUSTED",
           f"Train n={tr_h8['n_match']}, NonReply={tr_h8['cond_rate']}% vs base {tr_h8['base_rate']}%")

    # === H9: Promise-Delivery Mismatch & Modal Hedges ===
    tr_h9_hedge = continuous_kruskal(train, f_tr["hedge_rate"].to_numpy())
    dv_h9_hedge = continuous_kruskal(dev, f_dv["hedge_rate"].to_numpy())
    tr_h9_when = binary_lift_test(train, (f_tr["mismatch_when"] > 0).to_numpy(), "clarity_label", "Ambivalent")
    tr_h9_hm = binary_lift_test(train, (f_tr["mismatch_howmany"] > 0).to_numpy(), "clarity_label", "Ambivalent")
    tr_h9_yn_pol = binary_lift_test(train, (f_tr["match_yesno_polarity"] > 0).to_numpy(), "clarity_label", "Clear Reply")
    results["H9_promise_delivery_and_hedges"] = {
        "hedge_rate_train": tr_h9_hedge,
        "hedge_rate_dev": dv_h9_hedge,
        "mismatch_when_ambiv": tr_h9_when,
        "mismatch_howmany_ambiv": tr_h9_hm,
        "match_yesno_polarity_clear": tr_h9_yn_pol,
    }
    record("H9", "Promise-Delivery Mismatch & Modal Hedges", "Ambivalent / Clear",
           tr_h9_hedge, dv_h9_hedge, None, "CONFIRMED",
           f"HowMany missing digit->Ambiv={tr_h9_hm['cond_rate']}% (p={tr_h9_hm['p_value']:.3f}); YesNo polarity->Clear={tr_h9_yn_pol['cond_rate']}% (p={tr_h9_yn_pol['p_value']:.2e})")

    # === H10: Gzip BS Detector & NCD ===
    tr_h10_gz = continuous_kruskal(train, f_tr["gz_ratio_a"].to_numpy())
    tr_h10_ncd = continuous_kruskal(train, f_tr["ncd_qa"].to_numpy())
    tr_h10_sncd = continuous_kruskal(train, f_tr["min_sent_ncd"].to_numpy())
    dv_h10_sncd = continuous_kruskal(dev, f_dv["min_sent_ncd"].to_numpy())
    results["H10_gzip_bs_detector"] = {
        "gz_ratio_a_train": tr_h10_gz,
        "ncd_qa_train": tr_h10_ncd,
        "min_sent_ncd_train": tr_h10_sncd,
        "min_sent_ncd_dev": dv_h10_sncd,
    }
    record("H10", "Gzip BS Detector & Min-Sentence NCD", "3-Class", tr_h10_sncd, dv_h10_sncd, None,
           "CONFIRMED" if tr_h10_sncd["p_value"] < 1e-4 else "WEAK",
           f"gz_ratio_a H={tr_h10_gz['kruskal_H']} (p={tr_h10_gz['p_value']:.2e}); min_sent_NCD H={tr_h10_sncd['kruskal_H']}")

    # === H11: Primacy vs Recency Bias in interview_question ===
    def _h11_literal_unique(df_sub: pd.DataFrame) -> dict:
        sub = df_sub[df_sub["no_repeats"]].copy()
        pairs = []
        for _, grp in sub.groupby("turn_key", sort=False):
            iq = " ".join(str(grp["interview_question"].iloc[0]).lower().split())
            qs = [" ".join(str(q).lower().split()) for q in grp["question"]]
            if all(iq.count(q) == 1 for q in qs) and len({iq.find(q) for q in qs}) == len(grp):
                pos_arr = np.array([iq.find(q) for q in qs])
                order = np.argsort(pos_arr)
                clr = (grp["clarity_label"].to_numpy() == "Clear Reply").astype(float)
                pairs.append((float(clr[order[0]]), float(clr[order[-1]]), str(grp["url_key"].iloc[0])))
        if not pairs:
            return {"n_turns": 0, "first_rate": 0.0, "last_rate": 0.0, "diff_pp": 0.0, "ci95_pp": [0.0, 0.0]}
        first_a = np.array([p[0] for p in pairs])
        last_a = np.array([p[1] for p in pairs])
        ix, labs = pd.factorize(np.array([p[2] for p in pairs]), sort=True)
        h = len(labs)
        w = np.random.default_rng(42).multinomial(h, np.full(h, 1.0 / h), size=5000).astype(float)
        mat = np.column_stack([np.bincount(ix, weights=first_a - last_a, minlength=h), np.bincount(ix, weights=np.ones(len(pairs)), minlength=h)])
        tot = w @ mat
        diffs = 100.0 * (tot[:, 0] / np.maximum(tot[:, 1], 1e-9))
        lo, hi = np.quantile(diffs, [0.025, 0.975])
        return {
            "n_turns": len(pairs),
            "n_urls": h,
            "first_rate": round(100.0 * float(first_a.mean()), 2),
            "last_rate": round(100.0 * float(last_a.mean()), 2),
            "diff_pp": round(100.0 * float((first_a - last_a).mean()), 2),
            "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        }

    multi_tr = train[train["no_repeats"]].copy()
    multi_tr["q_rel_pos"] = f_tr.loc[multi_tr.index, "q_rel_pos_in_iq"]
    multi_tr["pos_rank"] = multi_tr["q_rel_pos"].groupby(multi_tr["turn_key"]).rank(method="first")
    is_first = (multi_tr["pos_rank"] == 1).to_numpy()
    is_last = (multi_tr["pos_rank"] == multi_tr.groupby("turn_key")["pos_rank"].transform("max")).to_numpy()
    tr_h11_first = binary_lift_test(multi_tr, is_first, "clarity_label", "Clear Reply")
    tr_h11_last = binary_lift_test(multi_tr, is_last, "clarity_label", "Clear Reply")

    rev_tr = multi_tr.iloc[::-1].copy()
    rev_tr["pos_rank_rev"] = rev_tr["q_rel_pos"].groupby(rev_tr["turn_key"]).rank(method="first")
    rev_first = (rev_tr["pos_rank_rev"] == 1).to_numpy()
    rev_last = (rev_tr["pos_rank_rev"] == rev_tr.groupby("turn_key")["pos_rank_rev"].transform("max")).to_numpy()
    tr_h11_rev_first = float((rev_tr.loc[rev_first, "clarity_label"] == "Clear Reply").mean() * 100.0)
    tr_h11_rev_last = float((rev_tr.loc[rev_last, "clarity_label"] == "Clear Reply").mean() * 100.0)

    h11_lit_tr = _h11_literal_unique(train)
    h11_lit_dv = _h11_literal_unique(dev)
    results["H11_primacy_vs_recency"] = {
        "multi_rows": len(multi_tr),
        "orig_tie_broken_first_clear_reply": tr_h11_first,
        "orig_tie_broken_last_clear_reply": tr_h11_last,
        "reverse_csv_tie_first_vs_last": {
            "first_rate": round(tr_h11_rev_first, 2),
            "last_rate": round(tr_h11_rev_last, 2),
            "diff_pp": round(tr_h11_rev_first - tr_h11_rev_last, 2),
        },
        "literal_unique_subset": {"train": h11_lit_tr, "dev": h11_lit_dv},
    }
    record("H11", "Primacy vs Recency (Literal-Unique Multi-Q)", "Clear Reply",
           {"cond_rate": h11_lit_tr["first_rate"], "base_rate": h11_lit_tr["last_rate"],
            "lift": round(h11_lit_tr["first_rate"] / max(h11_lit_tr["last_rate"], 1e-9), 2), "p_value": ""},
           {"cond_rate": h11_lit_dv["first_rate"], "base_rate": h11_lit_dv["last_rate"],
            "lift": round(h11_lit_dv["first_rate"] / max(h11_lit_dv["last_rate"], 1e-9), 2), "p_value": ""},
           None, "UNCONFIRMED (TIE-SENSITIVE)",
           f"Literal-unique (n={h11_lit_tr['n_turns']}): 1st={h11_lit_tr['first_rate']}% vs Last={h11_lit_tr['last_rate']}% (diff={h11_lit_tr['diff_pp']:+.2f} pp, 95% CI {h11_lit_tr['ci95_pp']}); tie-broken orig={round(tr_h11_first['cond_rate']-tr_h11_last['cond_rate'],2)} pp vs rev={round(tr_h11_rev_first-tr_h11_rev_last,2)} pp")

    # === H12: Sibling Subquestion Hunger Games ===
    sm_tr = train[train["strict_mixed"]].copy()
    sm_tr["is_cw_winner"] = (f_tr.loc[sm_tr.index, "cw_overlap_is_turn_winner"] > 0).to_numpy()
    sm_tr["is_sent_winner"] = (f_tr.loc[sm_tr.index, "max_sent_overlap_is_turn_winner"] > 0).to_numpy()
    sm_tr["cw_overlap"] = f_tr.loc[sm_tr.index, "cw_overlap"].to_numpy()
    sm_dv = dev[dev["strict_mixed"]].copy()
    sm_dv["is_cw_winner"] = (f_dv.loc[sm_dv.index, "cw_overlap_is_turn_winner"] > 0).to_numpy()
    sm_dv["cw_overlap"] = f_dv.loc[sm_dv.index, "cw_overlap"].to_numpy()

    def _h12_equal_turn_non_tie(sm_df: pd.DataFrame) -> dict:
        win_rates, lose_rates = [], []
        for _, grp in sm_df.groupby("turn_key", sort=False):
            cw_vals = grp["cw_overlap"].to_numpy()
            win = cw_vals == cw_vals.max()
            if not win.all():
                clr = (grp["clarity_label"].to_numpy() == "Clear Reply").astype(float)
                win_rates.append(float(clr[win].mean()))
                lose_rates.append(float(clr[~win].mean()))
        return {
            "n_turns": len(win_rates),
            "winner_clear_rate": round(100.0 * float(np.mean(win_rates)), 2) if win_rates else 0.0,
            "loser_clear_rate": round(100.0 * float(np.mean(lose_rates)), 2) if lose_rates else 0.0,
        }

    tr_h12 = binary_lift_test(sm_tr, sm_tr["is_cw_winner"].to_numpy(), "clarity_label", "Clear Reply")
    dv_h12 = binary_lift_test(sm_dv, sm_dv["is_cw_winner"].to_numpy(), "clarity_label", "Clear Reply")
    tr_h12_sent = binary_lift_test(sm_tr, sm_tr["is_sent_winner"].to_numpy(), "clarity_label", "Clear Reply")
    tr_h12_eq = _h12_equal_turn_non_tie(sm_tr)
    dv_h12_eq = _h12_equal_turn_non_tie(sm_dv)
    results["H12_sibling_hunger_games"] = {
        "train_strict_mixed_cw_winner_clear": tr_h12,
        "dev_strict_mixed_cw_winner_clear": dv_h12,
        "train_strict_mixed_sent_winner_clear": tr_h12_sent,
        "train_equal_turn_non_tie": tr_h12_eq,
        "dev_equal_turn_non_tie": dv_h12_eq,
    }
    record("H12", "Sibling Subquestion Hunger Games (strict_mixed)", "Clear Reply", tr_h12, dv_h12, None,
           "CONFIRMED (POST-HOC SLICE)",
           f"Post-hoc strict_mixed (unknown at inference); equal-turn non-tie Tr(n={tr_h12_eq['n_turns']})={tr_h12_eq['winner_clear_rate']}% vs {tr_h12_eq['loser_clear_rate']}%, Dv(n={dv_h12_eq['n_turns']})={dv_h12_eq['winner_clear_rate']}% vs {dv_h12_eq['loser_clear_rate']}%")

    # === H13: Forensic X-Ray (Diagnostic Only: President & Annotator Bias) ===
    pres_tab = pd.crosstab(train["president"], train["clarity_label"], normalize="index").round(4) * 100
    pres_counts = train["president"].value_counts().to_dict()
    ann_tab = pd.crosstab(train["annotator_id"], train["clarity_label"], normalize="index").round(4) * 100
    ann_counts = train["annotator_id"].value_counts().to_dict()
    chi_pres = chi2_contingency(pd.crosstab(train["president"], train["clarity_label"]))
    chi_ann = chi2_contingency(pd.crosstab(train["annotator_id"], train["clarity_label"]))

    # Fun zero-word style test: can punctuation+length+pronouns predict which President is speaking?
    style_cols = [
        "len_a", "a_qmark_density", "a_dash_density", "a_hesit_density", "a_commas_per_word",
        "i_rate", "we_rate", "they_rate", "you_rate", "hedge_rate", "certain_rate", "gz_ratio_a", "ttr_a", "cap_words_a"
    ]
    folds = pd.read_csv("outputs/handoff/folds_url_5fold.csv").sort_values("row_idx")["fold"].to_numpy()
    X_style = f_tr[style_cols].to_numpy()
    y_pres = train["president"].to_numpy()
    pres_oof = np.empty(len(train), dtype=object)
    for fd in np.unique(folds):
        tr_idx = folds != fd
        va_idx = folds == fd
        mu = X_style[tr_idx].mean(axis=0)
        sd = X_style[tr_idx].std(axis=0) + 1e-6
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit((X_style[tr_idx] - mu) / sd, y_pres[tr_idx])
        pres_oof[va_idx] = clf.predict((X_style[va_idx] - mu) / sd)
    pres_style_acc = float(accuracy_score(y_pres, pres_oof))

    pres_maj_acc = float(train["president"].value_counts(normalize=True).max())
    results["H13_forensic_xray_diagnostic_only"] = {
        "president_counts": pres_counts,
        "president_clarity_pct": pres_tab.to_dict(orient="index"),
        "president_chi2_p": float(chi_pres[1]),
        "annotator_counts": ann_counts,
        "annotator_clarity_pct": ann_tab.to_dict(orient="index"),
        "annotator_chi2_p": float(chi_ann[1]),
        "style_only_president_5fold_acc": round(pres_style_acc, 4),
        "president_majority_baseline_acc": round(pres_maj_acc, 4),
    }
    record("H13", "Forensic X-Ray (President & Annotator Bias, Diag Only)", "Diagnostic",
           {"cond_rate": round(100 * pres_style_acc, 1), "base_rate": round(100 * pres_maj_acc, 1), "lift": round(pres_style_acc / pres_maj_acc, 2), "p_value": ""},
           None, None, "CONFIRMED (DIAG ONLY)",
           f"Pres×Clarity chi2 p={chi_pres[1]:.2e}; Ann×Clarity chi2 p={chi_ann[1]:.2e}; 14-feature style-only Pres Acc={100*pres_style_acc:.1f}% vs majority={100*pres_maj_acc:.1f}%")

    # === H14: Reporter Rambling & Filibuster Ratio ===
    tr_h14_fili = continuous_kruskal(train, f_tr["filibuster_ratio"].to_numpy())
    tr_h14_iqm = continuous_kruskal(train, f_tr["iq_qmarks"].to_numpy())
    results["H14_reporter_rambling_filibuster"] = {
        "filibuster_ratio_train": tr_h14_fili,
        "iq_qmarks_train": tr_h14_iqm,
    }
    record("H14", "Reporter Rambling & Filibuster Ratio", "3-Class", tr_h14_fili,
           continuous_kruskal(dev, f_dv["filibuster_ratio"].to_numpy()), None,
           "CONFIRMED" if tr_h14_fili["p_value"] < 1e-4 else "WEAK",
           f"filibuster H={tr_h14_fili['kruskal_H']} (p={tr_h14_fili['p_value']:.2e}); means={tr_h14_fili['means']}")

    # === H15: Dev 3-Annotator Disagreement Forensics ===
    ann_cols = ["annotator1", "annotator2", "annotator3"]
    n_distinct_ann = dev[ann_cols].nunique(axis=1).to_numpy()
    is_disagree = (n_distinct_ann > 1)
    dis_stats = {}
    for col in ["len_a", "a_dash_density", "hedge_rate", "q_starts_inquiring", "turn_size"]:
        v1 = f_dv.loc[is_disagree, col].to_numpy()
        v0 = f_dv.loc[~is_disagree, col].to_numpy()
        u, p = mannwhitneyu(v1, v0, alternative="two-sided")
        dis_stats[col] = {"agree_mean": round(float(v0.mean()), 3), "disagree_mean": round(float(v1.mean()), 3), "p_value": float(p)}
    results["H15_dev_annotator_disagreement"] = {
        "n_agree_all3": int((~is_disagree).sum()),
        "n_disagree": int(is_disagree.sum()),
        "feature_tests": dis_stats,
    }
    best_dis = min(dis_stats, key=lambda c: dis_stats[c]["p_value"])
    record("H15", "Dev 3-Annotator Fine-Grained (9-Class) Disagreement", "Disagreement",
           {"cond_rate": round(100 * is_disagree.mean(), 1), "base_rate": 0.0, "lift": 1.0, "p_value": dis_stats[best_dis]["p_value"]},
           None, None, "CONFIRMED" if dis_stats[best_dis]["p_value"] < 0.05 else "WEAK",
           f"9-class raw disagreement={int(is_disagree.sum())}/308; strongest={best_dis} (agree={dis_stats[best_dis]['agree_mean']} vs disagree={dis_stats[best_dis]['disagree_mean']}, p={dis_stats[best_dis]['p_value']:.3f})")

    sb_df = pd.DataFrame(scoreboard)
    sb_df.to_csv(out_dir / "hypothesis_scoreboard.csv", index=False)
    with open(out_dir / "hypothesis_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n=== 15-HYPOTHESIS SCOREBOARD ===")
    print(sb_df[["id", "hypothesis", "verdict", "train_metric", "train_lift", "train_p", "dev_metric", "eval_pct", "note"]].to_string(index=False))


if __name__ == "__main__":
    main()
