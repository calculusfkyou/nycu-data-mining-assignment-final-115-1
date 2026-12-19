"""Regression checks for pinned data, supplied tables and the lightweight model."""

from inputs import OUT, ROOT, read, folds, eligible
from text_ranker import make_input, score
from pathlib import Path
import numpy as np
import pandas as pd
import json


def check():
    df = read("train")
    dv = read("dev")
    f = folds()
    assert len(set(df.url_key).intersection(dv.url_key)) == 39
    assert not set(df.turn_key) & set(dv.turn_key)
    assert len(eligible(df)) == 896 and len(eligible(dv)) == 86
    assert all(len(set(f[t])) == 1 for t in eligible(df))
    print("PASS inputs, groups and folds")
    scores = pd.read_csv(OUT / "scores.csv").set_index(["split", "model"])
    original = json.loads(
        (ROOT / "outputs/now_dong/experiment_ladder.json").read_text()
    )
    keys = [
        "branch",
        "L2",
        "L3a",
        "L3b",
        "orig_LR",
        "orig_GB",
        "orig_Blend",
        "orig_Opt",
    ]
    for split, part in [("train", "oof"), ("dev", "dev")]:
        for key, n in zip(keys, [0, 5, 6, 7, 8, 9, 10, 11]):
            r = original[list(original)[n]][part]
            v = scores.loc[(split, key)]
            assert abs(v.macro_f1 - r["macro_f1"]) < 1e-6
            assert v.mixed_exact == r["turns"]["strict_mixed"]["exact_turns"]
            assert v.same_div == r["turns"]["strict_same"]["varied_turns"]
            assert v.same_exact == r["turns"]["strict_same"]["exact_turns"]
    print("PASS 8 branch models x Train/Dev")
    assert (
        (scores.same_div + scores.same_exact + scores.same_constant_wrong)
        == scores.same_total
    ).all()
    assert (
        (scores.mixed_exact + scores.mixed_merged + scores.mixed_wrong_split)
        == scores.mixed_total
    ).all()
    for split in ("train", "dev"):
        ref = scores.loc[(split, "L3b")]
        same = scores.loc[(split, "force_same")]
        assert same.same_div == same.mixed_exact == 0
        assert ref.same_div == scores.loc[(split, "reorder")].same_div
    assert abs(scores.loc[("train", "eda")].macro_f1 - 0.50726875) < 1e-6
    assert abs(scores.loc[("dev", "eda")].macro_f1 - 0.4849466) < 1e-6
    print("PASS old EDA and turn invariants")
    for split, expected in [
        ("train", (0.5569309, 60, 108, 262)),
        ("dev", (0.5348282, 9, 14, 24)),
    ]:
        row = scores.loc[(split, "split_rank")]
        assert np.allclose(
            [row.macro_f1, row.mixed_exact, row.same_div, row.same_exact],
            expected,
            rtol=0,
            atol=1e-6,
        )
    r = (
        pd.read_csv(OUT / "rank_folds.csv")
        .query('split=="train"')
        .pivot(index="fold", columns="method", values="hits")
    )
    assert (
        (r["rank"] > r["L3b"]).all()
        and r["rank"].sum() == 147
        and r["L3b"].sum() == 121
    )
    print("PASS pair predictions and five-fold agreement")
    model = json.loads((OUT / "text_ranker.json").read_text())
    a = json.loads(Path(__file__).with_name("example.json").read_text())

    def test(q):
        return score(
            make_input(a["interview_question"], a["interview_answer"], q), model
        )

    z = test(a["questions"])
    assert z[0] > z[1] and np.allclose(z, test(a["questions"][::-1])[::-1])
    assert model["train_turns"] == 340 and model["train_pairs"] == 540
    print("PASS trained ranker and sibling permutation")
    data = pd.read_csv(OUT / "disjoint_dev.csv").set_index("model")
    assert data.n_train.eq(2858).all() and data.n_urls.eq(248).all()
    assert data.loc["split_rank", "mixed_exact"] == 8
    audit = pd.read_csv(OUT / "answer_control.csv").set_index(["split", "comparison"])
    assert abs(audit.loc[("train", "real"), "value"] - 146 / 209) < 1e-6
    assert audit.loc[("train", "gap"), "lo95"] > 0
    print("PASS disjoint-URL refit and wrong-answer check")


if __name__ == "__main__":
    check()
