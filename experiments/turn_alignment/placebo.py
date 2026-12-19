"""Falsification test. Replace each shared answer with 5 length-matched answers from other held-out URLs."""

from text_ranker import text_fit, design, score
from inputs import read, dense, eligible, OUT, folds, nd
from pair import ids
from evaluate import bootmap, band
import pandas as pd
import numpy as np
import evidence


def run():
    rows = []
    output = []
    for split in ("train", "dev"):
        df = read(split)
        f = folds() if split == "train" else np.zeros(len(df), int)
        Y = ids(df)
        x = design(dense(split), evidence.get(split))
        urls = df.url_key.to_numpy()
        length = dense(split).len_a.to_numpy()
        turns = [g for g in eligible(df) if len(g) == 2 and set(Y[g]) == {0, 1}]
        for k in np.unique(f):
            model = text_fit(k)
            assert model["columns"] == list(x.columns)
            score_observed = x.to_numpy() @ np.array(model["coefficients"])
            donors = df.loc[f == k].drop_duplicates("turn_key").index.to_numpy()
            chosen = [g for g in turns if f[g[0]] == k]
            ix = []
            ans = []
            for g in chosen:
                candidates = donors[urls[donors] != urls[g[0]]]
                distances = np.abs(length[candidates] - length[g[0]])
                near = candidates[np.argsort(distances, kind="stable")[:5]]
                for d in near:
                    ix.extend(g)
                    ans.extend([df.interview_answer.iat[d]] * 2)
            raw = df.loc[ix, ["question", "interview_question"]].reset_index(drop=True)
            raw["url"] = np.arange(len(raw)) // 2
            raw["interview_answer"] = ans
            fake = nd.annotate_turns(raw, labeled=False)
            assert np.all(fake.turn_size == 2)
            shuffled = score(fake, model).reshape(len(chosen), 5, 2)

            def win(d):
                return 1.0 * (d > 0) + 0.5 * (d == 0)

            for j, g in enumerate(chosen):
                c = int(Y[g[0]] != 0)
                orig = win(score_observed[g[c]] - score_observed[g[1 - c]])
                alt = win(shuffled[j, :, c] - shuffled[j, :, 1 - c])
                rows.append(
                    dict(
                        split=split,
                        fold=k,
                        group=g[0],
                        url=urls[g[0]],
                        real=orig,
                        mismatch=alt.mean(),
                        length_mae=float(
                            np.abs(
                                [
                                    len(nd.simple_words(a)) - length[g[0]]
                                    for a in ans[10 * j : 10 * j + 10 : 2]
                                ]
                            ).mean()
                        ),
                    )
                )
            print(split, k, len(chosen), flush=True)
        h = pd.DataFrame([r for r in rows if r["split"] == split])
        codes, _ = pd.factorize(h.url, sort=True)
        weights = bootmap(codes)[:, codes]
        for col, z in [
            ("real", h.real),
            ("mismatch", h.mismatch),
            ("gap", h.real - h.mismatch),
        ]:
            est = (weights @ z.to_numpy()) / weights.sum(1)
            output.append(
                dict(
                    split=split,
                    comparison=col,
                    n=len(h),
                    length_mae=h.length_mae.mean(),
                    **band(est),
                )
            )
    report = pd.DataFrame(output)
    print(report.to_string(index=False))
    report.to_csv(OUT / "answer_control.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    run()
