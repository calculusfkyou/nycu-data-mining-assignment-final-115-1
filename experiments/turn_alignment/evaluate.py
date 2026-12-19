"""Diagnostics and paired interview cluster intervals for fixed OOF / Dev predictions."""

import numpy as np
import pandas as pd
from inputs import dense, read, OUT, CACHE, folds, eligible
from pair import ids, logodds
from sklearn.metrics import f1_score, roc_auc_score


def results(split):
    stack = dict(np.load(CACHE / (split + "_stack.npz")))
    pair = dict(np.load(CACHE / (split + "_pair.npz")))
    gate, preference = pair.pop("gate"), pair.pop("preference")
    ref = stack["L3b"]
    d = {k: np.load(CACHE / (k + ".npz"))[split].argmax(1) for k in ("eda", "branch")}
    d.update({k: v.argmax(1) for k, v in stack.items()})
    assert np.array_equal(pair.pop("L3b"), d["L3b"])
    d.update(pair)
    return d, gate, preference, ref


def bootmap(codes):
    m = len(set(codes))
    return np.vstack(
        [
            np.ones(m),
            np.random.default_rng(42).multinomial(m, np.full(m, 1 / m), size=5000),
        ]
    )


def divide(x, y):
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=y > 0)


def band(x):
    low, high = np.nanquantile(x[1:], [0.025, 0.975])
    return {
        "value": x[0],
        "lo95": low,
        "hi95": high,
        "n_boot": np.isfinite(x[1:]).sum(),
    }


def run():
    allrows = []
    ds = []
    gates = []
    changes = []
    byfold = []
    pairs = []
    for s in ("train", "dev"):
        df = read(s)
        y = ids(df)
        pred, pg, preference, ref = results(s)
        f = folds() if s == "train" else np.zeros(len(y), dtype=int)
        gr = eligible(df)
        ix = np.array([g[0] for g in gr])
        nn = np.array([len(g) for g in gr])
        mx = np.array([np.ptp(y[g]) != 0 for g in gr])
        multi_two = (nn == 2) & mx
        assert (mx.sum(), (~mx).sum()) == ((416, 480) if s == "train" else (37, 49))
        u, _ = pd.factorize(df.url_key, sort=True)
        w = bootmap(u)

        def bs(values, codes):
            return w @ np.bincount(codes, weights=values, minlength=w.shape[1])

        def mean(vals, cond=mx):
            return divide(bs(vals * cond, u[ix]), bs(cond, u[ix]))

        def statistic(p):
            cm = np.zeros((w.shape[1], 9))
            np.add.at(cm, (u, 3 * y + p), 1)
            cm = (w @ cm).reshape(-1, 3, 3)
            macro = np.mean(
                2
                * np.diagonal(cm, axis1=1, axis2=2)
                / np.maximum(cm.sum(axis=1) + cm.sum(axis=2), 1),
                axis=1,
            )
            exact = np.array([np.all(p[g] == y[g]) for g in gr])
            spread = np.array([np.ptp(p[g]) != 0 for g in gr])
            shift = np.array(
                [sum(y[g] == p[g]) - (y[g, None] == p[g]).sum() / len(g) for g in gr]
            )
            h = dict(
                f1=macro,
                mixed_exact=mean(exact),
                false_split=mean(spread, ~mx),
                same_exact=mean(exact, ~mx),
                same_constant_wrong=mean(~spread & ~exact, ~mx),
                mixed_split=mean(spread),
                two_exact=mean(exact, multi_two),
                balanced_turn_exact=0.5 * (mean(exact) + mean(exact, ~mx)),
                alignment=divide(bs(mx * shift, u[ix]), bs(mx * nn, u[ix])),
            )
            return h, exact, spread

        stats = {m: statistic(p) for m, p in pred.items()}
        tab = pd.DataFrame(
            {
                "row": df.index,
                "fold": f,
                "turn_id": pd.factorize(df.turn_key)[0],
                "gold": y,
                **pred,
                "gate": pg,
                "rank": preference,
            }
        )
        tab.to_csv(CACHE / (s + "_rows.csv"), index=False, float_format="%.7f")
        for m, p in pred.items():
            h, ex, sp = stats[m]
            assert abs(f1_score(y, p, average="macro") - h["f1"][0]) < 1e-10
            allrows.append(
                dict(
                    split=s,
                    model=m,
                    macro_f1=h["f1"][0],
                    mixed_exact=(ex & mx).sum(),
                    mixed_total=mx.sum(),
                    mixed_pred_split=(sp & mx).sum(),
                    mixed_merged=(~sp & mx).sum(),
                    mixed_wrong_split=(sp & mx & ~ex).sum(),
                    same_div=(~mx & sp).sum(),
                    same_total=(~mx).sum(),
                    same_exact=(ex & ~mx).sum(),
                    same_constant_wrong=(~mx & ~sp & ~ex).sum(),
                    balanced_turn_exact=h["balanced_turn_exact"][0],
                    alignment_delta=h["alignment"][0],
                    two_mixed_exact=(ex & multi_two).sum(),
                    two_mixed_total=multi_two.sum(),
                )
            )
            for fd in np.unique(f):
                v = f == fd
                byfold.append(
                    dict(
                        split=s,
                        fold=fd,
                        model=m,
                        f1=f1_score(y[v], p[v], average="macro"),
                        mixed_exact=(ex & mx & v[ix]).sum(),
                        mixed_total=(mx & v[ix]).sum(),
                        false_split=(sp & ~mx & v[ix]).sum(),
                        same_total=(~mx & v[ix]).sum(),
                        same_exact=(ex & ~mx & v[ix]).sum(),
                    )
                )
            for r in ["L3b", "eda", "branch", "rank_1"]:
                if m == r:
                    continue
                for met in h:
                    ds.append(
                        dict(
                            split=s,
                            model=m,
                            ref=r,
                            measure=met,
                            **band(h[met] - stats[r][0][met]),
                        )
                    )
        for m in ("L3b", "split_rank", "reorder", "rank_1"):
            h, ex, sp = stats[m]
            status = np.where(
                ex, "correct", np.where(sp, "split_wrong", "constant_wrong")
            )
            if m == "L3b":
                base_status = status
            for q, g in enumerate(gr):
                changes.append(
                    {
                        "split": s,
                        "model": m,
                        "group_first_row": g[0],
                        "group_size": len(g),
                        "fold": f[g[0]],
                        "slice": "mixed" if mx[q] else "same",
                        "L3b_result": base_status[q],
                        "result": status[q],
                        "pred_split": sp[q],
                        "rows": ",".join(map(str, sorted(g))),
                        "split_score": pg[g[0]],
                    }
                )
        # Discrimination conditional on group size. No gold labels used in prediction.
        for target, mask in [
            ("eligible", nn > 1),
            ("two", nn == 2),
            ("three_plus", nn >= 3),
        ]:
            for kind, z in [
                ("size_only", nn),
                (
                    "independent_L3b",
                    np.array([1.0 - ref[g].prod(axis=0).sum() for g in gr]),
                ),
                ("gate", pg[ix]),
            ]:
                if len(np.unique(mx[mask])) == 2:
                    auc = roc_auc_score(mx[mask], z[mask])
                    gates.append(
                        dict(
                            split=s,
                            slice=target,
                            metric=kind,
                            total=mask.sum(),
                            mixed=mx[mask].sum(),
                            AUC=auc,
                        )
                    )
        two = [g for g in gr if len(g) == 2 and set(y[g]) == {0, 1}]
        pair_ix = np.array([g[0] for g in two])
        orientation = {}
        for key, z in [
            ("CW", dense(s).cw_overlap.to_numpy()),
            ("L3b", logodds(ref)),
            ("rank", preference),
        ]:
            differences = np.array(
                [z[g[y[g] == 0]][0] - z[g[y[g] == 1]][0] for g in two]
            )
            cmp = (differences > 0) + 0.5 * (differences == 0)
            orientation[key] = divide(
                bs(cmp, u[pair_ix]), bs(np.ones(len(cmp)), u[pair_ix])
            )
            pairs.append(
                dict(
                    split=s,
                    model=key,
                    total=len(two),
                    ties=(differences == 0).sum(),
                    wins=(differences > 0).sum(),
                    **band(orientation[key]),
                )
            )
        pairs.append(
            dict(
                split=s,
                model="rank_minus_L3b",
                total=len(two),
                ties=None,
                wins=None,
                **band(orientation["rank"] - orientation["L3b"]),
            )
        )
    for name, rows in [
        ("scores", allrows),
        ("paired_url_ci", ds),
        ("gate_auc", gates),
        ("turn_changes", changes),
        ("by_fold", byfold),
        ("two_question_ranking", pairs),
    ]:
        pd.DataFrame(rows).to_csv(
            OUT / (name + ".csv"), index=False, float_format="%.7f"
        )
    a = pd.DataFrame(allrows)
    print(a[~a.model.str.startswith("orig")].round(4).to_string(index=False))
    b = pd.DataFrame(ds)
    print(
        b[(b.model == "split_rank") & (b.ref == "L3b")].round(4).to_string(index=False)
    )
    print(pd.DataFrame(pairs).round(4).to_string(index=False))
    for k, g in (
        pd.DataFrame(changes).query('model=="split_rank"').groupby(["split", "slice"])
    ):
        print(k, pd.crosstab(g.L3b_result, g.result))


if __name__ == "__main__":
    run()
