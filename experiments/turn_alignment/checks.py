"""URL-clustered descriptive diagnostics. Never expose gold-defined slices to the predictor."""

from inputs import read, dense, eligible, OUT
import pandas as pd
import numpy as np

N = 5000


def paired(z, w):
    a = np.asarray(z, dtype=float)
    b = np.asarray(w, dtype=float)
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def run():
    out = []
    for name in ("train", "dev"):
        df = read(name)
        f = dense(name)
        t = eligible(df)
        a = df.clarity_label.eq("Clear Reply").to_numpy()
        n = df.clarity_label.eq("Clear Non-Reply").to_numpy()
        u = df.url_key.to_numpy()

        def describe(feature, urls, az, aw, bz, bw):
            ix, labs = pd.factorize(urls, sort=True)
            h = len(labs)
            w = (
                np.random.default_rng(42)
                .multinomial(h, np.full(h, 1 / h), size=N)
                .astype(float)
            )
            mat = np.column_stack(
                [np.bincount(ix, weights=r, minlength=h) for r in (az, aw, bz, bw)]
            )
            z1, w1, z2, w2 = mat.sum(0)
            x, y, z, k = (w @ mat).T
            diff = paired(x, y) - paired(z, k)
            bot, top = np.nanquantile(diff, [0.025, 0.975])
            out.append(
                dict(
                    split=name,
                    test=feature,
                    urls=h,
                    units=len(ix),
                    success_a=z1,
                    n_a=w1,
                    rate_a=z1 / w1,
                    success_b=z2,
                    n_b=w2,
                    rate_b=z2 / w2,
                    diff=z1 / w1 - z2 / w2,
                    lo95=bot,
                    hi95=top,
                    valid_draws=np.isfinite(diff).sum(),
                )
            )

        def pair(tag, entries):
            x, y, uu = zip(*entries)
            describe(tag, np.array(uu), x, np.ones(len(x)), y, np.ones(len(x)))

        for key, y, flag in [
            ("H1_any_q", n, f.a_qmarks > 0),
            ("H1_first_q", n, f.a_first_sent_q > 0),
            ("H5_yes_no_start", a, f.a_starts_yesno > 0),
        ]:
            z = flag.to_numpy()
            describe(key, u, y & z, z, y & ~z, ~z)
        pos = f.q_rel_pos_in_iq.to_numpy()
        f.q_exact_in_iq.to_numpy()
        idx = [g[np.argsort(pos[g], kind="stable")] for g in t]
        pair("H11_raw_csv_order", [(a[g[0]], a[g[-1]], u[g[0]]) for g in t])
        for tag, grp in [
            ("orig", idx),
            (
                "reverse_csv",
                [g[::-1][np.argsort(pos[g[::-1]], kind="stable")] for g in t],
            ),
        ]:
            pair("H11_" + tag, [(a[g[0]], a[g[-1]], u[g[0]]) for g in grp])

        def clear_ends(g):
            return pos[g[0]] < pos[g[1]] and pos[g[-2]] < pos[g[-1]]

        pair(
            "H11_tie_averaged",
            [
                (
                    a[g[pos[g] == pos[g[0]]]].mean(),
                    a[g[pos[g] == pos[g[-1]]]].mean(),
                    u[g[0]],
                )
                for g in idx
            ],
        )
        pair(
            "H11_unique_ends",
            [(a[g[0]], a[g[-1]], u[g[0]]) for g in idx if clear_ends(g)],
        )
        # Same scale for all positions: raw character offsets in the source, unique occurrences.
        flat = lambda x: " ".join(x.lower().split())
        direct = []
        for g in t:
            iq = flat(df.interview_question.iat[g[0]])
            qs = [flat(df.question.iat[i]) for i in g]
            if all(iq.count(q) == 1 for q in qs) and len(
                set(iq.find(q) for q in qs)
            ) == len(g):
                order = g[np.argsort([iq.find(q) for q in qs])]
                direct.append((a[order[0]], a[order[-1]], u[g[0]]))
        if direct:
            pair("H11_literal_unique", direct)
        mixed = df.strict_mixed.to_numpy()
        cw = f.cw_overlap.to_numpy()
        entries = []
        for g in t:
            win = cw[g] == max(cw[g])
            if mixed[g[0]] and not win.all():
                entries.append((a[g[win]].mean(), a[g[~win]].mean(), u[g[0]]))
        pair("H12_equal_turn_non_tie", entries)
        two = [g for g in t if len(g) == 2 and a[g].sum() == 1 and not any(n[g])]
        two_comp = [
            (
                (cw[g[a[g]]][0] > cw[g[~a[g]]][0]) + 0.5 * (cw[g[0]] == cw[g[1]]),
                0.5,
                u[g[0]],
            )
            for g in two
        ]
        pair("H12_two_Clear_Ambiv_ties_half", two_comp)
        for key in [
            "a_qmarks",
            "a_first_sent_q",
            "a_starts_yesno",
            "gz_ratio_a",
            "cw_overlap",
        ]:
            print(
                name,
                key,
                "varies within eligible turns",
                sum(np.ptp(f[key].to_numpy()[g]) > 0 for g in t),
                "/",
                len(t),
            )
        print(
            name, "president majority", df.president.value_counts(normalize=True).max()
        )
    tab = pd.DataFrame(out)
    tab.to_csv(OUT / "hypothesis_audit.csv", index=False, float_format="%.7f")
    print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
