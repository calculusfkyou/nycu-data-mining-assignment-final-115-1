"""Expected Net Utility U(x) = P(rescue|x) - P(harm|x) Router for Phase 5 (Strictly Zero-GT Features)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FORBIDDEN_GT_SUBSTRINGS = (
    "gold_", "corr__", "nll__", "brier__", "pgold__",
    "clarity_label", "evasion_label", "annotator", "outcome",
)

DEFAULT_ROUTER_FEATURES = [
    "inv_max_prob",
    "entropy",
    "inv_margin",
    "b9_disagreement_rate",
    "b9_vote_entropy",
    "b9_jsd",
    "trad_vs_neural_disagree",
    "turn_best_sent_collision",
    "neg_sem_exclusive_gap",
    "is_strict_multi",
    "is_hard_qtype",
    "answer_words",
]


def assert_zero_gt_features(feature_names: list[str]) -> None:
    """Guard against accidental target leakage inside router inputs."""
    for name in feature_names:
        low = name.lower()
        for bad in FORBIDDEN_GT_SUBSTRINGS:
            if bad in low:
                raise ValueError(f"Leakage guard triggered: forbidden GT token '{bad}' in router feature '{name}'")


class HeuristicUtilityScorer:
    """Unsupervised inference-time priority scorer wrapping Phase 4 signals."""

    def __init__(self, signal_name: str = "entropy") -> None:
        assert_zero_gt_features([signal_name])
        self.signal_name = signal_name

    def score(self, feat_df: pd.DataFrame) -> np.ndarray:
        assert_zero_gt_features(list(feat_df.columns))
        if self.signal_name == "interpretable_combo":
            def _z(x: np.ndarray) -> np.ndarray:
                xf = np.nan_to_num(x, nan=0.0)
                sd = float(np.std(xf))
                return (xf - float(np.mean(xf))) / (sd if sd > 1e-9 else 1.0)
            return (
                _z(feat_df["inv_margin"].to_numpy(float))
                + _z(feat_df["b9_jsd"].to_numpy(float))
                + 0.5 * _z(feat_df["is_hard_qtype"].to_numpy(float))
                + 0.5 * _z(feat_df["turn_best_sent_collision"].to_numpy(float))
            )
        return np.nan_to_num(feat_df[self.signal_name].to_numpy(float), nan=0.0)


class LearnedNetUtilityRouter:
    """Dual regularized logistic router estimating U(x) = P(rescue=+1|x) - P(harm=-1|x).

    Strictly fit on URL-separated training folds using inference-time features ONLY.
    """

    def __init__(self, feature_cols: list[str] | None = None, c_reg: float = 0.5) -> None:
        self.feature_cols = list(feature_cols or DEFAULT_ROUTER_FEATURES)
        assert_zero_gt_features(self.feature_cols)
        self.c_reg = c_reg
        self.scaler = StandardScaler()
        self.clf_rescue = LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")
        self.clf_harm = LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")
        self._const_p_rescue: float | None = None
        self._const_p_harm: float | None = None
        self._fitted = False

    def fit(self, X_df: pd.DataFrame, outcome: np.ndarray) -> "LearnedNetUtilityRouter":
        assert_zero_gt_features(list(X_df.columns))
        X = np.nan_to_num(X_df[self.feature_cols].to_numpy(dtype=np.float64), nan=0.0)
        o = np.asarray(outcome, dtype=int)
        Xs = self.scaler.fit_transform(X)

        y_resc = (o == 1).astype(int)
        y_harm = (o == -1).astype(int)

        if len(np.unique(y_resc)) > 1:
            self.clf_rescue.fit(Xs, y_resc)
            self._const_p_rescue = None
        else:
            self._const_p_rescue = float(y_resc.mean())

        if len(np.unique(y_harm)) > 1:
            self.clf_harm.fit(Xs, y_harm)
            self._const_p_harm = None
        else:
            self._const_p_harm = float(y_harm.mean())

        self._fitted = True
        return self

    def predict_components(self, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("LearnedNetUtilityRouter must be fitted before prediction.")
        assert_zero_gt_features(list(X_df.columns))
        X = np.nan_to_num(X_df[self.feature_cols].to_numpy(dtype=np.float64), nan=0.0)
        Xs = self.scaler.transform(X)
        p_resc = (
            np.full(len(X), self._const_p_rescue, dtype=np.float64)
            if self._const_p_rescue is not None
            else self.clf_rescue.predict_proba(Xs)[:, 1]
        )
        p_harm = (
            np.full(len(X), self._const_p_harm, dtype=np.float64)
            if self._const_p_harm is not None
            else self.clf_harm.predict_proba(Xs)[:, 1]
        )
        return p_resc, p_harm, (p_resc - p_harm)

    def predict_utility(self, X_df: pd.DataFrame) -> np.ndarray:
        _, _, u_hat = self.predict_components(X_df)
        return u_hat


def cross_fit_utility_scores_by_url(
    feat_df: pd.DataFrame,
    outcome: np.ndarray,
    urls: np.ndarray,
    feature_cols: list[str] | None = None,
    n_folds: int = 5,
    c_reg: float = 0.5,
) -> np.ndarray:
    """Out-of-sample URL-grouped cross-fitting for U_hat(x) = P_hat(rescue|x) - P_hat(harm|x)."""
    assert_zero_gt_features(list(feat_df.columns))
    cols = list(feature_cols or DEFAULT_ROUTER_FEATURES)
    uniq_urls = sorted(set(str(u) for u in urls))
    url_to_fold = {u: i % n_folds for i, u in enumerate(uniq_urls)}
    folds = np.array([url_to_fold[str(u)] for u in urls], dtype=int)
    u_oof = np.empty(len(feat_df), dtype=np.float64)
    for fd in range(n_folds):
        tr_m = folds != fd
        va_m = folds == fd
        if va_m.sum() == 0:
            continue
        router = LearnedNetUtilityRouter(feature_cols=cols, c_reg=c_reg)
        router.fit(feat_df.iloc[tr_m], outcome[tr_m])
        u_oof[va_m] = router.predict_utility(feat_df.iloc[va_m])
    return u_oof


def select_budget_mask(
    scores: np.ndarray,
    budget: float,
    turn_ids: np.ndarray | None = None,
    level: str = "row",
    agg: str = "mean",
) -> np.ndarray:
    """Deterministic budget mask at row or turn level."""
    n = len(scores)
    if budget <= 0.0:
        return np.zeros(n, dtype=bool)
    if budget >= 1.0:
        return np.ones(n, dtype=bool)
    if level == "row":
        k = max(1, int(round(n * budget)))
        order = np.argsort(-scores, kind="mergesort")
        mask = np.zeros(n, dtype=bool)
        mask[order[:k]] = True
        return mask
    if turn_ids is None:
        raise ValueError("turn_ids required when level='turn'")
    s = pd.Series(scores)
    t_series = pd.Series(turn_ids)
    t_score = s.groupby(t_series).max() if agg == "max" else s.groupby(t_series).mean()
    t_size = t_series.value_counts()
    order_t = t_score.sort_values(ascending=False, kind="mergesort").index.tolist()
    target = int(round(n * budget))
    chosen = set()
    cur = 0
    for tid in order_t:
        if cur >= target and chosen:
            break
        chosen.add(tid)
        cur += int(t_size.loc[tid])
    return t_series.isin(chosen).to_numpy(dtype=bool)
