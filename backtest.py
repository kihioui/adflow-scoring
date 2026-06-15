"""Backtest harness: does the score actually separate survivors from deaths?

Scores every simulated ad at day 14 using only prior data, then compares the
verdict against ground truth (did it decline 35%+ over days 14-21). Reports
precision / recall / F1, the death rate within each score band, and the
fresh-ad false-flag rate — the metrics that decide whether the score is real.

Run:  python backtest.py
"""

from __future__ import annotations

import numpy as np

from scorer import AccountBaseline, AdHealthScorer, CRITICAL_BELOW
from simulate import SCORE_DAY, generate


# An ad is "flagged dying" at or below this health score.
FLAG_CUTOFF = 50


def _baseline_for(account_ads: list[dict]) -> AccountBaseline:
    """Trailing baseline from the pre-score snapshots of an account's ads."""
    pool = []
    for ad in account_ads:
        pool.extend(ad["snapshots"][:SCORE_DAY])
    return AccountBaseline.from_history(pool)


def run() -> None:
    ads = generate()
    scorer = AdHealthScorer()

    # Per-account baselines (the whole point of v2.1).
    by_account: dict[str, list[dict]] = {}
    for ad in ads:
        by_account.setdefault(ad["account"], []).append(ad)
    baselines = {acc: _baseline_for(group) for acc, group in by_account.items()}

    results = []
    for ad in ads:
        history = ad["snapshots"][:SCORE_DAY]
        # Treat ads with little pre-score history as genuinely young.
        age_hours = len(history) * 24
        out = scorer.score(history, baselines[ad["account"]], ad_age_hours=age_hours)
        results.append({**out, "died": ad["died"], "archetype": ad["archetype"]})

    _report(results)
    _report_hybrid(results)


# -- logistic escalation layer ---------------------------------------------
#
# A small, dependency-free logistic regression trained on the rule-based
# component scores. It is a *second opinion*: in production it only escalates
# (raises a flag), never clears one. Weights here are fit to synthetic
# outcomes and must be retrained on real data — the architecture transfers,
# the coefficients do not.

def _fit_logistic(X: np.ndarray, y: np.ndarray, iters: int = 4000, lr: float = 0.1):
    mu, sigma = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sigma
    Xb = np.hstack([np.ones((len(Xs), 1)), Xs])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-Xb @ w))
        grad = Xb.T @ (p - y) / len(y) + 0.01 * np.r_[0, w[1:]]
        w -= lr * grad
    return w, mu, sigma


def _predict_logistic(model, X: np.ndarray) -> np.ndarray:
    w, mu, sigma = model
    Xb = np.hstack([np.ones((len(X), 1)), (X - mu) / sigma])
    return 1.0 / (1.0 + np.exp(-Xb @ w))


def _report_hybrid(results: list[dict]) -> None:
    feats = np.array(
        [[r["components"].get(k, 50.0) for k in ("level", "trend", "fatigue", "stability")]
         + [r["confidence"]] for r in results]
    )
    died = np.array([r["died"] for r in results], dtype=float)
    score = np.array([r["score"] for r in results])
    actionable = np.array(
        [r["zone"] not in ("Warming Up", "Insufficient Data") for r in results]
    )

    # Deterministic train/test split.
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(results))
    cut = len(idx) // 2
    train, test = idx[:cut], idx[cut:]

    model = _fit_logistic(feats[train], died[train])
    prob_test = _predict_logistic(model, feats[test])

    yt = died[test].astype(bool)
    rule_flag = (score[test] <= FLAG_CUTOFF) & actionable[test]
    hybrid_flag = rule_flag | (prob_test > 0.7)

    print("\n" + "=" * 52)
    print("Hybrid: rule-based OR logistic escalation (held-out test)")
    print("=" * 52)
    for name, flag in (("rule-based only", rule_flag), ("hybrid", hybrid_flag)):
        prec, rec, f1 = _prf(flag, yt)
        print(f"  {name:<18} precision {prec:.1%} | recall {rec:.1%} | F1 {f1:.2f}")
    print("\n  (logistic weights are fit to synthetic outcomes — retrain on real data)")


def _prf(flagged: np.ndarray, died: np.ndarray) -> tuple[float, float, float]:
    tp = int(np.sum(flagged & died))
    fp = int(np.sum(flagged & ~died))
    fn = int(np.sum(~flagged & died))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def _report(results: list[dict]) -> None:
    died = np.array([r["died"] for r in results])
    score = np.array([r["score"] for r in results])
    actionable = np.array(
        [r["zone"] not in ("Warming Up", "Insufficient Data") for r in results]
    )

    base_rate = died.mean()
    print(f"\nPopulation: {len(results)} ads | base death rate {base_rate:.0%}\n")

    flagged = (score <= FLAG_CUTOFF) & actionable
    prec, rec, f1 = _prf(flagged, died)
    print(f"Flag = score <= {FLAG_CUTOFF} (excluding gated ads)")
    print(f"  precision {prec:.1%} | recall {rec:.1%} | F1 {f1:.2f}\n")

    print("Death rate by score band:")
    bands = [(0, 30), (30, 50), (50, 70), (70, 101)]
    for lo, hi in bands:
        mask = (score >= lo) & (score < hi)
        rate = died[mask].mean() if mask.any() else float("nan")
        print(f"  {lo:>3}-{hi - 1:<3}  n={int(mask.sum()):<4} death={rate:5.0%}")

    # The Birch failure mode: killing fresh-but-fine ads.
    fresh = np.array([r["archetype"] == "fresh_but_fine" for r in results])
    fresh_flagged = (score <= CRITICAL_BELOW) & actionable & fresh
    print(
        f"\nFresh-but-fine ads wrongly flagged Critical: "
        f"{int(fresh_flagged.sum())}/{int(fresh.sum())} "
        f"({fresh_flagged.sum() / max(fresh.sum(), 1):.0%})"
    )

    print("\nRecall by archetype (caught deaths):")
    for arch in sorted({r["archetype"] for r in results}):
        m = np.array([r["archetype"] == arch for r in results])
        d = died & m
        if d.any():
            caught = (flagged & d).sum() / d.sum()
            print(f"  {arch:<20} {caught:.0%}  ({int(d.sum())} deaths)")


if __name__ == "__main__":
    run()
