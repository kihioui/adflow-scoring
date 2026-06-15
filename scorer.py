"""AdFlow AI Score v2.1 — ad-health scoring from metric time series.

The score answers one question: *for this account, is this ad healthy,
and how much life does it have left?* It is built from four interpretable
components rather than a black box:

    Level      (35)  performance vs the ad's own account baseline
    Trend      (30)  exp-weighted, R^2-dampened velocity
    Fatigue    (20)  frequency velocity + CTR/CVR divergence
    Stability  (15)  variance of residuals (volatile ads are fragile)

A higher score means healthier (0 = dying, 100 = thriving). Two guardrails
keep the number honest: an *evidence gate* (no confident "dying" verdict
without enough spend/conversions) and a *learning-phase grace* (fresh ads
are held as "warming up", never auto-killed).

Pure statistics, no training pipeline — every number is explainable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# Component weights for the composite (sum to 1.0).
WEIGHTS = {"level": 0.35, "trend": 0.30, "fatigue": 0.20, "stability": 0.15}

# Recency decay for the weighted regression: half-life ~24h. weight = e^(-λ·age_h)
DECAY_LAMBDA = math.log(2) / 24.0

# Trend is trusted fully only once this many buckets exist.
SUFFICIENCY_BUCKETS = 12

# Frequency rising faster than this (per day) is a strong fatigue signal.
FREQ_VELOCITY_THRESHOLD = 0.25

# How hard a confirmed recent level-shift (median drop) penalizes the score.
LEVEL_SHIFT_MAX_PENALTY = 22.0

# Three-zone cutoffs on the final health score.
CRITICAL_BELOW = 30
HEALTHY_AT = 70

# Learning-phase grace: ads younger than this can't be flagged Critical.
LEARNING_GRACE_HOURS = 72


@dataclass(frozen=True)
class AccountBaseline:
    """An account's trailing-30d medians, used to normalize every metric.

    This is what lets a lead-gen account ($80 CPA) and an ecom account
    ($12 CPA) score correctly with zero per-account configuration.
    """

    roas: float
    cpa: float
    ctr: float

    @classmethod
    def from_history(cls, snapshots: list[dict]) -> "AccountBaseline":
        """Build a baseline from a pool of an account's recent ad snapshots."""
        def med(key: str) -> float:
            vals = [float(s[key]) for s in snapshots if s.get(key) is not None]
            return float(np.median(vals)) if vals else 0.0

        return cls(roas=med("roas"), cpa=med("cpa"), ctr=med("ctr"))


def _exp_weighted_linfit(
    x: np.ndarray, y: np.ndarray, lam: float
) -> tuple[float, float]:
    """Weighted least-squares line fit. Returns (slope, R^2).

    Each point is weighted by e^(-lam·age) where age = x_max - x, so recent
    buckets dominate. R^2 is the weighted coefficient of determination and
    doubles as a confidence measure for the slope.
    """
    if len(x) < 2:
        return 0.0, 0.0

    w = np.exp(-lam * (x.max() - x))
    sw = w.sum()
    mx = (w * x).sum() / sw
    my = (w * y).sum() / sw

    var_x = (w * (x - mx) ** 2).sum()
    if var_x == 0:
        return 0.0, 0.0

    slope = (w * (x - mx) * (y - my)).sum() / var_x
    intercept = my - slope * mx

    pred = intercept + slope * x
    ss_res = (w * (y - pred) ** 2).sum()
    ss_tot = (w * (y - my) ** 2).sum()
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return float(slope), float(max(0.0, min(1.0, r2)))


def _norm_to_points(norm: float, low: float = 0.6, high: float = 1.2) -> float:
    """Map a baseline-relative ratio onto 0..100.

    norm >= high (e.g. 1.2 = beating the account) -> 100
    norm  = 1.0 (right at the account's normal)    -> ~67
    norm <= low (0.6 = well under normal)          -> 0
    """
    return float(np.clip((norm - low) / (high - low), 0.0, 1.0)) * 100.0


class AdHealthScorer:
    """Score the health of a single ad from its daily metric snapshots.

    Each snapshot is a dict with: ``date``, ``roas``, ``cpa``, ``ctr``,
    ``cvr``, ``frequency``, ``spend``, ``conversions``. Snapshots are scored
    against an :class:`AccountBaseline`.
    """

    def __init__(self, lam: float = DECAY_LAMBDA, weights: dict | None = None):
        self.lam = lam
        self.weights = dict(weights) if weights else dict(WEIGHTS)
        total = sum(self.weights.values())
        if not np.isclose(total, 1.0):
            raise ValueError(f"weights must sum to 1.0, got {total:.4f}")

    # -- public API --------------------------------------------------------

    def score(
        self,
        snapshots: list[dict],
        baseline: AccountBaseline,
        ad_age_hours: float | None = None,
        in_learning: bool = False,
    ) -> dict:
        """Return the health score and its breakdown for one ad."""
        if len(snapshots) < 2:
            return self._gated_result(
                50.0, {}, ["insufficient_data"], "Not enough history to score"
            )

        rows = sorted(snapshots, key=lambda s: s["date"])
        n = len(rows)

        # Day index as the regression x-axis (0 = oldest).
        x = np.arange(n, dtype=float)

        level = self._level_score(rows[-1], baseline)
        trend, confidence = self._trend_score(x, rows, baseline, n)
        fatigue = self._fatigue_score(x, rows)
        stability = self._stability_score(x, rows)

        components = {
            "level": round(level, 1),
            "trend": round(trend, 1),
            "fatigue": round(fatigue, 1),
            "stability": round(stability, 1),
        }
        score = (
            self.weights["level"] * level
            + self.weights["trend"] * trend
            + self.weights["fatigue"] * fatigue
            + self.weights["stability"] * stability
        )

        # Level-shift penalty: a median-based check that catches recent step
        # downs the smooth regression underweights — especially on noisy ads.
        # Gated by level so an ad still beating its baseline isn't sent to
        # Critical on a noise-driven median wobble.
        score -= self._level_shift_penalty(rows, level)

        badges: list[str] = []

        # Learning-phase grace: never call a fresh ad dying.
        if in_learning or (ad_age_hours is not None and ad_age_hours < LEARNING_GRACE_HOURS):
            badges.append("warming_up")
            score = max(score, 50.0)

        # Evidence gate: don't enter the "dying" zone without enough signal.
        window = rows[-7:]
        spend = sum(float(r.get("spend", 0.0)) for r in window)
        conversions = sum(float(r.get("conversions", 0.0)) for r in window)
        enough_evidence = conversions >= 5 or spend >= 3 * max(baseline.cpa, 1e-9)
        if not enough_evidence:
            badges.append("insufficient_data")
            score = max(score, 50.0)

        return self._gated_result(
            score, components, badges, None, confidence=confidence
        )

    # -- components --------------------------------------------------------

    def _level_score(self, latest: dict, b: AccountBaseline) -> float:
        """Is it performing well *for this account* right now? (0..100)"""
        parts = []
        if b.roas > 0:
            parts.append((_norm_to_points(float(latest["roas"]) / b.roas), 0.5))
        if b.cpa > 0 and float(latest["cpa"]) > 0:
            # Lower CPA is better, so invert the ratio.
            parts.append((_norm_to_points(b.cpa / float(latest["cpa"])), 0.3))
        if b.ctr > 0:
            parts.append((_norm_to_points(float(latest["ctr"]) / b.ctr), 0.2))

        if not parts:
            return 50.0
        wsum = sum(w for _, w in parts)
        return sum(p * w for p, w in parts) / wsum

    def _trend_score(
        self, x: np.ndarray, rows: list[dict], b: AccountBaseline, n: int
    ) -> tuple[float, float]:
        """Improving or dying, how fast — R^2-dampened. (points, confidence)

        50 = flat. Low confidence (few buckets or noisy fit) pulls the score
        back toward neutral, which is what stops fresh, jumpy ads from being
        flagged as dying.
        """
        roas = np.array([float(r["roas"]) for r in rows])
        cpa = np.array([float(r["cpa"]) for r in rows])

        roas_slope, roas_r2 = _exp_weighted_linfit(x, roas, self.lam)
        cpa_slope, cpa_r2 = _exp_weighted_linfit(x, cpa, self.lam)

        # Convert slopes to a signed %/day relative to the account baseline.
        roas_dir = roas_slope / b.roas if b.roas > 0 else 0.0
        cpa_dir = -cpa_slope / b.cpa if b.cpa > 0 else 0.0  # rising CPA is bad

        raw = math.tanh(7.0 * (roas_dir + cpa_dir))  # -1..1
        r2 = (roas_r2 + cpa_r2) / 2.0
        sufficiency = min(1.0, n / SUFFICIENCY_BUCKETS)
        confidence = r2 * sufficiency

        return 50.0 + 50.0 * raw * confidence, confidence

    def _fatigue_score(self, x: np.ndarray, rows: list[dict]) -> float:
        """How much life is left? (0 = fatigued, 100 = fresh)

        Combines frequency velocity (the earliest fatigue signal) with
        CTR/CVR divergence (clicks holding while conversions fall = wear-out
        that no single threshold catches).
        """
        freq = np.array([float(r.get("frequency", 0.0)) for r in rows])
        ctr = np.array([float(r["ctr"]) for r in rows])
        cvr = np.array([float(r.get("cvr", 0.0)) for r in rows])

        freq_slope, _ = _exp_weighted_linfit(x, freq, self.lam)
        freq_pressure = float(np.clip(freq_slope / FREQ_VELOCITY_THRESHOLD, 0.0, 1.0))

        ctr_slope, _ = _exp_weighted_linfit(x, ctr, self.lam)
        cvr_slope, _ = _exp_weighted_linfit(x, cvr, self.lam)
        ctr_pct = ctr_slope / ctr.mean() if ctr.mean() > 0 else 0.0
        cvr_pct = cvr_slope / cvr.mean() if cvr.mean() > 0 else 0.0
        # Wear-out: CVR falling while CTR holds or rises.
        divergence = 0.0
        if cvr_pct < 0:
            divergence = float(np.clip((ctr_pct - cvr_pct) / 0.06, 0.0, 1.0))

        pressure = max(freq_pressure, divergence)
        return (1.0 - pressure) * 100.0

    def _level_shift_penalty(self, rows: list[dict], level: float) -> float:
        """Penalty for a confirmed recent step-down in ROAS.

        Compares the recent 3-day median against the prior 4-day median.
        Medians ignore single-day noise, so this fires on genuine regime
        changes that a least-squares slope smooths over. A 4% deadband keeps
        ordinary jitter from triggering it, and the penalty is scaled down for
        ads still beating their account baseline (high ``level``).
        """
        if len(rows) < 5:
            return 0.0
        roas = np.array([float(r["roas"]) for r in rows])
        recent = float(np.median(roas[-3:]))
        prior = float(np.median(roas[-7:-3]))
        if prior <= 0:
            return 0.0
        shift = (recent - prior) / prior
        if shift > -0.04:  # deadband for noise
            return 0.0
        magnitude = float(np.clip(-shift / 0.20, 0.0, 1.0))
        # Only ads that are also underperforming on level can be pushed down.
        level_gate = float(np.clip((75.0 - level) / 40.0, 0.0, 1.0))
        return magnitude * level_gate * LEVEL_SHIFT_MAX_PENALTY

    def _stability_score(self, x: np.ndarray, rows: list[dict]) -> float:
        """Can we trust this ad's behavior? (0 = wild, 100 = steady)

        A steady ROAS 3.5 scores higher than one swinging 2..6, because
        volatile ads are the ones that collapse without warning.
        """
        roas = np.array([float(r["roas"]) for r in rows])
        slope, _ = _exp_weighted_linfit(x, roas, self.lam)
        # Residuals around the fitted trend; scale by mean to get a CoV.
        intercept = roas.mean() - slope * x.mean()
        resid = roas - (intercept + slope * x)
        mean = roas.mean()
        if mean <= 0:
            return 50.0
        cov = float(np.std(resid) / mean)
        return float(np.clip(1.0 - cov / 0.40, 0.0, 1.0)) * 100.0

    # -- assembly ----------------------------------------------------------

    def _gated_result(
        self,
        score: float,
        components: dict,
        badges: list[str],
        note: str | None,
        confidence: float = 0.0,
    ) -> dict:
        score = round(float(np.clip(score, 0.0, 100.0)), 1)

        if "insufficient_data" in badges or "warming_up" in badges:
            zone = "Warming Up" if "warming_up" in badges else "Insufficient Data"
            auto_action = False
        elif score < CRITICAL_BELOW:
            zone, auto_action = "Critical", True
        elif score >= HEALTHY_AT:
            zone, auto_action = "Healthy", False
        else:
            zone, auto_action = "Watch", False

        recommendation = {
            "Critical": "Pause or refresh — high probability of decline",
            "Watch": "Monitor; review creative/targeting before acting",
            "Healthy": "Performing well — consider scaling",
            "Warming Up": "Still learning — auto-actions held",
            "Insufficient Data": note or "Not enough spend/conversions to judge",
        }[zone]

        return {
            "score": score,
            "zone": zone,
            "components": components,
            "badges": badges,
            "confidence": round(confidence, 2),
            "auto_action": auto_action,
            "recommendation": recommendation,
        }
