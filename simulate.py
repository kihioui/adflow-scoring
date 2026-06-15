"""Synthetic ad population for validating the scorer.

This generates a population of ads across several account types and realistic
lifecycle archetypes, each with 21 days of daily metric snapshots and a
ground-truth label (did it decline 35%+ in days 14-21?).

It is a *simulator* — it encodes assumptions about how ads decay, so the
numbers it produces validate the scorer's *logic*, not real-world accuracy.
Swap these snapshots for a real Ads Manager CSV export and the same harness
produces a publishable number. See README.
"""

from __future__ import annotations

import numpy as np

# Account types set the metric scale; the scorer normalizes these away.
ACCOUNTS = {
    "ecom":    {"roas": 3.0, "cpa": 12.0, "ctr": 0.018, "cvr": 0.030},
    "leadgen": {"roas": 1.2, "cpa": 80.0, "ctr": 0.012, "cvr": 0.060},
    "dtc":     {"roas": 4.5, "cpa": 22.0, "ctr": 0.022, "cvr": 0.025},
}

DAYS = 21
SCORE_DAY = 14          # score using days [0, 14), evaluate on [14, 21)
DEATH_DROP = 0.35       # 35%+ ROAS decline => "died"


def _series(base: float, traj: np.ndarray, noise: float, rng) -> np.ndarray:
    """A metric series: base * trajectory * multiplicative noise, clipped >0."""
    n = rng.normal(1.0, noise, size=len(traj))
    return np.maximum(base * traj * n, 1e-6)


def _make_ad(account: str, archetype: str, rng) -> dict:
    b = ACCOUNTS[account]
    t = np.arange(DAYS)
    flat = np.ones(DAYS)

    # ROAS trajectory and the matching frequency/cvr behavior per archetype.
    freq_traj = 1.0 + 0.04 * t                      # mild default climb
    cvr_traj = flat.copy()
    ctr_traj = flat.copy()

    pre = t < SCORE_DAY                             # days the scorer can see
    post = t - (SCORE_DAY - 1)                       # days into the eval window

    if archetype == "healthy":
        roas_traj = 1.10 + 0.005 * t
        noise = 0.06
    elif archetype == "gradual_decline":
        # A visible downtrend before scoring that accelerates into collapse.
        roas_traj = np.where(pre, 1.15 - 0.025 * t, 0.825 - 0.10 * post)
        noise = 0.07
    elif archetype == "frequency_fatigue":
        # Frequency climbs early (the tell); ROAS holds, then drops after day 14.
        freq_traj = 1.0 + 0.18 * t
        roas_traj = np.where(pre, 1.05, 1.05 - 0.12 * post)
        noise = 0.07
    elif archetype == "ctr_cvr_divergence":
        # Clicks hold, conversions quietly erode, then ROAS follows them down.
        ctr_traj = 1.0 + 0.003 * t
        cvr_traj = 1.0 - 0.05 * t
        roas_traj = np.where(pre, 1.05, 1.05 - 0.11 * post)
        noise = 0.06
    elif archetype == "volatile_collapse":
        # Erratic the whole time; the instability precedes the collapse.
        roas_traj = np.where(pre, 1.10 - 0.01 * t, 1.0 - 0.09 * post)
        noise = 0.28
    elif archetype == "sudden_death":
        # Flat and fine, then a cliff inside the eval window — no leading signal.
        cliff = rng.integers(16, 20)
        roas_traj = np.where(t < cliff, 1.10, 0.45)
        noise = 0.06
    elif archetype == "fresh_but_fine":
        # Fundamentally healthy but jumpy — the classic false-flag trap.
        roas_traj = 1.05 + 0.004 * t
        noise = 0.22
    else:
        raise ValueError(archetype)

    roas = _series(b["roas"], roas_traj, noise, rng)
    # CPA moves inversely to ROAS; CTR/CVR/frequency get their own trajectories.
    cpa = _series(b["cpa"], 1.0 / roas_traj, noise, rng)
    ctr = _series(b["ctr"], ctr_traj, noise * 0.5, rng)
    cvr = _series(b["cvr"], cvr_traj, noise * 0.5, rng)
    freq = _series(1.5, freq_traj, 0.05, rng)
    spend = _series(b["cpa"] * 8, flat, 0.15, rng)
    conversions = np.maximum(spend / np.maximum(cpa, 1e-6), 0)

    snapshots = [
        {
            "date": f"2026-06-{day + 1:02d}",
            "roas": float(roas[day]),
            "cpa": float(cpa[day]),
            "ctr": float(ctr[day]),
            "cvr": float(cvr[day]),
            "frequency": float(freq[day]),
            "spend": float(spend[day]),
            "conversions": float(conversions[day]),
        }
        for day in range(DAYS)
    ]

    # Ground truth: ROAS in days [14,21) vs the [11,14) pre-score average.
    pre = np.mean(roas[SCORE_DAY - 3:SCORE_DAY])
    post = np.mean(roas[SCORE_DAY:])
    died = bool(post < pre * (1 - DEATH_DROP))

    return {
        "account": account,
        "archetype": archetype,
        "snapshots": snapshots,
        "died": died,
    }


ARCHETYPES = [
    "healthy",
    "gradual_decline",
    "frequency_fatigue",
    "ctr_cvr_divergence",
    "volatile_collapse",
    "sudden_death",
    "fresh_but_fine",
]


def generate(n: int = 600, seed: int = 7) -> list[dict]:
    """Generate ``n`` ads spread across accounts and archetypes."""
    rng = np.random.default_rng(seed)
    accounts = list(ACCOUNTS)
    ads = []
    for i in range(n):
        account = accounts[i % len(accounts)]
        archetype = ARCHETYPES[rng.integers(len(ARCHETYPES))]
        ads.append(_make_ad(account, archetype, rng))
    return ads


if __name__ == "__main__":
    pop = generate()
    deaths = sum(a["died"] for a in pop)
    print(f"generated {len(pop)} ads, base death rate {deaths / len(pop):.0%}")
    by_arch: dict[str, list[int]] = {}
    for a in pop:
        by_arch.setdefault(a["archetype"], []).append(a["died"])
    for arch, labels in sorted(by_arch.items()):
        print(f"  {arch:<20} n={len(labels):<4} death={np.mean(labels):.0%}")
