"""Example usage of the AdFlow AI Score v2.1.

Run with:  python example.py
"""

from scorer import AccountBaseline, AdHealthScorer


def daily(roas, cpa, ctr, cvr, freq, start_day=1):
    """Helper to build a list of daily snapshots from parallel metric lists."""
    return [
        {
            "date": f"2026-06-{start_day + i:02d}",
            "roas": r, "cpa": c, "ctr": ct, "cvr": cv, "frequency": f,
            "spend": 600.0, "conversions": 40.0,
        }
        for i, (r, c, ct, cv, f) in enumerate(zip(roas, cpa, ctr, cvr, freq))
    ]


def main() -> None:
    # The account's trailing-30d medians. Everything is scored relative to this,
    # so the same scorer works for a $12-CPA ecom account and an $80-CPA
    # lead-gen account with no reconfiguration.
    baseline = AccountBaseline(roas=3.0, cpa=12.0, ctr=0.018)
    scorer = AdHealthScorer()

    cases = {
        "Healthy, steady": daily(
            roas=[3.2, 3.3, 3.1, 3.4, 3.3, 3.5, 3.4],
            cpa=[11, 11, 12, 10, 11, 10, 10],
            ctr=[0.019] * 7, cvr=[0.031] * 7, freq=[1.4, 1.5, 1.5, 1.6, 1.6, 1.7, 1.7],
        ),
        "Frequency-led fatigue": daily(
            roas=[3.3, 3.2, 3.3, 3.1, 3.2, 3.0, 2.9],   # ROAS barely moves...
            cpa=[11, 11, 12, 12, 12, 13, 13],
            ctr=[0.018] * 7, cvr=[0.030] * 7,
            freq=[1.5, 1.9, 2.3, 2.7, 3.1, 3.5, 3.9],   # ...but frequency is climbing
        ),
        "Gradual decline": daily(
            roas=[3.4, 3.1, 2.8, 2.5, 2.2, 1.9, 1.6],
            cpa=[11, 12, 13, 15, 17, 19, 22],
            ctr=[0.018, 0.017, 0.017, 0.016, 0.015, 0.015, 0.014],
            cvr=[0.030] * 7, freq=[1.5, 1.6, 1.6, 1.7, 1.7, 1.8, 1.8],
        ),
    }

    for name, snapshots in cases.items():
        result = scorer.score(snapshots, baseline)
        print(f"\n{name}")
        print(f"  score {result['score']:>5}  ->  {result['zone']}")
        print(f"  components : {result['components']}")
        print(f"  action     : {result['recommendation']}")

    # A brand-new ad is held as "warming up" — never auto-killed in week one.
    fresh = scorer.score(
        cases["Gradual decline"], baseline, ad_age_hours=36
    )
    print(f"\nSame decline, but ad is 36h old -> {fresh['zone']} "
          f"(auto_action={fresh['auto_action']}, badges={fresh['badges']})")


if __name__ == "__main__":
    main()
