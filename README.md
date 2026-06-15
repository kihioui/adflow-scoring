# AdFlow AI Score

A dependency-light Python module that scores the **health of a Meta (Facebook/Instagram) ad** from its metric time series — and a backtest harness that validates the scoring logic against a simulated ad population.

Extracted from the scoring engine of [AdFlow](https://github.com/kihioui/adflow), a Meta ads automation SaaS.

## The idea

Most ad tools alert when a metric crosses a fixed threshold (e.g. "ROAS below 2.0"). That's reactive, and a single global threshold is wrong for every account — a $12 CPA is great for ecommerce and terrible for lead-gen.

This module produces a single **health score from 0 to 100** (0 = dying, 100 = thriving) built from four interpretable components, normalized to each ad's *own account*. Every number can be explained — there's no black box.

## How the score is built

| Component | Weight | Question it answers |
|-----------|:------:|---------------------|
| **Level** | 35 | Is it performing well *for this account*? (vs the account's trailing-30d median) |
| **Trend** | 30 | Is it improving or dying, how fast? (exp-weighted velocity, R²-dampened) |
| **Fatigue** | 20 | How much life is left? (frequency velocity + CTR/CVR divergence) |
| **Stability** | 15 | Can we trust this ad's behavior? (variance of residuals) |

A few ideas do most of the work:

- **Per-account baselines.** Every metric is scored relative to `account_trailing_30d_median`, so a lead-gen account and an ecom account both score correctly with zero configuration.
- **Exponentially-weighted regression.** The trend slope weights recent buckets far more (`weight = e^(-λ·age)`, half-life ≈ 24h), so it reacts to fresh decay without being whipsawed by it.
- **R²-damping.** `trend = neutral + signal × R² × data_sufficiency`. A noisy slope from 4 buckets contributes almost nothing; a clean 3-day decline contributes fully. This is what stops fresh ads from being flagged as "dying".
- **Level-shift detector.** A median-based check (recent 3-day median vs prior 4-day) catches step-downs that least-squares smooths over — gated by level so an ad still beating its baseline isn't punished for noise.
- **Fatigue signals.** *Frequency velocity* (rate of climb, not the raw value) is the earliest fatigue tell. *CTR/CVR divergence* (clicks holding while conversions fall) catches consideration-stage wear-out that no single metric reveals.
- **Stability.** A steady ROAS 3.5 scores higher than one swinging 2–6, because volatile ads are the ones that collapse without warning.

### Two guardrails

- **Evidence gate** — an ad can't enter the "dying" zone without enough spend/conversions in the window. Below that it gets an `insufficient_data` badge, never a confident wrong number.
- **Learning-phase grace** — ads younger than 72h are held as `warming_up` with auto-actions disabled, so a winner is never killed in its first days.

### Three-zone output

| Score | Zone | Meaning |
|-------|------|---------|
| `< 30` | **Critical** | High probability of decline — auto-action territory |
| `30–70` | **Watch** | Monitor, review before acting |
| `≥ 70` | **Healthy** | Performing well — consider scaling |

## Usage

```python
from scorer import AccountBaseline, AdHealthScorer

# The account's trailing-30d medians — everything is scored relative to this.
baseline = AccountBaseline(roas=3.0, cpa=12.0, ctr=0.018)
scorer = AdHealthScorer()

snapshots = [
    {"date": "2026-06-08", "roas": 3.4, "cpa": 11, "ctr": 0.018, "cvr": 0.030, "frequency": 1.5, "spend": 600, "conversions": 40},
    # ... one dict per day ...
    {"date": "2026-06-14", "roas": 1.6, "cpa": 22, "ctr": 0.014, "cvr": 0.030, "frequency": 1.8, "spend": 600, "conversions": 40},
]

print(scorer.score(snapshots, baseline))
# {'score': 18.0, 'zone': 'Critical', 'components': {'level': 5.9, 'trend': 22.9,
#  'fatigue': 80.1, 'stability': 100.0}, 'badges': [], 'confidence': 0.78,
#  'auto_action': True, 'recommendation': 'Pause or refresh — high probability of decline'}
```

Run `python example.py` for healthy / fatigue / decline / warming-up cases.

## Backtest

The score is only worth anything if it actually separates survivors from deaths. `simulate.py` generates a population of ads across account types and lifecycle archetypes (healthy, gradual decline, frequency-led fatigue, CTR/CVR divergence, volatile collapse, sudden death, fresh-but-fine), each with daily snapshots and a ground-truth label (did it decline 35%+ in the week after scoring). `backtest.py` scores every ad at day 14 using **only prior data** and grades the verdicts.

```bash
python backtest.py
```

Representative output (synthetic population, 600 ads, base death rate ~56%):

```
Death rate by score band:        rule-based   precision 82% | recall 50% | F1 0.63
   0-29   death= ~40%            hybrid       precision 89% | recall 80% | F1 0.84
  30-49   death= ~86%
  50-69   death= ~51%            Fresh-but-fine wrongly flagged Critical: ~1%
  70-100  death=  ~9%            Sudden-death recall: 0% (no leading signal exists)
```

What the harness demonstrates:

- **Band separation** — the headline. An ad in the bottom bands dies far more often than one scoring 70+. That separation is the product: when it says Critical, take it seriously; when it says Healthy, don't worry.
- **Rule-based + logistic escalation.** The rule-based score is the interpretable backbone (high precision). A small logistic layer, trained on the component scores, acts as a *second opinion* that only ever escalates a flag — recovering recall to ~80% without sacrificing explainability.
- **Fresh ads are safe.** The learning-phase grace and R²-damping keep the false-flag rate on healthy-but-jumpy new ads near zero.
- **Honest limits.** Sudden-death cliffs (collapse with no leading indicator) are essentially unpredictable — recall ~0%. The module does not claim to catch what doesn't telegraph.

> ⚠️ These numbers come from the included simulator, which encodes assumptions about how ads decay. They validate that the **logic** is sound, not real-world accuracy. The logistic weights in particular are fit to synthetic outcomes and must be retrained on real data — the architecture transfers, the coefficients do not.

### Plugging in real data

The harness reads a list of daily snapshot dicts. Meta Ads Manager exports daily per-ad reports as CSV (spend, ROAS, CPA, CTR, frequency, conversions) — write a small loader that maps those rows into the snapshot format, point `backtest.py` at them instead of `simulate.py`, and the same evaluation produces a real number.

## Installation

```bash
git clone https://github.com/kihioui/adflow-scoring
cd adflow-scoring
pip install -r requirements.txt
```

Only dependency is `numpy`. Works with Python 3.9+.

## Files

| File | Purpose |
|------|---------|
| `scorer.py` | The scoring engine (`AdHealthScorer`, `AccountBaseline`) |
| `example.py` | Worked examples across ad lifecycles |
| `simulate.py` | Synthetic ad population generator |
| `backtest.py` | Evaluation harness + logistic escalation layer |

## License

MIT — use it freely, attribution appreciated.

---

Built by [Otmane Kihi](https://github.com/kihioui) · UIR Software Engineering · Morocco
