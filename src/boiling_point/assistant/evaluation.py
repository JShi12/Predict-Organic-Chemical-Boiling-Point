"""Helpers shared by the assistant's evaluation scripts: the calibration check
of P(in range) (scripts/ensemble_cvplus.py, Step 2a) and the tool-level
evaluation (scripts/evaluate_assistant.py, Step 7).

Calibration rule, fixed in the plan before any result was seen: for windows
20 K and 40 K wide at centres every 25 K across the compounds' range, in
reliability bins [0, .1, .3, .5, .7, .9, 1] holding at least 30 cases, the
observed rate lies within 0.10 of the mean P, and the 95% bootstrap interval
(resampling compounds) of the Brier skill score over the base rate lies
above 0.
"""
import numpy as np
import pandas as pd

from . import predictor

WIDTHS = (20.0, 40.0)
CENTRE_STEP = 25.0
P_BINS = [0, .1, .3, .5, .7, .9, 1.0001]
MIN_BIN_CASES, MAX_GAP = 30, 0.10
N_BOOT, SEED = 1000, 0
Z95 = 1.959963984540054


def window_centres(y) -> np.ndarray:
    """Centres every 25 K from below the lowest to above the highest value."""
    return np.arange(np.floor(np.min(y) / CENTRE_STEP) * CENTRE_STEP, np.max(y) + CENTRE_STEP, CENTRE_STEP)


def window_grid(samples, y, mol_ids, widths=WIDTHS) -> pd.DataFrame:
    """P(in window) and whether the true value is in it, for every compound
    and window on the grid (window ends included)."""
    y = np.asarray(y, dtype=float)
    rows = []
    for width in widths:
        for c in window_centres(y):
            lo, hi = c - width / 2, c + width / 2
            rows.append(pd.DataFrame({"width": width, "centre": c, "mol_id": np.asarray(mol_ids),
                                      "p": predictor.prob_in_range(samples, lo, hi), "hit": (y >= lo) & (y <= hi)}))
    return pd.concat(rows, ignore_index=True)


def brier_skill_ci(g: pd.DataFrame, rng, n_boot: int = N_BOOT) -> tuple:
    """Brier skill over the base rate, with a 95% bootstrap interval over compounds."""
    agg = g.assign(se=(g.p - g.hit) ** 2).groupby("mol_id").agg(se=("se", "sum"), n=("p", "size"), h=("hit", "sum"))
    se, n, h = agg["se"].to_numpy(), agg["n"].to_numpy(), agg["h"].to_numpy()

    def skill(w):
        N = (w * n).sum()
        base = (w * h).sum() / N
        return 1 - ((w * se).sum() / N) / (base * (1 - base))
    boot = [skill(rng.multinomial(len(n), np.full(len(n), 1 / len(n)))) for _ in range(n_boot)]
    return skill(np.ones(len(n))), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def reliability(g: pd.DataFrame) -> pd.DataFrame:
    rel = (g.assign(bin=pd.cut(g.p, P_BINS, right=False))
           .groupby("bin", observed=True).agg(n=("p", "size"), mean_p=("p", "mean"), observed=("hit", "mean"))
           .reset_index())
    rel["gap"] = rel.observed - rel.mean_p
    rel["counted"] = rel.n >= MIN_BIN_CASES
    return rel


def calibration_check(g: pd.DataFrame, rng) -> tuple:
    """(reliability table, {passes, largest_gap, brier_skill, brier_skill_ci}) for one window width."""
    rel = reliability(g)
    skill, lo, hi = brier_skill_ci(g, rng)
    gaps = rel.loc[rel.counted, "gap"].abs()
    return rel, {"passes": bool((gaps <= MAX_GAP).all() and lo > 0),
                 "largest_gap": float(gaps.max()) if len(gaps) else float("nan"),
                 "brier_skill": float(skill), "brier_skill_ci": [lo, hi]}


def wilson(k: int, n: int, z: float = Z95) -> tuple:
    """Wilson score interval for a binomial proportion (Wilson 1927, JASA 22:209)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)
