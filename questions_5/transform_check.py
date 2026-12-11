"""Question 5: which transform of the rate axes fits the league data best?

The four rate axes (contact, blocked, voluntary_exit, commendation) are long-tailed, and
a Gaussian mixture spends components on long tails. We compare candidate transforms by
fitting the mixture on each and scoring it on the ORIGINAL rate scale. A BIC computed on
transformed axes cannot be compared across transforms, because each variant measures
likelihood in its own units. Adding the log-Jacobian of the transform (the Box-Cox
argument) turns every variant's density back into a density of the same smoothed rates.
For a z-scored axis z = (f(x) - m) / s, log|dz/dx| = log|f'(x)| - log s. The other axes
are identical across variants, so only the rate axes need the correction.

For each variant we also record whether the full-data fit at its own BIC choice contains
a pro component. It shows that "is there a pro group?" depends on the transform, which
is why the shared model picks the transform by fit and the number of components by a
stated rule (`provisional_posteriors.choose_k`), not by whether pros appear.

Run: python questions_5/transform_check.py   (writes output/q5_transform_check.json)
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import skew

import league_axes as la
import provisional_posteriors as pp

OUTPUT_FILE = pp.OUTPUT / "q5_transform_check.json"

TRANSFORMS = {
    "log": (np.log, lambda x: 1.0 / x),
    "sqrt": (np.sqrt, lambda x: 0.5 / np.sqrt(x)),
    "none": (lambda x: x, lambda x: np.ones_like(x)),
}
# Transform for (contact, blocked, voluntary_exit) and for commendation.
VARIANTS = {
    "log, all four rates (shared model)": ("log", "log"),
    "square root, all four rates": ("sqrt", "sqrt"),
    "square root on three, commendation untransformed (earlier version)": ("sqrt", "none"),
    "log on three, commendation untransformed": ("log", "none"),
    "no transform": ("none", "none"),
}
MISCONDUCT_RATES = ("contact", "blocked", "voluntary_exit")


def variant_matrix(data: dict, name: str) -> tuple[np.ndarray, dict, float, dict[str, float]]:
    """Mixture matrix, axes dict, summed log-Jacobian and per-rate skewness for one variant."""
    three, comm = VARIANTS[name]
    axes = la.build_axes(data)
    rates = la.smoothed_rates(data)
    log_jacobian = 0.0
    skewness = {}
    for axis, x in rates.items():
        f, df = TRANSFORMS[comm if axis == "commendation" else three]
        axes[axis] = f(x)
        if not np.all(np.isfinite(axes[axis])):
            raise ValueError(f"{name}: transformed {axis} has non-finite values")
        log_jacobian += float(np.sum(np.log(np.abs(df(x)))) - len(x) * np.log(axes[axis].std()))
        # Skewness shows the long tails a Gaussian component would have to chase.
        skewness[axis] = float(skew(axes[axis]))
    return la.axes_matrix(axes), axes, log_jacobian, skewness


def score_variant(name: str) -> dict:
    ids, data = la.load_league()
    Z, axes, log_jacobian, skewness = variant_matrix(data, name)
    by_k = {}
    for k in pp.K_RANGE:
        own = float(pp.fit_mixture(Z, k).bic(Z))
        by_k[k] = {"bic_own_scale": own, "bic_original_scale": own - 2 * log_jacobian}
    best_k = min(by_k, key=lambda k: by_k[k]["bic_original_scale"])
    try:
        _, profiles = pp.fit_types(Z, data, axes, best_k)
        top = max((p for p in profiles if p["type"] == "pro"), key=lambda p: p["players"])
        pro_at_best = f"yes: {top['players']} players, technique {top['technique']:.2f}, win rate {top['win_rate']:.2f}"
    except RuntimeError as err:  # a missing type is the finding here, not a failure of the check
        pro_at_best = "no: " + str(err).splitlines()[0]
    return {"variant": name, "transforms": dict(zip(("misconduct rates", "commendation"), VARIANTS[name])),
            "rate_skewness": skewness, "log_jacobian": log_jacobian, "bic_by_k": by_k, "best_k": best_k,
            "best_bic_original_scale": by_k[best_k]["bic_original_scale"], "pro_component_at_best_k": pro_at_best}


def main() -> None:
    with ProcessPoolExecutor(max_workers=len(VARIANTS)) as pool:
        results = list(pool.map(score_variant, VARIANTS))
    best = min(r["best_bic_original_scale"] for r in results)
    for r in results:
        r["delta_bic_vs_best_variant"] = r["best_bic_original_scale"] - best
    results.sort(key=lambda r: r["best_bic_original_scale"])
    OUTPUT_FILE.write_text(json.dumps({
        "method": "Gaussian mixture BIC on the original smoothed-rate scale (own-scale BIC minus 2 x log-Jacobian); lower is better",
        "variants": results}, indent=2))
    for r in results:
        print(f"{r['variant']:<70} best k {r['best_k']:>2}  dBIC {r['delta_bic_vs_best_variant']:>8.0f}  pro at best k: {r['pro_component_at_best_k'][:60]}")
    print(f"Wrote {OUTPUT_FILE.relative_to(la.ROOT)}")


if __name__ == "__main__":
    main()
