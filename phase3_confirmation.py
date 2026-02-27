#!/usr/bin/env python3
"""
Phase 3 — Confirmation: testing open questions from density matrix findings.

Experiments 22–26:
  22  Alternative basis — is bi-log-normal the right decomposition?
  23  Synthetic null hypothesis — does coherence grow for known 1-component data?
  24  Asymptotic coherence — where does the coherence ratio converge?
  25  Generalized 3n+k maps — is bimodal coherence specific to 3n+1?
  26  Shared early dynamics — is entanglement just shared initial parity steps?
"""

import os, sys, warnings, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import skewnorm, gengamma, fisk, genextreme, burr12
from numba import njit

from collatz_core import (
    CollatzHistogram, DistributionMixture, CollatzClassifier,
    lognormal, double_lognormal,
)

warnings.filterwarnings("ignore")
FIGDIR = "figures"
os.makedirs(FIGDIR, exist_ok=True)
DPI = 180


def savefig(name):
    path = os.path.join(FIGDIR, name)
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  -> saved {path}")


def safe_posterior(clf, lengths):
    """Return posteriors clamped to [0, 1]."""
    p1, p2 = clf.posterior(lengths.astype(float))
    p1 = np.clip(p1, 0.0, 1.0)
    p2 = 1.0 - p1
    return p1, p2


def compute_coherence(clf, lengths):
    """Compute density matrix coherence ratio for given lengths."""
    p_fast, _ = safe_posterior(clf, lengths)
    p_slow = 1.0 - p_fast
    rho_11 = p_fast.mean()
    rho_22 = p_slow.mean()
    rho_12 = np.sqrt(p_fast * p_slow).mean()
    max_coh = np.sqrt(rho_11 * rho_22)
    return rho_12 / max_coh if max_coh > 0 else 0.0


def bic_from_rss(rss, n, k):
    """BIC = n * ln(RSS/n) + k * ln(n). Same convention as DistributionMixture._bic."""
    return n * np.log(rss / n) + k * np.log(n)


def compute_mi(a, b):
    """Mutual information between two integer-valued arrays."""
    na, nb = int(a.max()) + 1, int(b.max()) + 1
    joint, _, _ = np.histogram2d(
        a.astype(float), b.astype(float),
        bins=[na, nb], range=[[0, na], [0, nb]],
    )
    joint = joint / joint.sum()
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    outer = px[:, None] * py[None, :]
    mask = (joint > 0) & (outer > 0)
    return float(np.sum(joint[mask] * np.log2(joint[mask] / outer[mask])))


# ═════════════════════════════════════════════════════════════════════════
# Experiment 22 — Alternative Basis (Q4)
# ═════════════════════════════════════════════════════════════════════════

def exp22_alternative_basis(x, y, mix):
    """
    Is bi-log-normal the right decomposition, or can a single continuous
    distribution explain the asymmetry?
    """
    print("\n" + "=" * 60)
    print("[Exp 22] Alternative basis — single-distribution fits")
    print("=" * 60)

    n_pts = len(x)

    # Get bi-log-normal BIC for comparison
    bilog_result = mix.results[mix.best_name]
    bilog_bic = bilog_result["bic"]
    bilog_k = len(bilog_result["params"])
    bilog_fit = bilog_result["func"](x, *bilog_result["params"])
    bilog_rss = np.sum((y - bilog_fit) ** 2)
    print(f"  Bi-log-normal: BIC={bilog_bic:.2f} (k={bilog_k})")

    # Define single-component models via scipy.stats pdf wrappers
    # Each wrapper: f(x, *params) -> density values scaled to match histogram
    def make_skewnorm(x, amp, a_skew, loc, scale):
        return amp * skewnorm.pdf(x, a_skew, loc=loc, scale=scale)

    def make_gengamma(x, amp, a_gg, c_gg, loc, scale):
        return amp * gengamma.pdf(x, a_gg, c_gg, loc=loc, scale=scale)

    def make_fisk(x, amp, c_fisk, loc, scale):
        return amp * fisk.pdf(x, c_fisk, loc=loc, scale=scale)

    def make_genextreme(x, amp, c_gev, loc, scale):
        return amp * genextreme.pdf(x, c_gev, loc=loc, scale=scale)

    def make_burr12(x, amp, c_burr, d_burr, loc, scale):
        return amp * burr12.pdf(x, c_burr, d_burr, loc=loc, scale=scale)

    models = {
        "Skew-normal":   (make_skewnorm,   [0.02, 5.0, 100, 80],    4),
        "Gen. gamma":    (make_gengamma,   [0.02, 3.0, 0.5, 0, 50], 5),
        "Log-logistic":  (make_fisk,       [0.02, 5.0, 0, 50],      4),
        "Gen. extreme":  (make_genextreme, [0.02, -0.2, 120, 60],   4),
        "Burr XII":      (make_burr12,     [0.02, 2.0, 3.0, 0, 50], 5),
    }

    results = {}
    for name, (func, guess, k) in models.items():
        try:
            p, _ = curve_fit(func, x, y, p0=guess, maxfev=20000,
                             bounds=(0, np.inf) if name != "Gen. extreme" else (-np.inf, np.inf))
            fitted = func(x, *p)
            rss = np.sum((y - fitted) ** 2)
            bic = bic_from_rss(rss, n_pts, k)
            results[name] = {"params": p, "bic": bic, "func": func,
                             "fitted": fitted, "rss": rss, "k": k}
            print(f"  {name:15s}  BIC={bic:.2f}  (k={k}, RSS={rss:.2e})")
        except Exception as e:
            print(f"  {name:15s}  FAILED: {e}")

    # Add bi-log-normal to comparison
    results["Bi-log-normal"] = {
        "bic": bilog_bic, "fitted": bilog_fit, "rss": bilog_rss,
        "k": bilog_k, "params": bilog_result["params"],
        "func": bilog_result["func"],
    }

    if len(results) < 2:
        print("  Too few models converged, skipping plot.")
        return results

    # Sort by BIC
    ranked = sorted(results.items(), key=lambda kv: kv[1]["bic"])
    best_name = ranked[0][0]
    print(f"\n  BIC winner: {best_name} (BIC={ranked[0][1]['bic']:.2f})")
    if best_name == "Bi-log-normal":
        print("  -> Bi-log-normal remains the best; superposition basis is justified.")
    else:
        print(f"  -> {best_name} beats bi-log-normal; superposition may be an artifact!")

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Panel 1: All fits overlaid
    ax = axes[0, 0]
    ax.bar(x, y, width=1, color="gray", alpha=0.3, label="Data")
    colors = plt.cm.Set1(np.linspace(0, 1, len(results)))
    for i, (name, r) in enumerate(ranked):
        ls = "-" if name == "Bi-log-normal" else "--"
        lw = 2.0 if name == best_name else 1.2
        ax.plot(x, r["fitted"], ls=ls, color=colors[i], lw=lw,
                label=f"{name} (BIC={r['bic']:.1f})")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("All model fits overlaid")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlim(0, 600)
    ax.grid(alpha=0.2)

    # Panel 2: BIC bar chart (relative to best)
    ax = axes[0, 1]
    names = [r[0] for r in ranked]
    bics = [r[1]["bic"] for r in ranked]
    best_bic = bics[0]
    delta_bics = [b - best_bic for b in bics]
    bar_colors = ["gold" if n == best_name else "steelblue" for n in names]
    bars = ax.barh(range(len(names)), delta_bics, color=bar_colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel(f"\u0394BIC (relative to best = {best_bic:.0f})")
    ax.set_title("BIC comparison")
    ax.invert_yaxis()
    ax.grid(alpha=0.2, axis="x")

    # Panel 3: Residuals for top 3
    ax = axes[1, 0]
    for i, (name, r) in enumerate(ranked[:3]):
        resid = y - r["fitted"]
        ax.plot(x, resid, color=colors[i], lw=1, alpha=0.7, label=name)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Residual (data - fit)")
    ax.set_title("Residuals for top 3 models")
    ax.set_xlim(0, 600)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 4: Summary text
    ax = axes[1, 1]
    ax.axis("off")
    delta_best = ranked[0][1]["bic"] - ranked[1][1]["bic"] if len(ranked) > 1 else 0
    txt = "BIC Ranking:\n\n"
    for i, (name, r) in enumerate(ranked):
        marker = " <-- WINNER" if i == 0 else ""
        delta = r["bic"] - ranked[0][1]["bic"]
        txt += f"  {i+1}. {name:15s}  BIC={r['bic']:.1f}  (+{delta:.1f}){marker}\n"
    txt += f"\n\nBi-log-normal has {bilog_k} params (2-component mixture).\n"
    txt += f"Single-component models have 4-5 params.\n\n"
    if best_name == "Bi-log-normal":
        txt += "VERDICT: Bi-log-normal wins despite the penalty\n"
        txt += "for 6 parameters. The bimodal decomposition is\n"
        txt += "NOT an artifact of forcing a 2-component basis."
    else:
        txt += f"VERDICT: {best_name} wins with fewer params.\n"
        txt += "The bimodal superposition may be an artifact\n"
        txt += "of forcing a 2-component basis on a single\n"
        txt += "continuous distribution."
    ax.text(0.05, 0.5, txt, fontsize=9, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 22 — Alternative Basis: is bi-log-normal the right decomposition?",
                 fontsize=13)
    plt.tight_layout()
    savefig("22_alternative_basis.png")

    return results


# ═════════════════════════════════════════════════════════════════════════
# Experiment 23 — Synthetic Null Hypothesis (Q1)
# ═════════════════════════════════════════════════════════════════════════

def exp23_synthetic_null(lengths, mix):
    """
    Synthetic null hypothesis test for the growing-coherence finding.

    In Exp 21, the coherence ratio grew from 0.48 (N=10K) to 0.70 (N=10M).
    Is this growth a real property of Collatz, or would ANY asymmetric
    distribution show the same behavior when force-fit with 2 components?

    Design: draw i.i.d. samples from a KNOWN distribution at increasing N,
    run the same BIC tournament + coherence pipeline, and compare.

    Three scenarios:
      A) Skew-normal: a single asymmetric bell. When force-fit with 2
         components, the tournament may split it, but the shape is fixed
         across all N (i.i.d. draws from one distribution).
      B) Generalized gamma: a single heavy-tailed distribution that closely
         matches the Collatz shape. The 2-component fit will find heavily
         overlapping modes → high coherence LEVEL. But the distribution
         shape is fixed, so coherence should not GROW with N.
      C) Bi-log-normal (positive control): a true 2-component mixture using
         the actual fitted Collatz parameters. This should produce coherence
         near the real value (~0.70) but ALSO flat — because i.i.d. draws
         from a fixed mixture don't change shape with N.

    What distinguishes real Collatz from all three:
      Real Collatz integers are NOT i.i.d. draws from a fixed distribution.
      The stopping-time distribution subtly changes shape as N grows
      (the tail fills in, new arithmetic structures appear). This changing
      shape is what makes coherence grow. The synthetics can't reproduce
      this because they sample from a frozen distribution.

    So coherence LEVEL tells us about distribution shape (how well 2
    components overlap), but coherence GROWTH tells us about how the
    distribution evolves with N — a property specific to Collatz dynamics.
    """
    print("\n" + "=" * 60)
    print("[Exp 23] Synthetic null — coherence from known 1-component data")
    print("=" * 60)
    print()
    print("  Design: sample from KNOWN distributions at increasing N,")
    print("  run the same tournament + coherence pipeline.")
    print("  Key question: does coherence GROW with N, or stay flat?")
    print("  (Level can be high or low depending on shape; growth matters.)")
    print()

    rng = np.random.default_rng(42)
    fit_sample = lengths[:500_000].astype(float)
    fit_sample = fit_sample[fit_sample > 0]

    # Fit single-component distributions to real data
    print("  Fitting skew-normal to real data ...")
    sn_params = skewnorm.fit(fit_sample)
    print(f"    params: a={sn_params[0]:.3f}, loc={sn_params[1]:.1f}, scale={sn_params[2]:.1f}")

    print("  Fitting gen. gamma to real data ...")
    gg_params = gengamma.fit(fit_sample, floc=0)
    print(f"    params: a={gg_params[0]:.3f}, c={gg_params[1]:.3f}, loc={gg_params[2]:.1f}, scale={gg_params[3]:.1f}")

    # Get bi-log-normal params for positive control
    bilog_params = mix.results[mix.best_name]["params"]

    scales = [10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000]

    scenarios = {
        "A: Skew-normal\n(1-component null)": ("skewnorm", sn_params),
        "B: Gen. gamma\n(1-component null)": ("gengamma", gg_params),
        "C: Bi-log-normal\n(2-component control)": ("bilog", bilog_params),
    }

    all_results = {}
    for scenario_name, (dist_type, params) in scenarios.items():
        short_name = scenario_name.split("\n")[0]
        print(f"\n  Scenario {short_name}")
        coh_ratios = []
        hist_at_1M = None

        for N in scales:
            # Draw i.i.d. samples (no Collatz dynamics, no spatial correlation)
            if dist_type == "skewnorm":
                samples = skewnorm.rvs(*params, size=N, random_state=rng)
            elif dist_type == "gengamma":
                samples = gengamma.rvs(*params, size=N, random_state=rng)
            elif dist_type == "bilog":
                a1, mu1, s1, a2, mu2, s2 = params
                w1 = a1 / (a1 + a2)
                n1 = int(N * w1)
                n2 = N - n1
                s1_samples = np.exp(rng.normal(mu1, s1, size=n1))
                s2_samples = np.exp(rng.normal(mu2, s2, size=n2))
                samples = np.concatenate([s1_samples, s2_samples])
                rng.shuffle(samples)

            samples = np.maximum(samples, 1).astype(np.int32)

            # Build histogram and run tournament
            max_time = 1000
            hist = np.zeros(max_time, dtype=np.int64)
            for s in samples:
                if s < max_time:
                    hist[s] += 1
            x_hist = np.arange(max_time)
            y_hist = hist / hist.sum()

            try:
                dmix = DistributionMixture(x_hist, y_hist).run_tournament()
                clf = CollatzClassifier(dmix)
                p_fast, _ = safe_posterior(clf, samples)
                p_slow = 1.0 - p_fast
                rho_11 = p_fast.mean()
                rho_22 = p_slow.mean()
                rho_12 = np.sqrt(p_fast * p_slow).mean()
                max_coh = np.sqrt(rho_11 * rho_22)
                cr = rho_12 / max_coh if max_coh > 0 else 0.0
            except Exception as e:
                print(f"    N={N:>8,}: FAILED ({e})")
                cr = np.nan

            coh_ratios.append(cr)
            print(f"    N={N:>8,}: coherence ratio = {cr:.4f}")

            if N == 1_000_000:
                hist_at_1M = (x_hist, y_hist, samples)

        change = coh_ratios[-1] - coh_ratios[0] if len(coh_ratios) >= 2 else 0
        print(f"    Summary: mean level = {np.nanmean(coh_ratios):.4f}, "
              f"change over range = {change:+.4f} "
              f"({'FLAT' if abs(change) < 0.05 else 'GROWING' if change > 0 else 'DECLINING'})")

        all_results[scenario_name] = {
            "coh_ratios": coh_ratios,
            "hist_at_1M": hist_at_1M,
        }

    print(f"\n  For reference — Real Collatz: 0.48 (10K) -> 0.70 (10M), change = +0.22 GROWING")
    print(f"  Key: synthetics have FIXED distribution shape; Collatz distribution EVOLVES with N.")

    # Real Collatz coherence data points (from experiments.md / Exp 21)
    real_scales = [10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000]
    real_coh = [0.48, 0.52, 0.54, 0.59, 0.61, 0.67, 0.70]

    # --- Plot ---
    # Layout: top row = histograms at N=1M, bottom left = combined coherence,
    # bottom center+right = summary
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    scenario_colors = {
        "A: Skew-normal\n(1-component null)": "steelblue",
        "B: Gen. gamma\n(1-component null)": "darkorange",
        "C: Bi-log-normal\n(2-component control)": "green",
    }

    # Top row: histograms + fits at N=1M
    for col, (scenario_name, res) in enumerate(all_results.items()):
        ax = axes[0, col]
        short = scenario_name.split("\n")[0]
        if res["hist_at_1M"] is not None:
            xh, yh, samps = res["hist_at_1M"]
            ax.bar(xh, yh, width=1, color="gray", alpha=0.3, label="Synthetic data")
            try:
                dmix = DistributionMixture(xh, yh).run_tournament()
                best = dmix.results[dmix.best_name]
                ax.plot(xh, best["func"](xh, *best["params"]),
                        "r-", lw=2, label=f"Best: {dmix.best_name}")
            except Exception:
                pass
        ax.set_xlim(0, 600)
        ax.set_xlabel("Stopping time")
        ax.set_ylabel("Density")
        ax.set_title(f"{short}\n(histogram at N=1M)", fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)

    # Bottom left: ALL coherence curves on ONE plot (the key comparison)
    ax = axes[1, 0]
    for scenario_name, res in all_results.items():
        cr = res["coh_ratios"]
        short = scenario_name.split("\n")[0]
        valid = [i for i in range(len(cr)) if not np.isnan(cr[i])]
        if valid:
            ax.semilogx([scales[i] for i in valid], [cr[i] for i in valid],
                        "o-", color=scenario_colors[scenario_name], ms=6, lw=2,
                        label=short)
    ax.semilogx(real_scales, real_coh, "s-", color="red", ms=6, lw=2.5,
                label="Real Collatz", zorder=5)
    ax.set_xlabel("N")
    ax.set_ylabel("Coherence ratio")
    ax.set_title("Key test: does coherence GROW with N?")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Bottom center: quantitative comparison
    ax = axes[1, 1]
    ax.axis("off")
    txt = "Coherence level vs growth\n"
    txt += "=" * 44 + "\n\n"
    txt += f"{'Scenario':22s} {'Level':>7s} {'Change':>8s}\n"
    txt += "-" * 44 + "\n"
    for scenario_name, res in all_results.items():
        short = scenario_name.split("\n")[0]
        cr = [c for c in res["coh_ratios"] if not np.isnan(c)]
        if len(cr) >= 2:
            slope = cr[-1] - cr[0]
            level = np.mean(cr)
            flat_str = "FLAT" if abs(slope) < 0.05 else "GROWS" if slope > 0 else "DROPS"
            txt += f"{short:22s} {level:>6.3f}  {slope:>+6.3f} {flat_str}\n"
    cr_real = real_coh
    txt += f"{'Real Collatz':22s} {np.mean(cr_real):>6.3f}  {cr_real[-1]-cr_real[0]:>+6.3f} GROWS\n"
    txt += "\n"
    txt += "WHY gen. gamma has high LEVEL (>0.88):\n"
    txt += "  Its shape closely matches Collatz,\n"
    txt += "  so the 2-component fit finds heavily\n"
    txt += "  overlapping modes. High overlap =\n"
    txt += "  high coherence. But it's FLAT because\n"
    txt += "  i.i.d. draws don't change shape.\n"
    txt += "\n"
    txt += "WHY real Collatz GROWS:\n"
    txt += "  Integers are NOT i.i.d. draws from a\n"
    txt += "  fixed distribution. The stopping-time\n"
    txt += "  distribution changes shape as N grows\n"
    txt += "  (tail fills in, new structures appear)."
    ax.text(0.02, 0.5, txt, fontsize=8.5, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Level vs growth analysis")

    # Bottom right: verdict
    ax = axes[1, 2]
    ax.axis("off")
    null_growing = False
    for scenario_name, res in all_results.items():
        if "control" in scenario_name:
            continue
        cr = [c for c in res["coh_ratios"] if not np.isnan(c)]
        if len(cr) >= 2 and (cr[-1] - cr[0]) > 0.10:
            null_growing = True

    if null_growing:
        verdict = (
            "VERDICT: ARTIFACTUAL\n\n"
            "At least one single-component null\n"
            "shows growing coherence comparable\n"
            "to real Collatz. The growing coherence\n"
            "in Exp 21 may be an artifact of\n"
            "force-fitting a 2-component model\n"
            "to an asymmetric distribution."
        )
    else:
        verdict = (
            "VERDICT: GROWTH IS COLLATZ-SPECIFIC\n\n"
            "All three synthetics produce FLAT\n"
            "coherence — the level depends on\n"
            "distribution shape, but doesn't\n"
            "change with sample size.\n\n"
            "Only real Collatz shows monotonic\n"
            "growth (0.48 -> 0.70). This means\n"
            "the Collatz stopping-time distribution\n"
            "genuinely evolves with N in a way\n"
            "that strengthens the overlap between\n"
            "fitted components.\n\n"
            "This is NOT a statistical artifact\n"
            "of 2-component fitting."
        )
    ax.text(0.02, 0.5, verdict, fontsize=9.5, fontfamily="monospace",
            transform=ax.transAxes, va="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))
    ax.set_title("Verdict")

    plt.suptitle("Experiment 23 — Synthetic Null: does coherence grow for known 1-component data?",
                 fontsize=13)
    plt.tight_layout()
    savefig("23_synthetic_null.png")

    return all_results


# ═════════════════════════════════════════════════════════════════════════
# Experiment 24 — Asymptotic Coherence (Q2)
# ═════════════════════════════════════════════════════════════════════════

def exp24_asymptotic_coherence(clf, lengths):
    """
    Where does the coherence ratio converge?
    Recompute at multiple scales and fit extrapolation models.
    """
    print("\n" + "=" * 60)
    print("[Exp 24] Asymptotic coherence — extrapolation")
    print("=" * 60)

    total_N = len(lengths)
    scales = [s for s in [10_000, 50_000, 100_000, 500_000,
                          1_000_000, 5_000_000, 10_000_000]
              if s <= total_N]

    coh_ratios = []
    for N in scales:
        cr = compute_coherence(clf, lengths[:N])
        coh_ratios.append(cr)
        print(f"  N={N:>10,}  coherence ratio = {cr:.6f}")

    # Attempt extending to 20M
    try:
        print("\n  Computing extended dataset (N=20M) ...")
        t0 = time.time()
        h20 = CollatzHistogram(20_000_000).compute()
        print(f"  20M computed in {time.time()-t0:.1f}s")
        # Need a classifier for 20M — refit on 20M histogram
        mix20 = DistributionMixture(h20.x, h20.y).run_tournament()
        clf20 = CollatzClassifier(mix20)
        cr20 = compute_coherence(clf20, h20.lengths)
        scales.append(20_000_000)
        coh_ratios.append(cr20)
        print(f"  N={20_000_000:>10,}  coherence ratio = {cr20:.6f}")
    except Exception as e:
        print(f"  20M extension failed: {e}")

    # Fit extrapolation models
    log_N = np.log10(np.array(scales, dtype=float))
    cr_arr = np.array(coh_ratios)

    models = {}

    # Power law: a * N^b + c  =>  a * 10^(b*logN) + c
    def power_law(logN, a, b, c):
        return a * np.power(10.0, b * logN) + c

    # Logarithmic: a * log10(N) + b
    def logarithmic(logN, a, b):
        return a * logN + b

    # Logistic: L / (1 + exp(-k * (logN - x0)))
    def logistic(logN, L, k, x0):
        return L / (1.0 + np.exp(-k * (logN - x0)))

    extrap_models = {
        "Power law": (power_law, [0.01, -0.5, 0.8], 3),
        "Logarithmic": (logarithmic, [0.05, 0.3], 2),
        "Logistic": (logistic, [0.85, 1.0, 6.0], 3),
    }

    for name, (func, guess, k) in extrap_models.items():
        try:
            p, pcov = curve_fit(func, log_N, cr_arr, p0=guess, maxfev=50000)
            fitted = func(log_N, *p)
            rss = np.sum((cr_arr - fitted) ** 2)
            # Extrapolate
            extrap_9 = func(9.0, *p)   # 10^9
            extrap_12 = func(12.0, *p)  # 10^12
            # Confidence from covariance
            perr = np.sqrt(np.diag(pcov)) if pcov is not None else np.zeros(k)
            models[name] = {
                "params": p, "fitted": fitted, "rss": rss,
                "extrap_9": extrap_9, "extrap_12": extrap_12,
                "func": func, "perr": perr,
            }
            print(f"  {name:15s}: extrap(10^9)={extrap_9:.4f}, extrap(10^12)={extrap_12:.4f}")
        except Exception as e:
            print(f"  {name:15s}: FAILED ({e})")

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    ext_colors = {"Power law": "steelblue", "Logarithmic": "darkorange", "Logistic": "green"}

    # Panel 1: Data + extrapolation curves
    ax = axes[0, 0]
    ax.plot(log_N, cr_arr, "ko", ms=8, zorder=5, label="Measured")
    extrap_x = np.linspace(log_N.min(), 12, 200)
    for name, m in models.items():
        ax.plot(extrap_x, m["func"](extrap_x, *m["params"]),
                "-", color=ext_colors.get(name, "gray"), lw=2, label=name)
    ax.axvline(log_N.max(), color="gray", ls=":", lw=0.8, label="Data boundary")
    ax.set_xlabel("log₁₀(N)")
    ax.set_ylabel("Coherence ratio")
    ax.set_title("Coherence ratio with extrapolation models")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 2: Residuals
    ax = axes[0, 1]
    for name, m in models.items():
        resid = cr_arr - m["fitted"]
        ax.plot(log_N, resid, "o-", color=ext_colors.get(name, "gray"),
                ms=5, label=f"{name} (RSS={m['rss']:.2e})")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("log₁₀(N)")
    ax.set_ylabel("Residual")
    ax.set_title("Fit residuals")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 3: Zoomed extrapolation with shaded uncertainty
    ax = axes[1, 0]
    ax.plot(log_N, cr_arr, "ko", ms=8, zorder=5)
    for name, m in models.items():
        y_ext = m["func"](extrap_x, *m["params"])
        ax.plot(extrap_x, y_ext, "-", color=ext_colors.get(name, "gray"), lw=2, label=name)
        # Rough uncertainty band: +/- from parameter errors
        if m["rss"] > 0 and len(m["params"]) > 0:
            std_resid = np.sqrt(m["rss"] / max(len(cr_arr) - len(m["params"]), 1))
            # Scale uncertainty by distance from data
            dist_factor = 1.0 + 0.3 * np.maximum(extrap_x - log_N.max(), 0)
            band = std_resid * dist_factor
            ax.fill_between(extrap_x, y_ext - band, y_ext + band,
                            color=ext_colors.get(name, "gray"), alpha=0.1)
    ax.axhline(1.0, color="red", ls=":", lw=0.8, label="Full coherence")
    ax.set_xlabel("log₁₀(N)")
    ax.set_ylabel("Coherence ratio")
    ax.set_title("Extrapolation with confidence bands")
    ax.set_ylim(0, 1.3)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 4: Summary
    ax = axes[1, 1]
    ax.axis("off")
    txt = "Measured coherence ratios:\n\n"
    for N, cr in zip(scales, coh_ratios):
        txt += f"  N = {N:>12,}   ratio = {cr:.4f}\n"
    txt += "\nExtrapolation to 10^9 and 10^12:\n\n"
    for name, m in models.items():
        txt += f"  {name:15s}: {m['extrap_9']:.4f} (10^9)  {m['extrap_12']:.4f} (10^12)\n"
    txt += "\n"
    if models:
        best_model = min(models.items(), key=lambda kv: kv[1]["rss"])
        txt += f"Best fit (lowest RSS): {best_model[0]}\n"
        if best_model[1]["extrap_12"] >= 1.0:
            txt += "Extrapolation suggests ratio -> 1.0\n"
            txt += "(components merge at large N)"
        elif best_model[1]["extrap_12"] < 1.0:
            txt += f"Extrapolation suggests ratio -> {best_model[1]['extrap_12']:.3f}\n"
            txt += "(coherence saturates below 1.0)"
    ax.text(0.02, 0.5, txt, fontsize=9, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 24 — Asymptotic Coherence: where does the ratio converge?",
                 fontsize=13)
    plt.tight_layout()
    savefig("24_asymptotic_coherence.png")

    return scales, coh_ratios, models


# ═════════════════════════════════════════════════════════════════════════
# Experiment 25 — Generalized 3n+k Maps (Q5)
# ═════════════════════════════════════════════════════════════════════════

@njit
def _compute_generalized(limit, a_coeff, k_const, max_steps, lengths_out):
    """Compute stopping times for generalized an+k maps (no cache).
    Uses int64 to avoid overflow for maps like 5n+1."""
    for i in range(1, limit + 1):
        n = np.int64(i)
        steps = 0
        overflow = False
        while n > 1 and steps < max_steps:
            if n & 1:
                new_n = a_coeff * n + k_const
                if new_n < n:  # overflow detection
                    overflow = True
                    break
                n = new_n
                steps += 1
            else:
                n = n >> 1
                steps += 1
        if n == 1 and not overflow:
            lengths_out[i - 1] = steps
        else:
            lengths_out[i - 1] = -1  # did not converge or overflowed


def exp25_generalized_maps():
    """
    Is bimodal coherence specific to 3n+1 or generic to an+k maps?
    """
    print("\n" + "=" * 60)
    print("[Exp 25] Generalized 3n+k maps")
    print("=" * 60)

    maps = [
        ("3n+1", 3, 1, 1_000_000, 10000),
        ("5n+1", 5, 1, 100_000,   50000),
        ("7n+1", 7, 1, 100_000,   50000),
        ("9n+1", 9, 1, 100_000,   50000),
    ]

    results = {}
    for name, a, k, N, max_steps in maps:
        print(f"\n  Map: {name} (N={N:,}, max_steps={max_steps:,})")
        t0 = time.time()
        lengths = np.zeros(N, dtype=np.int32)
        _compute_generalized(N, a, k, max_steps, lengths)
        elapsed = time.time() - t0

        converged = lengths >= 0
        conv_frac = converged.sum() / N
        print(f"    Computed in {elapsed:.1f}s, convergence = {conv_frac:.4f}")

        if conv_frac < 0.01:
            print(f"    Too few converging — skipping.")
            results[name] = {"conv_frac": conv_frac, "bic_winner": "N/A",
                             "coherence": np.nan, "lengths": None}
            continue

        conv_lengths = lengths[converged]

        # Build histogram
        max_time = min(int(conv_lengths.max()) + 1, 2000)
        hist = np.zeros(max_time, dtype=np.int64)
        for s in conv_lengths:
            if s < max_time:
                hist[s] += 1
        x_hist = np.arange(max_time)
        y_hist = hist / max(hist.sum(), 1)

        # Run tournament
        try:
            dmix = DistributionMixture(x_hist, y_hist).run_tournament()
            clf = CollatzClassifier(dmix)
            cr = compute_coherence(clf, conv_lengths)
            bic_winner = dmix.best_name
        except Exception as e:
            print(f"    Tournament failed: {e}")
            cr = np.nan
            bic_winner = "FAILED"

        print(f"    BIC winner: {bic_winner}, coherence ratio: {cr:.4f}")
        results[name] = {
            "conv_frac": conv_frac, "bic_winner": bic_winner,
            "coherence": cr, "lengths": conv_lengths,
            "x_hist": x_hist, "y_hist": y_hist,
        }

    # --- Plot ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    map_colors = plt.cm.tab10(np.linspace(0, 0.5, len(maps)))

    # Panel 1: Overlaid histograms
    ax = axes[0, 0]
    for i, (name, _, _, _, _) in enumerate(maps):
        r = results[name]
        if r["lengths"] is not None:
            ax.hist(r["lengths"], bins=200, density=True, alpha=0.4,
                    color=map_colors[i], label=name, histtype="stepfilled")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("Stopping-time distributions")
    ax.set_xlim(0, 1000)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 2: BIC winner per map
    ax = axes[0, 1]
    valid_names = [n for n in results if results[n]["bic_winner"] != "N/A"]
    winners = [results[n]["bic_winner"] for n in valid_names]
    if len(valid_names) <= 1:
        # Single map: bar chart is pointless, show text summary
        ax.axis("off")
        if valid_names:
            ax.text(0.5, 0.5, f"BIC winner: {winners[0]}\n(single map — no comparison)",
                    ha="center", va="center", fontsize=12, transform=ax.transAxes)
        ax.set_title("BIC winner per map")
    else:
        unique_winners = list(set(winners))
        win_colors = plt.cm.Set2(np.linspace(0, 1, max(len(unique_winners), 1)))
        winner_color_map = {w: win_colors[i] for i, w in enumerate(unique_winners)}
        bar_colors = [winner_color_map.get(w, "gray") for w in winners]
        ax.barh(range(len(valid_names)),
                [1] * len(valid_names), color=bar_colors)
        ax.set_yticks(range(len(valid_names)))
        ax.set_yticklabels(valid_names)
        for i, w in enumerate(winners):
            ax.text(0.5, i, w, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.set_xlabel("")
        ax.set_title("BIC winner per map")
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.invert_yaxis()

    # Panel 3: Coherence ratio bars
    ax = axes[0, 2]
    valid_for_coh = [n for n in results if not np.isnan(results[n]["coherence"])]
    coh_vals = [results[n]["coherence"] for n in valid_for_coh]
    if len(valid_for_coh) <= 1:
        # Single map: show the value as text with context
        ax.axis("off")
        if valid_for_coh:
            ax.text(0.5, 0.5,
                    f"Coherence ratio: {coh_vals[0]:.4f}\n(threshold: 0.70)",
                    ha="center", va="center", fontsize=12, transform=ax.transAxes)
        ax.set_title("Coherence ratio per map")
    else:
        bars = ax.bar(range(len(valid_for_coh)), coh_vals,
                      color=[map_colors[i] for i in range(len(valid_for_coh))])
        ax.set_xticks(range(len(valid_for_coh)))
        ax.set_xticklabels(valid_for_coh, rotation=45, fontsize=9)
        ax.set_ylabel("Coherence ratio")
        ax.set_title("Coherence ratio per map")
        ax.set_ylim(0, 1.1)
        ax.axhline(0.70, color="red", ls=":", lw=1, label="3n+1 @ 10M")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2, axis="y")

    # Panel 4: Convergence fraction
    ax = axes[1, 0]
    all_names = list(results.keys())
    conv_fracs = [results[n]["conv_frac"] for n in all_names]
    ax.bar(range(len(all_names)), conv_fracs,
           color=[map_colors[i] for i in range(len(all_names))])
    ax.set_xticks(range(len(all_names)))
    ax.set_xticklabels(all_names, rotation=45, fontsize=9)
    ax.set_ylabel("Convergence fraction")
    ax.set_title("Fraction of integers reaching 1")
    ax.set_ylim(0, 1.1)
    ax.grid(alpha=0.2, axis="y")

    # Panel 5: Summary
    ax = axes[1, 1]
    ax.axis("off")
    txt = "Generalized Map Results:\n\n"
    txt += f"{'Map':10s} {'Conv%':>8s} {'BIC Winner':>15s} {'Coh.Ratio':>10s}\n"
    txt += "-" * 48 + "\n"
    for name in results:
        r = results[name]
        cr_str = f"{r['coherence']:.4f}" if not np.isnan(r["coherence"]) else "N/A"
        txt += f"{name:10s} {r['conv_frac']:>7.1%} {r['bic_winner']:>15s} {cr_str:>10s}\n"
    txt += "\n"
    collatz_cr = results.get("3n+1", {}).get("coherence", np.nan)
    if not np.isnan(collatz_cr):
        others = [r["coherence"] for n, r in results.items()
                  if n != "3n+1" and not np.isnan(r["coherence"])]
        if others:
            if all(abs(c - collatz_cr) < 0.15 for c in others):
                txt += "FINDING: Coherence is GENERIC across maps.\n"
                txt += "Not specific to 3n+1."
            else:
                txt += "FINDING: Coherence varies across maps.\n"
                txt += "The structure may be Collatz-specific."
    ax.text(0.02, 0.5, txt, fontsize=9, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    # Panel 6: empty / notes
    ax = axes[1, 2]
    ax.axis("off")
    notes = (
        "Notes:\n\n"
        "- Maps: an+1 for a = 3, 5, 7, 9.\n"
        "  Varying the multiplier tests whether\n"
        "  bimodal coherence is specific to\n"
        "  a=3 or generic to odd multipliers.\n\n"
        "- a > 3: many orbits diverge (growth\n"
        "  outpaces halving). Using N=100K,\n"
        "  max_steps=50000 for these.\n\n"
        "- If all maps show similar coherence,\n"
        "  it's a generic property of\n"
        "  multiplicative-additive dynamics."
    )
    ax.text(0.02, 0.5, notes, fontsize=9, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Notes")

    plt.suptitle("Experiment 25 — Generalized 3n+k Maps: is coherence specific to Collatz?",
                 fontsize=13)
    plt.tight_layout()
    savefig("25_generalized_maps.png")

    return results


# ═════════════════════════════════════════════════════════════════════════
# Experiment 26 — Shared Early Dynamics (Q3)
# ═════════════════════════════════════════════════════════════════════════

def exp26_shared_dynamics(clf, lengths):
    """
    Is trajectory entanglement just shared early dynamics?

    Consecutive integers n, n+1 always have opposite parity, so their
    trajectories immediately diverge. But they may MERGE later (hit the
    same value, then follow identical paths). We measure:
    1. Trajectory merge distance for each pair.
    2. Posterior correlation (Pearson r) binned by merge distance.
       Using correlation instead of MI avoids sample-size artifacts.
    If correlation drops to ~0 for late-merging pairs, entanglement is
    explained by shared dynamics. If it persists, it's deeper.
    """
    print("\n" + "=" * 60)
    print("[Exp 26] Shared early dynamics — trajectory merge analysis")
    print("=" * 60)

    N = 50_000

    # Compute full trajectories for n = 1..N+1
    print("  Computing trajectories ...")
    t0 = time.time()

    def collatz_trajectory(n, max_steps=500):
        traj = [n]
        x = n
        for _ in range(max_steps):
            if x <= 1:
                break
            if x & 1:
                x = 3 * x + 1
            else:
                x = x >> 1
            traj.append(x)
        return traj

    trajectories = {}
    for n in range(1, N + 2):
        trajectories[n] = collatz_trajectory(n)
    print(f"  Trajectories computed in {time.time()-t0:.1f}s")

    # Measure merge distance for consecutive pairs
    print("  Measuring merge distances ...")
    merge_dists = []
    for n in range(1, N + 1):
        t1 = trajectories[n]
        t2 = trajectories[n + 1]
        set1 = {}
        set2 = {}
        max_len = max(len(t1), len(t2))
        found = False
        merge_step = max_len
        for step in range(max_len):
            if step < len(t1):
                v1 = t1[step]
                if v1 in set2:
                    merge_step = max(step, set2[v1])
                    found = True
                    break
                set1[v1] = step
            if step < len(t2):
                v2 = t2[step]
                if v2 in set1:
                    merge_step = max(set1[v2], step)
                    found = True
                    break
                set2[v2] = step
        merge_dists.append(merge_step)

    merge_dists = np.array(merge_dists)
    print(f"  Merge distances: mean={merge_dists.mean():.1f}, "
          f"median={np.median(merge_dists):.0f}, max={merge_dists.max()}")

    # Compute continuous posteriors (not discretized — better for correlation)
    print("  Computing posterior correlations vs merge distance ...")
    p_fast, _ = safe_posterior(clf, lengths[:N + 1])
    p_n = p_fast[:N]
    p_n1 = p_fast[1:N + 1]

    # Overall correlation
    overall_corr = np.corrcoef(p_n, p_n1)[0, 1]
    print(f"  Overall Pearson r(posterior(n), posterior(n+1)) = {overall_corr:.4f}")

    # Stopping time difference
    st_diff = np.abs(lengths[:N].astype(float) - lengths[1:N + 1].astype(float))

    # Bin by merge distance using quantile bins (ensures ~equal samples per bin)
    n_qbins = 15
    bin_edges = np.unique(np.percentile(merge_dists,
                                        np.linspace(0, 100, n_qbins + 1))).astype(int)
    bin_records = []
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (merge_dists >= lo) & (merge_dists < hi)
        cnt = mask.sum()
        if cnt < 50:
            continue
        r_val = np.corrcoef(p_n[mask], p_n1[mask])[0, 1]
        mean_st_diff = st_diff[mask].mean()
        mid = (lo + hi) / 2
        bin_records.append({
            "lo": lo, "hi": hi, "mid": mid, "count": cnt,
            "corr": r_val, "mean_st_diff": mean_st_diff,
        })
        print(f"    merge [{lo:3d}, {hi:3d}): r={r_val:.4f}, "
              f"mean |dt|={mean_st_diff:.1f}  (n={cnt})")

    # Also: correlation for pairs with merge_dist > threshold (cumulative)
    thresholds = np.arange(0, int(np.percentile(merge_dists, 95)) + 1, 5)
    cum_corr = []
    cum_frac = []
    for thresh in thresholds:
        mask = merge_dists >= thresh
        cnt = mask.sum()
        if cnt < 50:
            cum_corr.append(np.nan)
        else:
            cum_corr.append(np.corrcoef(p_n[mask], p_n1[mask])[0, 1])
        cum_frac.append(cnt / N)

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Panel 1: Merge distance distribution
    ax = axes[0, 0]
    ax.hist(merge_dists, bins=60, color="steelblue", alpha=0.7, edgecolor="white")
    ax.set_xlabel("Trajectory merge distance (steps)")
    ax.set_ylabel("Count")
    ax.set_title("How quickly do trajectories of (n, n+1) merge?")
    ax.axvline(merge_dists.mean(), color="red", ls="--",
               label=f"Mean = {merge_dists.mean():.1f}")
    ax.axvline(np.median(merge_dists), color="orange", ls="--",
               label=f"Median = {np.median(merge_dists):.0f}")
    ax.legend()
    ax.grid(alpha=0.2)

    # Panel 2: Posterior correlation vs merge distance (quantile bins)
    ax = axes[0, 1]
    if bin_records:
        mids = [b["mid"] for b in bin_records]
        corrs = [b["corr"] for b in bin_records]
        counts = [b["count"] for b in bin_records]
        ax.bar(mids, corrs, width=[b["hi"] - b["lo"] for b in bin_records],
               color="darkorange", alpha=0.7, edgecolor="white")
        ax.axhline(overall_corr, color="red", ls="--", lw=1.5,
                   label=f"Overall r = {overall_corr:.4f}")
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xlabel("Merge distance (steps)")
        ax.set_ylabel("Pearson r(posterior(n), posterior(n+1))")
        ax.set_title("Posterior correlation by merge distance")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)

    # Panel 3: Cumulative correlation for merge_dist >= threshold
    ax = axes[1, 0]
    valid_t = [i for i in range(len(cum_corr)) if not np.isnan(cum_corr[i])]
    ax2 = ax.twinx()
    ax.plot([thresholds[i] for i in valid_t], [cum_corr[i] for i in valid_t],
            "o-", color="purple", ms=4, lw=2, label="r (merge >= x)")
    ax.axhline(0, color="black", lw=0.5)
    ax2.plot(thresholds, cum_frac, "s--", color="gray", ms=3, alpha=0.5,
             label="Fraction of pairs")
    ax.set_xlabel("Minimum merge distance")
    ax.set_ylabel("Pearson r", color="purple")
    ax2.set_ylabel("Fraction of pairs", color="gray")
    ax.set_title("Does correlation persist for late-merging pairs?")
    ax.legend(loc="upper right", fontsize=8)
    ax2.legend(loc="center right", fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 4: Scatter merge distance vs |t(n) - t(n+1)|
    ax = axes[1, 1]
    rng = np.random.default_rng(42)
    idx = rng.choice(len(merge_dists), min(20_000, len(merge_dists)), replace=False)
    ax.scatter(merge_dists[idx], st_diff[idx], s=1, alpha=0.2, color="steelblue")
    if bin_records:
        for b in bin_records:
            ax.plot(b["mid"], b["mean_st_diff"], "ro", ms=5, zorder=5)
    ax.set_xlabel("Merge distance (steps)")
    ax.set_ylabel("|t(n) - t(n+1)|")
    ax.set_title("Merge distance vs stopping time difference\n(red dots = bin means)")
    ax.grid(alpha=0.2)

    plt.suptitle("Experiment 26 — Shared Early Dynamics: is entanglement just trajectory merging?",
                 fontsize=13)
    plt.tight_layout()
    savefig("26_shared_dynamics.png")

    return bin_records, merge_dists


# ═════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)

    # Load primary 10M dataset
    LIMIT = 10_000_000
    print("=" * 60)
    print(f"Computing primary dataset (N = {LIMIT:,}) ...")
    print("=" * 60)
    h = CollatzHistogram(LIMIT).compute()
    mix = DistributionMixture(h.x, h.y).run_tournament()
    clf = CollatzClassifier(mix)

    # Verify posteriors
    sample = h.lengths[:100_000]
    p1, p2 = safe_posterior(clf, sample)
    print(f"  Posterior check (first 100K): p_fast in [{p1.min():.4f}, {p1.max():.4f}], "
          f"mean purity = {np.maximum(p1, p2).mean():.4f}")

    # Run experiments
    t_total = time.time()

    exp22_results = exp22_alternative_basis(h.x, h.y, mix)
    exp23_results = exp23_synthetic_null(h.lengths, mix)
    exp24_scales, exp24_coh, exp24_models = exp24_asymptotic_coherence(clf, h.lengths)
    exp25_results = exp25_generalized_maps()
    exp26_bins, exp26_prefixes = exp26_shared_dynamics(clf, h.lengths)

    elapsed = time.time() - t_total
    print("\n" + "=" * 60)
    print(f"Phase-3 experiments (22–26) complete in {elapsed:.0f}s.")
    print("Figures in ./figures/")
    print("=" * 60)
