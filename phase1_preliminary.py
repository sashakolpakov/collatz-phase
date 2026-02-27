#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 1 — Preliminary: Collatz phase-transition experiments.

Probes the hypothesis: the bimodal structure is a *superposition*
where no state is ever purely assigned to one mode.

Experiments 1–18:
   1  Baseline tournament + fit overlay
   2  Posterior purity landscape
   3  Population fractions vs confidence threshold
   4  Posterior entropy across all integers
   5  Scale dependence of bimodality
   6  GMM on LZ & Huffman complexity (parity codes)
   7  Ternary gaps at multiple confidence thresholds
   8  Superposition heatmap (mod structure vs stopping time)
   9  Likelihood anatomy: unnormalized components + log-ratio
  10  Residue-class decomposition (mod 6)
  11  2-adic valuation conditioning
  12  Mutual information of neighbors
  13  SVD of parity matrix
  14  Convergence of crossover at large N
  15  "Measurement collapse" — bit-position conditioning
  16  Density matrix / overlap integral vs N
  17  k-component GMM (k=1..6) on stopping times
  18  Conditional LZ complexity by residue class
"""

import os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless — save PNGs
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from scipy.stats import entropy
from scipy.sparse.linalg import svds
from sklearn.mixture import GaussianMixture

from collatz_core import (
    CollatzHistogram, DistributionMixture, CollatzClassifier,
    gaussian, lognormal, double_gaussian, double_lognormal,
)

warnings.filterwarnings("ignore")

FIGDIR = "figures"
os.makedirs(FIGDIR, exist_ok=True)
DPI = 180

# ═══════════════════════════════════════════════════════════════════════════
# Helper
# ═══════════════════════════════════════════════════════════════════════════

def savefig(name):
    path = os.path.join(FIGDIR, name)
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  -> saved {path}")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 1: Baseline tournament + fit overlay
# ═══════════════════════════════════════════════════════════════════════════

def exp1_tournament(h, mix):
    print("\n[Exp 1] Tournament fit overlay")
    best = mix.results[mix.best_name]
    p = best["params"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.step(h.x, h.y, color="gray", alpha=0.4, label="Empirical", where="mid")
    ax.plot(h.x, best["func"](h.x, *p), "r-", lw=2, label=f"Best: {mix.best_name}")

    if "Bi" in mix.best_name:
        f1 = gaussian if "Gauss" in mix.best_name else lognormal
        ax.fill_between(h.x, 0, f1(h.x, *p[:3]), color="blue", alpha=0.15, label="Mode 1 (fast)")
        ax.fill_between(h.x, 0, f1(h.x, *p[3:]), color="orange", alpha=0.15, label="Mode 2 (slow)")
        ax.axvline(mix.crossover, color="red", ls="--", lw=1, label=f"Crossover ~ {mix.crossover:.0f}")

    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Probability density")
    ax.set_title(f"Collatz stopping-time distribution  (N = {h.limit:,})")
    ax.set_xlim(0, 600)
    ax.legend()
    ax.grid(alpha=0.2)
    savefig("01_tournament_fit.png")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 2: Posterior purity landscape
#   "If Collatz were a quantum system, how pure is each eigenstate?"
# ═══════════════════════════════════════════════════════════════════════════

def exp2_purity(h, clf):
    print("\n[Exp 2] Posterior purity landscape")
    t = np.arange(1, 700)
    purity = clf.max_posterior(t)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                    gridspec_kw={"height_ratios": [2, 1]})

    # top: histogram coloured by purity
    ax1.step(h.x[:700], h.y[:700], color="gray", alpha=0.3, where="mid")
    sc = ax1.scatter(t, h.y[1:700], c=purity, cmap="RdYlBu_r", s=4, zorder=3)
    plt.colorbar(sc, ax=ax1, label="max posterior  (0.5 = maximally mixed)")
    ax1.set_ylabel("Density")
    ax1.set_title("Purity of Bayesian assignment along the stopping-time axis")
    ax1.grid(alpha=0.2)

    # bottom: purity curve
    ax2.plot(t, purity, color="steelblue", lw=1)
    ax2.axhline(0.5, color="gray", ls=":", lw=0.8, label="Maximally mixed (0.5)")
    ax2.axhline(0.9, color="red",  ls=":", lw=0.8, label="Confidence = 0.9")
    ax2.fill_between(t, 0.5, purity, where=purity < 0.9, color="gold", alpha=0.3,
                     label="Ambiguous zone")
    ax2.set_xlabel("Stopping time")
    ax2.set_ylabel("Purity")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.set_ylim(0.45, 1.02)
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    savefig("02_purity_landscape.png")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 3: Population fractions vs confidence threshold
#   Sweep confidence from 0.5 -> 1.0 and plot how many integers fall
#   into fast / slow / ambiguous.  If no state is pure, the ambiguous
#   fraction should remain large even at moderate confidence.
# ═══════════════════════════════════════════════════════════════════════════

def exp3_threshold_sweep(clf, lengths):
    print("\n[Exp 3] Classification fractions vs confidence threshold")
    thresholds = np.linspace(0.50, 0.999, 200)
    frac_fast = np.zeros_like(thresholds)
    frac_slow = np.zeros_like(thresholds)
    frac_ambig = np.zeros_like(thresholds)
    N = len(lengths)

    p1, p2 = clf.posterior(lengths)
    for i, c in enumerate(thresholds):
        n_fast  = np.sum(p1 > c)
        n_slow  = np.sum(p2 > c)
        n_ambig = N - n_fast - n_slow
        frac_fast[i]  = n_fast / N
        frac_slow[i]  = n_slow / N
        frac_ambig[i] = n_ambig / N

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stackplot(thresholds, frac_fast, frac_ambig, frac_slow,
                 labels=["Fast (mode 1)", "Ambiguous", "Slow (mode 2)"],
                 colors=["#4477AA", "#DDCC77", "#CC6677"], alpha=0.85)
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Fraction of integers")
    ax.set_title("Population partition vs confidence  --  how much is 'pure'?")
    ax.legend(loc="center right")
    ax.grid(alpha=0.2)
    savefig("03_threshold_sweep.png")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 4: Entropy of the posterior across all integers
#   H(p_fast, p_slow) for each integer.  Pure state -> 0, max mix -> 1 bit.
# ═══════════════════════════════════════════════════════════════════════════

def exp4_posterior_entropy(clf, lengths):
    print("\n[Exp 4] Per-integer posterior entropy")
    p1, p2 = clf.posterior(lengths)
    # binary entropy
    eps = 1e-15
    H = -(p1 * np.log2(p1 + eps) + p2 * np.log2(p2 + eps))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # histogram of H
    axes[0].hist(H, bins=100, color="steelblue", edgecolor="none", alpha=0.8)
    axes[0].axvline(1.0, color="red", ls="--", label="Max entropy (1 bit)")
    axes[0].set_xlabel("Posterior entropy H(p1, p2)  [bits]")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Distribution of posterior entropy across integers")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    # scatter: stopping time vs H (subsample for speed)
    idx = np.random.default_rng(0).choice(len(lengths), min(50_000, len(lengths)), replace=False)
    axes[1].scatter(lengths[idx], H[idx], s=0.3, alpha=0.3, c="steelblue")
    axes[1].set_xlabel("Stopping time")
    axes[1].set_ylabel("Posterior entropy  [bits]")
    axes[1].set_title("Entropy vs stopping time  (subsample)")
    axes[1].grid(alpha=0.2)

    plt.tight_layout()
    savefig("04_posterior_entropy.png")

    # summary stats
    print(f"  Mean H = {H.mean():.4f} bits")
    print(f"  Fraction with H > 0.5: {(H > 0.5).mean():.3%}")
    print(f"  Fraction with H > 0.9: {(H > 0.9).mean():.3%}")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 5: Scale dependence -- does bimodality sharpen or blur
#   as N grows?
# ═══════════════════════════════════════════════════════════════════════════

def exp5_scale_dependence():
    print("\n[Exp 5] Scale dependence of bimodality")
    scales = [100_000, 500_000, 2_000_000, 10_000_000]
    records = []

    for N in scales:
        h = CollatzHistogram(N).compute()
        mix = DistributionMixture(h.x, h.y).run_tournament()
        if "Bi" in mix.best_name and mix.crossover is not None:
            clf = CollatzClassifier(mix)
            purity = clf.max_posterior(np.arange(1, 600))
            mean_purity = purity.mean()
            records.append((N, mix.d_prime, mix.crossover, mean_purity))
        else:
            records.append((N, None, None, None))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    Ns    = [r[0] for r in records if r[1] is not None]
    dps   = [r[1] for r in records if r[1] is not None]
    cross = [r[2] for r in records if r[2] is not None]
    purts = [r[3] for r in records if r[3] is not None]

    axes[0].semilogx(Ns, dps, "o-", color="steelblue")
    axes[0].set_xlabel("N"); axes[0].set_ylabel("d' (separation)")
    axes[0].set_title("Mode separation vs scale"); axes[0].grid(alpha=0.2)

    axes[1].semilogx(Ns, cross, "s-", color="darkorange")
    axes[1].set_xlabel("N"); axes[1].set_ylabel("Crossover stopping time")
    axes[1].set_title("Crossover location vs scale"); axes[1].grid(alpha=0.2)

    axes[2].semilogx(Ns, purts, "^-", color="green")
    axes[2].set_xlabel("N"); axes[2].set_ylabel("Mean purity")
    axes[2].set_title("Mean posterior purity vs scale"); axes[2].grid(alpha=0.2)

    plt.tight_layout()
    savefig("05_scale_dependence.png")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 6: GMM on LZ & Huffman complexity (parity codes)
#   Does the bimodality persist in code-complexity space?
# ═══════════════════════════════════════════════════════════════════════════

def exp6_code_complexity(h_small):
    print("\n[Exp 6] Parity-code complexity (LZ / Huffman)")
    print("  Building parity matrix ...")
    X, L = h_small.build_parity_matrix()

    sample_size = 5000
    rng = np.random.default_rng(42)
    idx = rng.choice(h_small.limit, sample_size, replace=False)

    lz_vals, huff_vals = [], []
    for i in idx:
        row = X[i].toarray().flatten()
        seq = [str(int(v)) for v in row]
        lz_vals.append(CollatzClassifier.lz_complexity(seq))
        huff_vals.append(CollatzClassifier.huffman_bits(row))
    lz_vals  = np.array(lz_vals)
    huff_vals = np.array(huff_vals)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, data, label in [(axes[0], lz_vals, "LZ complexity"),
                             (axes[1], huff_vals, "Huffman bits")]:
        ax.hist(data, bins=50, density=True, color="gray", alpha=0.5, edgecolor="black")
        for k, color, ls in [(1, "steelblue", "-"), (2, "darkorange", "--")]:
            gm = GaussianMixture(n_components=k, random_state=42).fit(data.reshape(-1, 1))
            x_plot = np.linspace(data.min(), data.max(), 500).reshape(-1, 1)
            ax.plot(x_plot, np.exp(gm.score_samples(x_plot)), color=color, ls=ls,
                    lw=2, label=f"{k}-component (BIC={gm.bic(data.reshape(-1,1)):.0f})")
        ax.set_xlabel(label); ax.set_ylabel("Density")
        ax.set_title(label); ax.legend(); ax.grid(alpha=0.2)
    plt.tight_layout()
    savefig("06_code_complexity.png")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 7: Ternary gaps at multiple confidence thresholds
#   (Fixed: shows both fast and slow at varying thresholds instead of
#    a single threshold where slow is always empty)
# ═══════════════════════════════════════════════════════════════════════════

def exp7_ternary(clf, lengths):
    print("\n[Exp 7] Ternary gaps -- multi-threshold")
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    p1, p2 = clf.posterior(lengths)

    # Gap distributions at each threshold
    fig, axes = plt.subplots(2, len(thresholds), figsize=(22, 8))

    for j, c in enumerate(thresholds):
        fast_idx = np.where(p1 > c)[0]
        slow_idx = np.where(p2 > c)[0]

        for row, idx, label, color in [
            (0, fast_idx, "Fast", "#4477AA"),
            (1, slow_idx, "Slow", "#CC6677"),
        ]:
            ax = axes[row, j]
            if len(idx) > 1:
                gaps = np.diff(idx)
                ax.hist(gaps, bins=80, color=color, alpha=0.7, edgecolor="none")
                ax.set_title(f"{label} conf>{c:.1f}\nn={len(idx):,}, gap={gaps.mean():.1f}")
            else:
                ax.text(0.5, 0.5, f"n={len(idx)}", transform=ax.transAxes,
                        ha="center", va="center", fontsize=14, color="gray")
                ax.set_title(f"{label} conf>{c:.1f}")
            ax.grid(alpha=0.2)
            if row == 1:
                ax.set_xlabel("Gap")
            if j == 0:
                ax.set_ylabel("Count")

    plt.suptitle("Gap distributions: Fast (top) vs Slow (bottom) at varying confidence", fontsize=13)
    plt.tight_layout()
    savefig("07_ternary_gaps.png")

    # Pie charts at different thresholds
    fig2, axes2 = plt.subplots(1, len(thresholds), figsize=(22, 4))
    for j, c in enumerate(thresholds):
        n_fast  = (p1 > c).sum()
        n_slow  = (p2 > c).sum()
        n_ambig = len(lengths) - n_fast - n_slow
        axes2[j].pie([n_fast, n_ambig, n_slow],
                     labels=["Fast", "Ambig", "Slow"],
                     colors=["#4477AA", "#DDCC77", "#CC6677"],
                     autopct="%1.1f%%")
        axes2[j].set_title(f"conf > {c:.1f}")
    plt.suptitle("Classification breakdown vs confidence threshold", fontsize=13)
    plt.tight_layout()
    savefig("07_pie_multi_threshold.png")

    # Summary stats at conf=0.9
    ternary = clf.classify_ternary(lengths, confidence=0.9)
    counts = {0: "ambiguous", 1: "fast", 2: "slow"}
    for v, label in counts.items():
        print(f"  {label:10s}: {(ternary == v).sum():>10,}  ({(ternary == v).mean():.1%})")
    lz = CollatzClassifier.lz_complexity(ternary)
    hb = CollatzClassifier.huffman_bits(ternary)
    max_lz = len(ternary) / np.log2(len(ternary))
    print(f"  LZ complexity  = {lz}  (~ {lz/max_lz:.2%} of max)")
    print(f"  Huffman bits   = {hb:.0f}")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 8: Superposition heatmap
#   2D view: (integer mod M) x stopping time, coloured by posterior p_fast.
#   If it's truly a superposition with no pure state, the colour field
#   should be smooth and warm everywhere (no crisp red/blue regions).
# ═══════════════════════════════════════════════════════════════════════════

def exp8_superposition_heatmap(clf, lengths, N_sample=200_000):
    print("\n[Exp 8] Superposition heatmap (mod structure vs stopping time)")
    rng = np.random.default_rng(7)
    idx = rng.choice(len(lengths), min(N_sample, len(lengths)), replace=False)
    t = lengths[idx].astype(float)
    n_vals = idx + 1  # actual integers
    p1, _ = clf.posterior(t)

    M = 6  # modulus
    mods = n_vals % M

    fig, ax = plt.subplots(figsize=(12, 6))
    sc = ax.scatter(t, mods + rng.uniform(-0.3, 0.3, size=len(mods)),
                    c=p1, cmap="coolwarm", s=0.4, alpha=0.5, vmin=0, vmax=1)
    plt.colorbar(sc, ax=ax, label="P(fast)")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel(f"n mod {M}  (jittered)")
    ax.set_yticks(range(M))
    ax.set_title(f"Posterior P(fast) -- colour field  (N={N_sample:,}, mod {M})")
    ax.grid(alpha=0.15)
    savefig("08_superposition_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 9: Likelihood anatomy -- unnormalized components + log-ratio
#   (Fixed: the old version plotted P(fast) vs P(slow) which is trivially
#    symmetric since P(fast) + P(slow) = 1.  Now shows the raw likelihoods
#    before normalization and the log-likelihood ratio.)
# ═══════════════════════════════════════════════════════════════════════════

def exp9_posterior_wave(clf, mix):
    print("\n[Exp 9] Likelihood anatomy (unnormalized)")
    t = np.linspace(1, 700, 3000)
    p = clf.params

    # Compute raw (unnormalized) likelihoods
    if "Log" in clf.model_name:
        a1, mu1, s1, a2, mu2, s2 = p
        eps = 1e-12
        l1 = (a1 / (t * s1 + eps)) * np.exp(-(np.log(t) - mu1) ** 2 / (2 * s1 ** 2))
        l2 = (a2 / (t * s2 + eps)) * np.exp(-(np.log(t) - mu2) ** 2 / (2 * s2 ** 2))
    else:
        a1, m1, s1, a2, m2, s2 = p
        l1 = a1 * np.exp(-(t - m1) ** 2 / (2 * s1 ** 2))
        l2 = a2 * np.exp(-(t - m2) ** 2 / (2 * s2 ** 2))

    # Log-likelihood ratio
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log10(np.abs(l1) / (np.abs(l2) + 1e-300))
        log_ratio = np.clip(log_ratio, -10, 10)

    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)

    # Top: raw components
    ax = axes[0]
    ax.plot(t, l1, color="blue", lw=1.5, label=f"l1 (fast): a={a1:.3f}")
    ax.plot(t, l2, color="red",  lw=1.5, label=f"l2 (slow): a={a2:.3f}")
    ax.plot(t, l1 + l2, color="black", lw=1, ls="--", alpha=0.5, label="l1 + l2")
    ax.fill_between(t, np.minimum(l1, l2), alpha=0.15, color="purple", label="Overlap region")
    ax.set_ylabel("Unnormalized likelihood")
    ax.set_title("Raw component likelihoods (before normalization)")
    ax.legend(fontsize=9); ax.grid(alpha=0.2)

    # Middle: log-likelihood ratio
    ax = axes[1]
    ax.plot(t, log_ratio, color="darkgreen", lw=1.5)
    ax.axhline(0, color="gray", ls=":", lw=0.8)
    ax.fill_between(t, log_ratio, 0, where=log_ratio > 0, color="blue", alpha=0.15, label="Fast favored")
    ax.fill_between(t, log_ratio, 0, where=log_ratio < 0, color="red",  alpha=0.15, label="Slow favored")
    ax.set_ylabel("log10(l1 / l2)")
    ax.set_title("Log-likelihood ratio -- which mode is favored?")
    ax.set_ylim(-5, 5)
    ax.legend(fontsize=9); ax.grid(alpha=0.2)

    # Bottom: overlap coefficient = min(l1,l2) / max(l1,l2)
    ax = axes[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        overlap = np.minimum(l1, l2) / (np.maximum(l1, l2) + 1e-300)
        overlap = np.where(np.isfinite(overlap), overlap, 0)
    ax.fill_between(t, overlap, color="purple", alpha=0.4)
    ax.plot(t, overlap, color="purple", lw=1)
    ax.set_ylabel("min(l1,l2) / max(l1,l2)")
    ax.set_xlabel("Stopping time")
    ax.set_title("Local overlap coefficient -- 1.0 = perfectly mixed, 0.0 = pure")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.2)

    plt.tight_layout()
    savefig("09_likelihood_anatomy.png")

    # Key numbers
    crossover_t = t[np.argmin(np.abs(log_ratio))]
    peak_overlap = overlap.max()
    wide_overlap = (overlap > 0.5).sum() / len(t) * (t[-1] - t[0])
    print(f"  Log-ratio crosses zero at t ~ {crossover_t:.1f}")
    print(f"  Peak overlap coefficient = {peak_overlap:.4f}")
    print(f"  Width where overlap > 0.5: ~ {wide_overlap:.0f} stopping-time units")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 10: Residue-class decomposition (mod 6)
# ═══════════════════════════════════════════════════════════════════════════

def exp10_residue_classes(lengths, limit):
    print("\n[Exp 10] Residue-class decomposition (mod 6)")
    M = 6
    max_t = 600

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for r in range(M):
        ax = axes[r]
        idx = np.arange(r, limit, M)  # integers = r (mod M), 0-indexed
        if r == 0:
            idx = idx[1:]  # skip 0 (undefined for Collatz)
        lens_r = lengths[idx]
        bins = np.arange(0, max_t, 2)
        ax.hist(lens_r, bins=bins, density=True, color="gray", alpha=0.5, edgecolor="none")

        # Fit 1- and 2-component GMMs
        X = lens_r.reshape(-1, 1).astype(float)
        for k, color, ls in [(1, "steelblue", "-"), (2, "darkorange", "--")]:
            gm = GaussianMixture(n_components=k, random_state=42).fit(X)
            x_plot = np.linspace(1, max_t, 500).reshape(-1, 1)
            pdf = np.exp(gm.score_samples(x_plot))
            bic = gm.bic(X)
            ax.plot(x_plot, pdf, color=color, ls=ls, lw=2,
                    label=f"{k}-comp (BIC={bic:.0f})")

        ax.set_title(f"n = {r} (mod {M})  [n={len(idx):,}]")
        ax.set_xlim(0, max_t)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)

    plt.suptitle("Stopping-time distributions by residue class mod 6", fontsize=14)
    plt.tight_layout()
    savefig("10_residue_class_mod6.png")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 11: 2-adic valuation conditioning
# ═══════════════════════════════════════════════════════════════════════════

def exp11_2adic(clf, lengths, limit):
    print("\n[Exp 11] 2-adic valuation conditioning")
    integers = np.arange(1, limit + 1)

    # v2(n) = largest k such that 2^k | n
    def v2(n):
        if n == 0:
            return 0
        k = 0
        while n % 2 == 0:
            n //= 2
            k += 1
        return k

    v2_vals = np.array([v2(n) for n in integers])
    max_v = 8  # study v2 = 0..7

    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    axes = axes.flatten()

    purities_by_v = {}
    for v in range(max_v):
        ax = axes[v]
        mask = v2_vals == v
        lens_v = lengths[mask]
        purity_v = clf.max_posterior(lens_v.astype(float))
        purities_by_v[v] = purity_v.mean()

        ax.hist(purity_v, bins=50, color="steelblue", alpha=0.7, edgecolor="none")
        ax.axvline(0.5, color="gray", ls=":", lw=0.8)
        ax.set_title(f"v2(n) = {v}  [n={mask.sum():,}, mean={purity_v.mean():.3f}]")
        ax.set_xlabel("Max posterior (purity)")
        ax.set_xlim(0.45, 1.02)
        ax.grid(alpha=0.2)

    plt.suptitle("Posterior purity distributions conditioned on 2-adic valuation", fontsize=13)
    plt.tight_layout()
    savefig("11_2adic_valuation.png")

    # Summary plot
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    vs = sorted(purities_by_v.keys())
    pur_vals = [purities_by_v[v] for v in vs]
    ax2.plot(vs, pur_vals, "o-", color="steelblue", markersize=6, lw=1.5)
    ax2.set_xlabel("v2(n)")
    ax2.set_ylabel("Mean purity")
    ax2.set_title("Does knowing the 2-adic valuation collapse the superposition?")
    ax2.axhline(0.5, color="gray", ls=":", label="Maximally mixed")
    # Zoom y-axis to show actual variation
    y_min, y_max = min(pur_vals + [0.5]), max(pur_vals + [0.5])
    margin = max((y_max - y_min) * 0.15, 0.01)
    ax2.set_ylim(y_min - margin, y_max + margin)
    ax2.legend()
    ax2.grid(alpha=0.2)
    savefig("11_2adic_summary.png")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 12: Mutual information of neighbors
# ═══════════════════════════════════════════════════════════════════════════

def exp12_mutual_info(clf, lengths, limit):
    print("\n[Exp 12] Mutual information of neighbors")
    p1, p2 = clf.posterior(lengths)
    # Discretize p1 into 10 bins
    n_bins = 10
    p1_binned = np.clip((p1 * n_bins).astype(int), 0, n_bins - 1)

    # MI between integers at varying lag
    max_lag = 50
    mi_vals = []
    for lag in range(1, max_lag + 1):
        a = p1_binned[:limit - lag]
        b = p1_binned[lag:]
        # Joint distribution
        joint = np.zeros((n_bins, n_bins), dtype=float)
        for i in range(len(a)):
            joint[a[i], b[i]] += 1
        joint /= joint.sum()
        # Marginals
        px = joint.sum(axis=1)
        py = joint.sum(axis=0)
        # MI
        mi = 0.0
        for i in range(n_bins):
            for j in range(n_bins):
                if joint[i, j] > 0 and px[i] > 0 and py[j] > 0:
                    mi += joint[i, j] * np.log2(joint[i, j] / (px[i] * py[j]))
        mi_vals.append(mi)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(1, max_lag + 1), mi_vals, "o-", color="steelblue", markersize=4)
    ax.set_xlabel("Lag (|n1 - n2|)")
    ax.set_ylabel("Mutual information (bits)")
    ax.set_title("MI between posterior classifications of n and n+lag")
    ax.grid(alpha=0.2)
    savefig("12_mutual_info_neighbors.png")

    print(f"  MI(n, n+1) = {mi_vals[0]:.6f} bits")
    print(f"  MI(n, n+2) = {mi_vals[1]:.6f} bits")
    print(f"  MI(n, n+10) = {mi_vals[9]:.6f} bits")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 13: SVD of parity matrix
# ═══════════════════════════════════════════════════════════════════════════

def exp13_svd_parity(h_small):
    print("\n[Exp 13] SVD of parity matrix")
    X, L = h_small.build_parity_matrix()
    print(f"  Matrix shape: {X.shape}, nnz = {X.nnz:,}")

    # Top-k singular values
    k = min(50, min(X.shape) - 2)
    print(f"  Computing top-{k} singular values...")
    U, S, Vt = svds(X.astype(float), k=k)

    # Sort descending
    order = np.argsort(-S)
    S = S[order]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].plot(range(1, k + 1), S, "o-", color="steelblue", markersize=3)
    axes[0].set_xlabel("Singular value index")
    axes[0].set_ylabel("sigma_i")
    axes[0].set_title("Singular value spectrum")
    axes[0].grid(alpha=0.2)

    axes[1].semilogy(range(1, k + 1), S, "o-", color="darkorange", markersize=3)
    axes[1].set_xlabel("Singular value index")
    axes[1].set_ylabel("sigma_i (log scale)")
    axes[1].set_title("Singular values (log)")
    axes[1].grid(alpha=0.2)

    # Cumulative explained variance
    cum_var = np.cumsum(S ** 2) / np.sum(S ** 2)
    axes[2].plot(range(1, k + 1), cum_var, "s-", color="green", markersize=3)
    axes[2].axhline(0.9, color="red", ls=":", label="90% variance")
    axes[2].set_xlabel("Number of components")
    axes[2].set_ylabel("Cumulative variance fraction")
    axes[2].set_title("How low-rank is the parity matrix?")
    axes[2].legend()
    axes[2].grid(alpha=0.2)

    plt.tight_layout()
    savefig("13_svd_parity.png")

    k90 = np.searchsorted(cum_var, 0.9) + 1
    print(f"  Top singular value: {S[0]:.2f}")
    print(f"  Ratio sigma1/sigma2: {S[0]/S[1]:.2f}")
    print(f"  Components for 90% variance: {k90}")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 14: Convergence of crossover at large N
# ═══════════════════════════════════════════════════════════════════════════

def exp14_convergence():
    print("\n[Exp 14] Convergence of crossover and d'")
    scales = [50_000, 100_000, 200_000, 500_000, 1_000_000,
              2_000_000, 5_000_000, 10_000_000, 50_000_000]
    records = []

    for N in scales:
        h = CollatzHistogram(N).compute()
        mix = DistributionMixture(h.x, h.y).run_tournament()
        best = mix.best_name
        if "Bi" in best and mix.crossover is not None:
            records.append((N, mix.crossover, mix.d_prime, best))
        else:
            records.append((N, None, None, best))
        print(f"  N={N:>12,}  winner={best:10s}  cross={mix.crossover}  d'={mix.d_prime}")

    Ns    = [r[0] for r in records if r[1] is not None]
    cross = [r[1] for r in records if r[1] is not None]
    dp    = [r[2] for r in records if r[2] is not None]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].semilogx(Ns, cross, "o-", color="darkorange", markersize=6)
    axes[0].set_xlabel("N")
    axes[0].set_ylabel("Crossover stopping time")
    axes[0].set_title("Does the phase boundary converge?")
    axes[0].grid(alpha=0.2)

    axes[1].semilogx(Ns, dp, "s-", color="steelblue", markersize=6)
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("d' (separation index)")
    axes[1].set_title("Mode separation vs scale")
    axes[1].grid(alpha=0.2)

    plt.tight_layout()
    savefig("14_convergence.png")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 15: "Measurement collapse" -- bit-position conditioning
# ═══════════════════════════════════════════════════════════════════════════

def exp15_bit_collapse(clf, lengths, limit):
    print("\n[Exp 15] Bit-position measurement collapse")
    integers = np.arange(1, limit + 1)
    n_bits = 24  # examine bits 0..23

    base_purity = clf.max_posterior(lengths.astype(float)).mean()

    results = []
    for bit in range(n_bits):
        mask0 = (integers >> bit) & 1 == 0
        mask1 = ~mask0
        pur0 = clf.max_posterior(lengths[mask0].astype(float)).mean()
        pur1 = clf.max_posterior(lengths[mask1].astype(float)).mean()
        # Weighted average purity after "measuring" this bit
        w0 = mask0.sum() / limit
        w1 = mask1.sum() / limit
        conditional_purity = w0 * pur0 + w1 * pur1
        results.append((bit, pur0, pur1, conditional_purity))

    bits = [r[0] for r in results]
    cond_pur = [r[3] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.bar(bits, cond_pur, color="steelblue", alpha=0.8)
    ax.axhline(base_purity, color="red", ls="--", lw=1.5,
               label=f"Unconditional purity = {base_purity:.4f}")
    ax.set_xlabel("Bit position k")
    ax.set_ylabel("Mean purity after observing bit k")
    ax.set_title("Does knowing any single bit collapse the superposition?")
    # Zoom y-axis to show actual variation
    all_vals = cond_pur + [base_purity]
    y_min, y_max = min(all_vals), max(all_vals)
    margin = max((y_max - y_min) * 0.3, 0.005)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.legend()
    ax.grid(alpha=0.2)

    ax = axes[1]
    pur0s = [r[1] for r in results]
    pur1s = [r[2] for r in results]
    ax.plot(bits, pur0s, "o-", color="steelblue", label="bit=0", markersize=4)
    ax.plot(bits, pur1s, "s-", color="darkorange", label="bit=1", markersize=4)
    ax.axhline(base_purity, color="red", ls="--", lw=1)
    ax.set_xlabel("Bit position k")
    ax.set_ylabel("Mean purity")
    ax.set_title("Purity split: bit=0 vs bit=1")
    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()
    savefig("15_bit_collapse.png")

    best_bit = max(results, key=lambda r: r[3])
    print(f"  Unconditional purity: {base_purity:.4f}")
    print(f"  Best single-bit measurement: bit {best_bit[0]} -> purity {best_bit[3]:.4f}")
    print(f"  Improvement: {best_bit[3] - base_purity:.6f}")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 16: Density matrix -- overlap integral vs N
# ═══════════════════════════════════════════════════════════════════════════

def exp16_density_matrix():
    print("\n[Exp 16] Overlap integral (coherence) vs N")
    scales = [100_000, 500_000, 1_000_000, 5_000_000, 10_000_000]
    records = []

    for N in scales:
        h = CollatzHistogram(N).compute()
        mix = DistributionMixture(h.x, h.y).run_tournament()
        if "Bi" not in mix.best_name:
            records.append((N, None, None))
            continue
        p = mix.results[mix.best_name]["params"]
        t = np.linspace(0.1, 1000, 10000)

        if "Log" in mix.best_name:
            f1_vals = lognormal(t, *p[:3])
            f2_vals = lognormal(t, *p[3:])
        else:
            f1_vals = gaussian(t, *p[:3])
            f2_vals = gaussian(t, *p[3:])

        dt = t[1] - t[0]
        overlap = np.sum(f1_vals * f2_vals) * dt
        norm1 = np.sqrt(np.sum(f1_vals ** 2) * dt)
        norm2 = np.sqrt(np.sum(f2_vals ** 2) * dt)
        coherence = overlap / (norm1 * norm2) if norm1 * norm2 > 0 else 0

        # Bhattacharyya coefficient
        f1_safe = np.maximum(f1_vals, 0)
        f2_safe = np.maximum(f2_vals, 0)
        f1_prob = f1_safe / (f1_safe.sum() * dt + 1e-15)
        f2_prob = f2_safe / (f2_safe.sum() * dt + 1e-15)
        bhatt = np.sum(np.sqrt(f1_prob * f2_prob)) * dt

        records.append((N, coherence, bhatt))
        print(f"  N={N:>12,}  coherence={coherence:.6f}  Bhattacharyya={bhatt:.6f}")

    Ns = [r[0] for r in records if r[1] is not None]
    coh = [r[1] for r in records if r[1] is not None]
    bhat = [r[2] for r in records if r[2] is not None]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].semilogx(Ns, coh, "o-", color="purple", markersize=6)
    axes[0].set_xlabel("N")
    axes[0].set_ylabel("Overlap integral (cosine sim)")
    axes[0].set_title("Mode coherence vs scale")
    axes[0].grid(alpha=0.2)

    axes[1].semilogx(Ns, bhat, "s-", color="darkorange", markersize=6)
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("Bhattacharyya coefficient")
    axes[1].set_title("Statistical overlap vs scale")
    axes[1].grid(alpha=0.2)

    plt.tight_layout()
    savefig("16_density_matrix.png")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 17: k-component GMM (k=1..6) on stopping times
# ═══════════════════════════════════════════════════════════════════════════

def exp17_multi_gmm(lengths):
    print("\n[Exp 17] k-component GMM (k=1..6)")
    X = lengths.reshape(-1, 1).astype(float)

    # Subsample for speed
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), min(500_000, len(X)), replace=False)
    X_sub = X[idx]

    ks = range(1, 7)
    bics = []
    aics = []
    models = {}

    for k in ks:
        gm = GaussianMixture(n_components=k, random_state=42, n_init=3).fit(X_sub)
        bics.append(gm.bic(X_sub))
        aics.append(gm.aic(X_sub))
        models[k] = gm
        print(f"  k={k}: BIC={bics[-1]:.0f}, AIC={aics[-1]:.0f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # BIC/AIC
    ax = axes[0]
    ax.plot(list(ks), bics, "o-", color="steelblue", label="BIC", markersize=6)
    ax.plot(list(ks), aics, "s-", color="darkorange", label="AIC", markersize=6)
    ax.set_xlabel("Number of components k")
    ax.set_ylabel("Information criterion")
    ax.set_title("Is 2 the right number of modes?")
    ax.legend()
    ax.grid(alpha=0.2)

    # Overlay densities
    ax = axes[1]
    x_plot = np.linspace(0, 600, 1000).reshape(-1, 1)
    ax.hist(X_sub, bins=150, density=True, color="gray", alpha=0.4, edgecolor="none")
    for k in [1, 2, 3, 4]:
        gm = models[k]
        pdf = np.exp(gm.score_samples(x_plot))
        ax.plot(x_plot, pdf, lw=2, label=f"k={k}")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("GMM fits: 1 through 4 components")
    ax.set_xlim(0, 600)
    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()
    savefig("17_multi_gmm.png")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 18: Conditional LZ complexity by residue class
# ═══════════════════════════════════════════════════════════════════════════

def exp18_conditional_complexity(clf, lengths, limit):
    print("\n[Exp 18] Conditional LZ complexity by residue class")
    M = 6
    # Classify all integers
    p1, p2 = clf.posterior(lengths)
    # Soft classification: discretize to {0, 1, 2} using p > 0.6
    classes = np.zeros(len(lengths), dtype=np.int8)
    classes[p1 > 0.6] = 1
    classes[p2 > 0.6] = 2

    results = {}
    for r in range(M):
        idx = np.arange(r, limit, M)
        if r == 0:
            idx = idx[1:]
        subseq = classes[idx]
        lz = CollatzClassifier.lz_complexity(subseq)
        max_lz = len(subseq) / max(np.log2(len(subseq)), 1)
        ratio = lz / max_lz
        results[r] = (lz, ratio, len(subseq))
        print(f"  r={r}: LZ={lz:,}, ratio={ratio:.4f}, n={len(subseq):,}")

    # Full sequence for baseline
    lz_full = CollatzClassifier.lz_complexity(classes)
    max_lz_full = len(classes) / max(np.log2(len(classes)), 1)
    ratio_full = lz_full / max_lz_full

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    rs = list(results.keys())
    ratios = [results[r][1] for r in rs]
    ax.bar(rs, ratios, color="steelblue", alpha=0.8)
    ax.axhline(ratio_full, color="red", ls="--", lw=1.5,
               label=f"Full sequence: {ratio_full:.4f}")
    ax.set_xlabel(f"Residue class (mod {M})")
    ax.set_ylabel("LZ complexity / max")
    ax.set_title("Is incompressibility uniform across residue classes?")
    ax.legend()
    ax.grid(alpha=0.2)

    # Class proportions per residue
    ax = axes[1]
    for r in range(M):
        idx = np.arange(r, limit, M)
        if r == 0:
            idx = idx[1:]
        subseq = classes[idx]
        fast_frac = (subseq == 1).mean()
        slow_frac = (subseq == 2).mean()
        ambig_frac = (subseq == 0).mean()
        ax.barh(r - 0.2, fast_frac, height=0.2, color="#4477AA", label="Fast" if r == 0 else "")
        ax.barh(r, ambig_frac, height=0.2, color="#DDCC77", label="Ambig" if r == 0 else "")
        ax.barh(r + 0.2, slow_frac, height=0.2, color="#CC6677", label="Slow" if r == 0 else "")

    ax.set_ylabel(f"Residue class (mod {M})")
    ax.set_xlabel("Fraction")
    ax.set_title("Class composition per residue")
    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()
    savefig("18_conditional_complexity.png")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Primary computation
    LIMIT = 10_000_000
    SMALL = 200_000   # for parity matrix / SVD (memory-bounded)

    print("=" * 60)
    print("Computing primary dataset...")
    print("=" * 60)
    h = CollatzHistogram(LIMIT).compute()
    mix = DistributionMixture(h.x, h.y).run_tournament()
    clf = CollatzClassifier(mix)

    # Experiments 1-4 (fast, no recomputation)
    exp1_tournament(h, mix)
    exp2_purity(h, clf)
    exp3_threshold_sweep(clf, h.lengths)
    exp4_posterior_entropy(clf, h.lengths)

    # Experiment 5: scale dependence (recomputes at multiple N)
    exp5_scale_dependence()

    # Experiment 6: parity-code complexity (needs small parity matrix)
    print("\n" + "=" * 60)
    print("Computing small dataset for parity matrix...")
    print("=" * 60)
    h_small = CollatzHistogram(SMALL).compute()
    exp6_code_complexity(h_small)

    # Experiments 7-9 (use primary dataset)
    exp7_ternary(clf, h.lengths)
    exp8_superposition_heatmap(clf, h.lengths)
    exp9_posterior_wave(clf, mix)

    # Experiments 10-12 (use primary dataset)
    exp10_residue_classes(h.lengths, LIMIT)
    exp11_2adic(clf, h.lengths, LIMIT)
    exp12_mutual_info(clf, h.lengths, LIMIT)

    # Experiment 13: SVD (uses small parity matrix)
    exp13_svd_parity(h_small)

    # Experiments 14-18 (14 and 16 recompute at multiple N)
    exp14_convergence()
    exp15_bit_collapse(clf, h.lengths, LIMIT)
    exp16_density_matrix()
    exp17_multi_gmm(h.lengths)
    exp18_conditional_complexity(clf, h.lengths, LIMIT)

    print("\n" + "=" * 60)
    print("All 18 experiments complete. Figures in ./figures/")
    print("=" * 60)
