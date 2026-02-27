#!/usr/bin/env python3
"""
Phase 2 — Superposition: entanglement and density matrix.

Experiments 19–21:
  19  Trajectory-space posterior — does full trajectory collapse the superposition?
  20  Conditional MI — entanglement beyond stopping-time correlation
  21  Density matrix coherence — is the superposition real or classical ignorance?
"""

import os, sys, warnings, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse.linalg import svds
from sklearn.mixture import GaussianMixture

from collatz_core import (
    CollatzHistogram, DistributionMixture, CollatzClassifier,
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


def safe_max_posterior(clf, lengths):
    """Return purity clamped to [0.5, 1]."""
    p1, p2 = safe_posterior(clf, lengths)
    return np.maximum(p1, p2)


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
# Experiment 19 — Trajectory-space posterior
# ═════════════════════════════════════════════════════════════════════════

def exp19_trajectory_posterior(clf_main):
    """
    Does the full parity trajectory carry more phase information than
    stopping time alone?  We build the parity matrix for a small N,
    reduce via SVD, fit a 2-component GMM in that space, and compare
    the resulting purity to the stopping-time-only purity (from clf_main).
    """
    print("\n" + "=" * 60)
    print("[Exp 19] Trajectory-space posterior")
    print("=" * 60)

    N = 50_000

    t0 = time.time()
    h = CollatzHistogram(N).compute()
    print(f"  Histogram: {time.time()-t0:.1f}s")

    # Stopping-time purity from the main (stable) classifier
    st_purity = safe_max_posterior(clf_main, h.lengths)
    print(f"  Stopping-time purity: mean={st_purity.mean():.4f}, "
          f"min={st_purity.min():.4f}, max={st_purity.max():.4f}")

    # Build parity matrix
    t0 = time.time()
    print("  Building parity matrix ...")
    X, L = h.build_parity_matrix()
    print(f"  Parity matrix {X.shape}, nnz={X.nnz:,}, took {time.time()-t0:.1f}s")

    # SVD
    k_svd = 10
    t0 = time.time()
    print(f"  SVD top-{k_svd} ...")
    U, S, Vt = svds(X.astype(float), k=k_svd)
    order = np.argsort(-S)
    U, S = U[:, order], S[order]
    Z = U * S  # (N, k_svd)
    print(f"  SVD done, took {time.time()-t0:.1f}s")

    # 2-component GMM in trajectory space
    t0 = time.time()
    print(f"  Fitting 2-GMM in {k_svd}D (diag covariance) ...")
    gm = GaussianMixture(n_components=2, covariance_type="diag",
                         n_init=1, max_iter=200, random_state=42).fit(Z)
    traj_post = gm.predict_proba(Z)
    traj_purity = traj_post.max(axis=1)
    print(f"  GMM done, took {time.time()-t0:.1f}s")
    print(f"  Trajectory purity: mean={traj_purity.mean():.4f}")

    # Within same stopping time: do trajectories still vary?
    print("  Checking within-t trajectory diversity ...")
    st_vals, counts = np.unique(h.lengths, return_counts=True)
    big_ts = st_vals[counts >= 100]
    within_t_range = []
    ts_for_plot = []
    for t in big_ts:
        if t < 10 or t > 500:
            continue
        mask = h.lengths == t
        tp = traj_purity[mask]
        within_t_range.append(np.percentile(tp, 90) - np.percentile(tp, 10))
        ts_for_plot.append(t)

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.hist(st_purity, bins=100, alpha=0.6, color="steelblue", density=True,
            label=f"Stopping-time only (mean={st_purity.mean():.3f})")
    ax.hist(traj_purity, bins=100, alpha=0.6, color="darkorange", density=True,
            label=f"Full trajectory SVD-{k_svd} (mean={traj_purity.mean():.3f})")
    ax.set_xlabel("Purity (max posterior)")
    ax.set_ylabel("Density")
    ax.set_title("Does trajectory information collapse the superposition?")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    rng = np.random.default_rng(42)
    idx = rng.choice(N, min(20_000, N), replace=False)
    ax.scatter(st_purity[idx], traj_purity[idx], s=0.5, alpha=0.3, c="steelblue")
    ax.plot([0.5, 1], [0.5, 1], "r--", lw=1, label="No change")
    ax.set_xlabel("Stopping-time purity")
    ax.set_ylabel("Trajectory-space purity")
    ax.set_title("Per-integer purity: stopping time vs trajectory")
    ax.legend()
    ax.grid(alpha=0.2)

    ax = axes[1, 0]
    if within_t_range:
        ax.scatter(ts_for_plot, within_t_range, s=8, color="purple", alpha=0.6)
    ax.set_xlabel("Stopping time t")
    ax.set_ylabel("90th–10th percentile of trajectory purity")
    ax.set_title("Trajectory diversity among integers with SAME stopping time")
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    order_idx = np.argsort(h.lengths)
    w = 500
    kern = np.ones(w) / w
    st_sm = np.convolve(st_purity[order_idx], kern, mode="valid")
    tr_sm = np.convolve(traj_purity[order_idx], kern, mode="valid")
    t_sm = np.convolve(h.lengths[order_idx].astype(float), kern, mode="valid")
    ax.plot(t_sm, st_sm, color="steelblue", lw=1.5, label="Stopping-time", alpha=0.8)
    ax.plot(t_sm, tr_sm, color="darkorange", lw=1.5, label="Trajectory", alpha=0.8)
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Mean purity (smoothed)")
    ax.set_title("Purity profiles along stopping-time axis")
    ax.legend()
    ax.grid(alpha=0.2)

    plt.suptitle("Experiment 19 — Does full trajectory resolve the superposition?",
                 fontsize=13)
    plt.tight_layout()
    savefig("19_trajectory_posterior.png")

    gain = traj_purity.mean() - st_purity.mean()
    print(f"  Purity gain from trajectory: {gain:+.4f}")
    if within_t_range:
        print(f"  Mean within-t purity spread: {np.mean(within_t_range):.4f}")

    return Z, h, gm


# ═════════════════════════════════════════════════════════════════════════
# Experiment 20 — Conditional MI (entanglement)
# ═════════════════════════════════════════════════════════════════════════

def exp20_conditional_mi(Z, h, clf_main, gm):
    """
    MI(n, n+1) is high.  But is that just because nearby integers have
    similar stopping times?  We condition on the stopping-time pair and
    measure RESIDUAL MI in trajectory space.
    """
    print("\n" + "=" * 60)
    print("[Exp 20] Conditional MI — entanglement beyond stopping time")
    print("=" * 60)

    lengths = h.lengths
    N = len(lengths)

    # Trajectory-space posteriors (discretised)
    traj_post = gm.predict_proba(Z)[:, 0]
    n_bins = 10
    traj_binned = np.clip((traj_post * n_bins).astype(int), 0, n_bins - 1)

    # Stopping-time posteriors (from main classifier, clamped)
    st_post, _ = safe_posterior(clf_main, lengths)
    st_binned = np.clip((st_post * n_bins).astype(int), 0, n_bins - 1)

    # Stopping-time bins for conditioning
    t_nbins = 25
    t_max = float(np.percentile(lengths, 99))
    t_binned = np.clip((lengths.astype(float) / t_max * t_nbins).astype(int),
                       0, t_nbins - 1)

    # Lag-dependent MI
    max_lag = 30
    uncond_mi = []
    cond_mi = []

    for lag in range(1, max_lag + 1):
        a = traj_binned[:N - lag]
        b = traj_binned[lag:]
        umi = compute_mi(a, b)
        uncond_mi.append(umi)

        ta = t_binned[:N - lag]
        tb = t_binned[lag:]
        pair_bin = ta * t_nbins + tb
        unique_bins, inverse = np.unique(pair_bin, return_inverse=True)

        weighted_mi = 0.0
        total = 0
        for idx_b in range(len(unique_bins)):
            mask = inverse == idx_b
            cnt = mask.sum()
            if cnt < 50:
                continue
            mi_val = compute_mi(a[mask], b[mask])
            weighted_mi += cnt * mi_val
            total += cnt
        cond_mi.append(weighted_mi / total if total > 0 else 0.0)

    # Same-stopping-time pairs
    print("  MI between random pairs with identical stopping time ...")
    same_t_records = []
    for t in range(30, 350, 5):
        mask = lengths == t
        n_t = mask.sum()
        if n_t < 200:
            continue
        indices = np.where(mask)[0]
        rng = np.random.default_rng(t)
        n_pairs = min(n_t // 2, 5000)
        perm = rng.permutation(n_t)
        ai = indices[perm[:n_pairs]]
        bi = indices[perm[n_pairs:2 * n_pairs]]
        mi = compute_mi(traj_binned[ai], traj_binned[bi])
        same_t_records.append((t, mi, n_t))

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    lags = list(range(1, max_lag + 1))

    ax = axes[0, 0]
    ax.plot(lags, uncond_mi, "o-", color="steelblue", ms=4,
            label="Total MI (trajectory)")
    ax.plot(lags, cond_mi, "s-", color="darkorange", ms=4,
            label="Residual MI | stopping-time bins")
    ax.set_xlabel("Lag")
    ax.set_ylabel("MI (bits)")
    ax.set_title("Trajectory MI: total vs residual after conditioning")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    frac = [c / u if u > 1e-9 else 0 for c, u in zip(cond_mi, uncond_mi)]
    ax.plot(lags, frac, "o-", color="green", ms=4)
    ax.axhline(0, color="gray", ls=":", lw=0.8)
    ax.axhline(1, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("Lag")
    ax.set_ylabel("Residual / Total MI")
    ax.set_title("Fraction of MI NOT explained by stopping time")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(alpha=0.2)

    ax = axes[1, 0]
    if same_t_records:
        ts = [r[0] for r in same_t_records]
        mis = [r[1] for r in same_t_records]
        ax.bar(ts, mis, width=4, color="purple", alpha=0.7)
    ax.set_xlabel("Stopping time t")
    ax.set_ylabel("MI (bits)")
    ax.set_title("MI between random same-t pairs\n(trajectory entanglement at fixed stopping time)")
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    ax.axis("off")
    st_mi = compute_mi(st_binned[:N - 1], st_binned[1:])
    summary = (
        f"Unconditional MI(n, n+1):\n"
        f"  Stopping-time posteriors:  {st_mi:.4f} bits\n"
        f"  Trajectory posteriors:     {uncond_mi[0]:.4f} bits\n\n"
        f"Conditional MI(traj | stopping-time):\n"
        f"  At lag 1: {cond_mi[0]:.4f} bits  ({frac[0]:.1%} of total)\n"
        f"  At lag 2: {cond_mi[1]:.4f} bits  ({frac[1]:.1%} of total)\n"
        f"  At lag 5: {cond_mi[4]:.4f} bits  ({frac[4]:.1%} of total)\n\n"
        f"Same-t trajectory MI:\n"
    )
    if same_t_records:
        summary += (
            f"  Mean: {np.mean([r[1] for r in same_t_records]):.4f} bits\n"
            f"  Max:  {max(r[1] for r in same_t_records):.4f} bits\n\n"
        )
    summary += (
        f"If residual MI > 0:\n"
        f"  Trajectories carry information about\n"
        f"  neighbors BEYOND stopping-time similarity.\n"
        f"  = entanglement in trajectory space."
    )
    ax.text(0.05, 0.5, summary, fontsize=10, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 20 — Entanglement: trajectory correlations beyond stopping time",
                 fontsize=13)
    plt.tight_layout()
    savefig("20_conditional_mi.png")

    print(f"  Total MI(traj, lag=1)    = {uncond_mi[0]:.6f} bits")
    print(f"  Residual MI(traj|t, l=1) = {cond_mi[0]:.6f} bits  ({frac[0]:.1%})")


# ═════════════════════════════════════════════════════════════════════════
# Experiment 21 — Density matrix coherence
# ═════════════════════════════════════════════════════════════════════════

def exp21_density_matrix(clf, lengths):
    """
    Construct the 2x2 ensemble density matrix and measure coherence.

    For each integer n:  p = P(fast|t_n),  q = 1-p

      |ψ(n)⟩ = √p |fast⟩ + √q |slow⟩

      ρ(n)  = [ p       √(pq) ]
              [ √(pq)     q   ]

      ρ̄     = (1/N) Σ ρ(n)

    Coherence ratio = ⟨√(pq)⟩ / √(⟨p⟩⟨q⟩)
      → 1  means all integers in same superposition (fully coherent)
      → 0  means integers are pure |fast⟩ or |slow⟩ (classical mixture)
    """
    print("\n" + "=" * 60)
    print("[Exp 21] Density matrix coherence")
    print("=" * 60)

    total_N = len(lengths)
    scales = [s for s in [10_000, 50_000, 100_000, 500_000,
                          1_000_000, 5_000_000, 10_000_000]
              if s <= total_N]
    records = []

    for N in scales:
        lens = lengths[:N]
        p_fast, _ = safe_posterior(clf, lens)
        p_slow = 1.0 - p_fast

        # Sanity check
        assert p_fast.min() >= 0 and p_fast.max() <= 1, \
            f"Posterior out of range: [{p_fast.min()}, {p_fast.max()}]"

        rho_11 = p_fast.mean()
        rho_22 = p_slow.mean()
        rho_12 = np.sqrt(p_fast * p_slow).mean()

        rho = np.array([[rho_11, rho_12],
                        [rho_12, rho_22]])

        purity = float(np.trace(rho @ rho))

        eigvals = np.linalg.eigvalsh(rho)
        eigvals = eigvals[eigvals > 1e-15]
        vn_entropy = float(-np.sum(eigvals * np.log2(eigvals)))

        purity_cl = rho_11 ** 2 + rho_22 ** 2
        eig_cl = np.array([rho_11, rho_22])
        eig_cl = eig_cl[eig_cl > 1e-15]
        vn_cl = float(-np.sum(eig_cl * np.log2(eig_cl)))

        max_coh = np.sqrt(rho_11 * rho_22)
        coh_ratio = rho_12 / max_coh if max_coh > 0 else 0.0

        records.append(dict(
            N=N, rho=rho,
            purity=purity, purity_cl=purity_cl,
            vn=vn_entropy, vn_cl=vn_cl,
            coherence=rho_12, max_coherence=max_coh,
            coh_ratio=coh_ratio,
        ))
        print(f"  N={N:>10,}  ρ12={rho_12:.6f}  ratio={coh_ratio:.4f}  "
              f"Tr(ρ²)={purity:.6f}  classical={purity_cl:.6f}")

    # --- Plot ---
    Ns = [r["N"] for r in records]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    ax = axes[0, 0]
    ax.semilogx(Ns, [r["coherence"] for r in records],
                "o-", color="purple", ms=6, label="actual ⟨√(pq)⟩")
    ax.semilogx(Ns, [r["max_coherence"] for r in records],
                "s--", color="gray", ms=6, label="max √(⟨p⟩⟨q⟩)")
    ax.set_xlabel("N")
    ax.set_ylabel("|ρ₁₂|")
    ax.set_title("Off-diagonal coherence vs scale")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    ax.semilogx(Ns, [r["coh_ratio"] for r in records],
                "o-", color="darkorange", ms=6)
    ax.axhline(1.0, color="red", ls=":", label="Fully coherent")
    ax.axhline(0.0, color="blue", ls=":", label="Fully decoherent")
    ax.set_xlabel("N")
    ax.set_ylabel("coherence ratio")
    ax.set_title("Coherence ratio — superposition vs classical")
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    ax = axes[0, 2]
    ax.semilogx(Ns, [r["purity"] for r in records],
                "o-", color="steelblue", ms=6, label="Tr(ρ²) with coherence")
    ax.semilogx(Ns, [r["purity_cl"] for r in records],
                "s--", color="gray", ms=6, label="Tr(ρ²) classical")
    ax.axhline(0.5, color="red", ls=":", alpha=0.5, label="Maximally mixed")
    ax.set_xlabel("N")
    ax.set_ylabel("Tr(ρ²)")
    ax.set_title("Ensemble purity")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    ax = axes[1, 0]
    ax.semilogx(Ns, [r["vn"] for r in records],
                "o-", color="steelblue", ms=6, label="S(ρ̄) with coherence")
    ax.semilogx(Ns, [r["vn_cl"] for r in records],
                "s--", color="gray", ms=6, label="S(ρ_classical)")
    ax.axhline(1.0, color="red", ls=":", alpha=0.5, label="Max = 1 bit")
    ax.set_xlabel("N")
    ax.set_ylabel("Von Neumann entropy (bits)")
    ax.set_title("Ensemble entropy")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    r = records[-1]
    rho = r["rho"]
    im = ax.imshow(rho, cmap="RdBu_r", vmin=0, vmax=0.5)
    plt.colorbar(im, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["|fast⟩", "|slow⟩"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["⟨fast|", "⟨slow|"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{rho[i, j]:.4f}", ha="center", va="center",
                    fontsize=14, fontweight="bold",
                    color="white" if rho[i, j] > 0.35 else "black")
    ax.set_title(f"ρ̄  at N = {r['N']:,}")

    ax = axes[1, 2]
    ax.axis("off")
    txt = (
        f"Ensemble density matrix (N={r['N']:,}):\n\n"
        f"  ρ̄ = [ {r['rho'][0,0]:.4f}   {r['rho'][0,1]:.4f} ]\n"
        f"       [ {r['rho'][1,0]:.4f}   {r['rho'][1,1]:.4f} ]\n\n"
        f"  Coherence ratio = {r['coh_ratio']:.4f}\n"
        f"    (1.0 = pure superposition,\n"
        f"     0.0 = classical mixture)\n\n"
        f"  Tr(ρ²) with coherence  = {r['purity']:.4f}\n"
        f"  Tr(ρ²) classical       = {r['purity_cl']:.4f}\n"
        f"  Coherence boost        = +{r['purity'] - r['purity_cl']:.4f}\n\n"
        f"  Von Neumann S(ρ̄)      = {r['vn']:.4f} bits\n"
        f"  Classical S            = {r['vn_cl']:.4f} bits"
    )
    ax.text(0.02, 0.5, txt, fontsize=10, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 21 — Density Matrix: is the superposition real?",
                 fontsize=14)
    plt.tight_layout()
    savefig("21_density_matrix.png")


# ═════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)

    # Large dataset for density matrix (posteriors are cheap, no parity matrix)
    LIMIT_BIG = 10_000_000
    print("=" * 60)
    print(f"Computing large dataset (N = {LIMIT_BIG:,}) for classifier + density matrix ...")
    print("=" * 60)
    h_big = CollatzHistogram(LIMIT_BIG).compute()
    mix_big = DistributionMixture(h_big.x, h_big.y).run_tournament()
    clf_main = CollatzClassifier(mix_big)

    # Verify posteriors are sane
    sample = h_big.lengths[:100_000]
    p1, p2 = safe_posterior(clf_main, sample)
    print(f"  Posterior check (first 100K): p_fast in [{p1.min():.4f}, {p1.max():.4f}], "
          f"mean purity = {np.maximum(p1, p2).mean():.4f}")

    # Exp 19 & 20 (parity matrix on small N, but classifier from big)
    Z, h_small, gm = exp19_trajectory_posterior(clf_main)
    exp20_conditional_mi(Z, h_small, clf_main, gm)

    # Exp 21 (density matrix — only posteriors, uses full 10M)
    exp21_density_matrix(clf_main, h_big.lengths)

    print("\n" + "=" * 60)
    print("Phase-2 experiments (19–21) complete. Figures in ./figures/")
    print("=" * 60)
