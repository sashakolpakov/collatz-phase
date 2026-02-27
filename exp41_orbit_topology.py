#!/usr/bin/env python3
"""
Experiment 41 — Orbit topology bifurcation.

Hypothesis: Orbits split into "overshooters" (high peak) vs "smooth descenders."
Peak height is the hidden variable that explains bimodality.
"""

import os, sys, warnings, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit, prange
from scipy.stats import gaussian_kde

from collatz_core import CollatzHistogram

warnings.filterwarnings("ignore")
FIGDIR = "figures"
os.makedirs(FIGDIR, exist_ok=True)
DPI = 180


def savefig(name):
    path = os.path.join(FIGDIR, name)
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  -> saved {path}")


# ═════════════════════════════════════════════════════════════════════════
# Numba helpers
# ═════════════════════════════════════════════════════════════════════════

@njit(parallel=True)
def _compute_orbit_features(limit, max_steps):
    """Compute per-integer orbit features: peak, peak_step, n_upcrossings, stopping_time."""
    peaks = np.zeros(limit, dtype=np.float64)
    peak_steps = np.zeros(limit, dtype=np.int32)
    n_upcrossings = np.zeros(limit, dtype=np.int32)
    stopping_times = np.zeros(limit, dtype=np.int32)

    for i in prange(limit):
        n = i + 1
        start_n = float(n)
        step = 0
        max_val = float(n)
        max_step = 0
        prev_val = float(n)
        upcross = 0

        while n > 1 and step < max_steps:
            if n & 1:
                n = 3 * n + 1
            else:
                n = n >> 1
            step += 1
            cur_val = float(n)
            if cur_val > max_val:
                max_val = cur_val
                max_step = step
            # Count upcrossings: transition from below start_n to above
            if prev_val <= start_n and cur_val > start_n:
                upcross += 1
            prev_val = cur_val

        peaks[i] = max_val
        peak_steps[i] = max_step
        n_upcrossings[i] = upcross
        stopping_times[i] = step

    return peaks, peak_steps, n_upcrossings, stopping_times


# ═════════════════════════════════════════════════════════════════════════
# Experiment 41
# ═════════════════════════════════════════════════════════════════════════

def exp41_orbit_topology(small, crossover=198):
    """
    Experiment 41 — Orbit topology bifurcation.

    Part A: Peak height vs stopping time.
    Part B: Excursion ratio as classifier.
    Part C: Orbit shape clustering.
    """
    print("\n" + "=" * 60)
    print("[Exp 41] Orbit topology bifurcation")
    print("=" * 60)

    MAX_STEPS = 600

    h = CollatzHistogram(small).compute()
    lengths = h.lengths[:small].astype(float)
    fast_mask = lengths < crossover
    slow_mask = lengths >= crossover
    n_fast = fast_mask.sum()
    n_slow = slow_mask.sum()
    print(f"  Crossover = {crossover}: fast = {n_fast:,}, slow = {n_slow:,}")

    print("  Computing orbit features...")
    t0 = time.time()
    peaks, peak_steps, n_upcrossings, stopping_times = _compute_orbit_features(small, MAX_STEPS)
    print(f"  Done in {time.time() - t0:.1f}s")

    # Excursion ratio = peak / n
    start_vals = np.arange(1, small + 1, dtype=np.float64)
    excursion_ratio = peaks / start_vals
    log_peak = np.log(np.maximum(peaks, 1.0))

    # ── Part A: Peak height vs stopping time ───────────────────

    print("\n  Part A: Peak height vs stopping time")
    print("  " + "-" * 50)

    # Is log(peak) bimodal?
    log_peak_valid = log_peak[log_peak > 0]
    # Simple check: see if the histogram has two modes
    hist_lp, bin_edges_lp = np.histogram(log_peak_valid, bins=80)
    bin_centers_lp = 0.5 * (bin_edges_lp[:-1] + bin_edges_lp[1:])

    # Find local maxima in smoothed histogram
    from scipy.ndimage import gaussian_filter1d
    hist_smooth = gaussian_filter1d(hist_lp.astype(float), sigma=2)
    local_max_idx = []
    for k in range(1, len(hist_smooth) - 1):
        if hist_smooth[k] > hist_smooth[k-1] and hist_smooth[k] > hist_smooth[k+1]:
            local_max_idx.append(k)
    n_modes = len(local_max_idx)
    print(f"  log(peak) histogram modes found: {n_modes}")
    for idx in local_max_idx:
        print(f"    mode at log(peak) ≈ {bin_centers_lp[idx]:.2f}")

    # Correlation
    corr_peak_stop = np.corrcoef(log_peak, lengths)[0, 1]
    print(f"  Pearson r(log_peak, stopping_time) = {corr_peak_stop:.4f}")

    # ── Part B: Excursion ratio as classifier ──────────────────

    print("\n  Part B: Excursion ratio as classifier")
    print("  " + "-" * 50)

    log_excursion = np.log(np.maximum(excursion_ratio, 1e-10))
    exc_fast = log_excursion[fast_mask]
    exc_slow = log_excursion[slow_mask]

    # η² (eta squared): between-group variance / total variance
    grand_mean = log_excursion.mean()
    ss_between = n_fast * (exc_fast.mean() - grand_mean)**2 + \
                 n_slow * (exc_slow.mean() - grand_mean)**2
    ss_total = np.sum((log_excursion - grand_mean)**2)
    eta_sq = ss_between / ss_total if ss_total > 0 else 0
    print(f"  η² of log(excursion_ratio) on fast/slow = {eta_sq:.4f}")
    print(f"  Mean log(exc) fast = {exc_fast.mean():.3f}, slow = {exc_slow.mean():.3f}")

    # Separation in standard deviations
    pooled_std = np.sqrt(((n_fast - 1) * exc_fast.std()**2 + (n_slow - 1) * exc_slow.std()**2)
                         / (n_fast + n_slow - 2))
    cohens_d = (exc_slow.mean() - exc_fast.mean()) / pooled_std if pooled_std > 0 else 0
    print(f"  Cohen's d = {cohens_d:.3f}")

    # ── Part C: Orbit shape clustering ─────────────────────────

    print("\n  Part C: Orbit shape clustering")
    print("  " + "-" * 50)

    # Features: relative peak position, log excursion ratio, n_upcrossings
    rel_peak_pos = peak_steps.astype(float) / np.maximum(stopping_times.astype(float), 1.0)

    print(f"  Mean relative peak position: fast = {rel_peak_pos[fast_mask].mean():.3f}, "
          f"slow = {rel_peak_pos[slow_mask].mean():.3f}")
    print(f"  Mean n_upcrossings: fast = {n_upcrossings[fast_mask].mean():.2f}, "
          f"slow = {n_upcrossings[slow_mask].mean():.2f}")

    # η² for relative peak position
    gm_rpp = rel_peak_pos.mean()
    ss_b_rpp = n_fast * (rel_peak_pos[fast_mask].mean() - gm_rpp)**2 + \
               n_slow * (rel_peak_pos[slow_mask].mean() - gm_rpp)**2
    ss_t_rpp = np.sum((rel_peak_pos - gm_rpp)**2)
    eta_sq_rpp = ss_b_rpp / ss_t_rpp if ss_t_rpp > 0 else 0
    print(f"  η² of relative_peak_position on fast/slow = {eta_sq_rpp:.4f}")

    # ── Figure ─────────────────────────────────────────────────

    print("\n  Generating figure...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Panel 1: Hexbin log(peak) vs stopping time
    ax = axes[0, 0]
    hb = ax.hexbin(log_peak, lengths, gridsize=60, cmap='inferno', mincnt=1)
    plt.colorbar(hb, ax=ax, label='Count')
    ax.set_xlabel('log(peak)')
    ax.set_ylabel('Stopping time')
    ax.set_title(f'A. Peak height vs stopping time (r={corr_peak_stop:.3f})')
    ax.grid(alpha=0.2)

    # Panel 2: Excursion ratio histograms fast vs slow
    ax = axes[0, 1]
    bins_exc = np.linspace(np.percentile(log_excursion, 1),
                           np.percentile(log_excursion, 99), 60)
    ax.hist(exc_fast, bins=bins_exc, density=True, alpha=0.6, color='blue',
            label=f'Fast (n={n_fast:,})')
    ax.hist(exc_slow, bins=bins_exc, density=True, alpha=0.6, color='red',
            label=f'Slow (n={n_slow:,})')
    ax.set_xlabel('log(excursion ratio)')
    ax.set_ylabel('Density')
    ax.set_title(f'B. Excursion ratio: fast vs slow (η²={eta_sq:.4f})')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 3: 2D scatter peak_position vs excursion_ratio colored by stopping time
    ax = axes[1, 0]
    # Subsample for plotting
    n_plot = min(20000, small)
    idx_plot = np.random.default_rng(42).choice(small, n_plot, replace=False)
    sc = ax.scatter(rel_peak_pos[idx_plot], log_excursion[idx_plot],
                    c=lengths[idx_plot], cmap='coolwarm', s=1, alpha=0.4,
                    vmin=np.percentile(lengths, 5), vmax=np.percentile(lengths, 95))
    plt.colorbar(sc, ax=ax, label='Stopping time')
    ax.set_xlabel('Relative peak position (peak_step / total)')
    ax.set_ylabel('log(excursion ratio)')
    ax.set_title('C. Orbit shape space colored by stopping time')
    ax.grid(alpha=0.2)

    # Panel 4: Summary
    ax = axes[1, 1]
    ax.axis("off")
    lines = [
        "Experiment 41 — Orbit topology bifurcation",
        "",
        f"N = {small:,}   crossover = {crossover}",
        f"fast = {n_fast:,}   slow = {n_slow:,}",
        "",
        f"r(log_peak, stopping_time) = {corr_peak_stop:.4f}",
        f"log(peak) modes found: {n_modes}",
        "",
        f"Excursion ratio η² = {eta_sq:.4f}",
        f"Cohen's d = {cohens_d:.3f}",
        "",
        f"Relative peak position η² = {eta_sq_rpp:.4f}",
        f"  fast: {rel_peak_pos[fast_mask].mean():.3f}",
        f"  slow: {rel_peak_pos[slow_mask].mean():.3f}",
        "",
        f"Upcrossings: fast={n_upcrossings[fast_mask].mean():.2f}, "
        f"slow={n_upcrossings[slow_mask].mean():.2f}",
    ]
    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            fontsize=9, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.8))

    plt.suptitle("Experiment 41 — Orbit topology bifurcation", fontsize=13)
    plt.tight_layout()
    savefig("41_orbit_topology.png")

    results = {
        "corr_peak_stop": corr_peak_stop,
        "n_modes_log_peak": n_modes,
        "eta_sq_excursion": eta_sq,
        "cohens_d_excursion": cohens_d,
        "eta_sq_rel_peak_pos": eta_sq_rpp,
        "mean_upcross_fast": n_upcrossings[fast_mask].mean(),
        "mean_upcross_slow": n_upcrossings[slow_mask].mean(),
    }
    print("\n  Exp 41 complete.")
    return results


# ═════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)

    SMALL = 200_000
    CROSSOVER = 198

    t_total = time.time()
    results = exp41_orbit_topology(SMALL, CROSSOVER)
    elapsed = time.time() - t_total

    print("\n" + "=" * 60)
    print(f"Experiment 41 complete in {elapsed:.0f}s.")
    print("Figures in ./figures/")
    print("=" * 60)
