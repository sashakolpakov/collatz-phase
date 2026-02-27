#!/usr/bin/env python3
"""
Experiment 40 — Local drift rate as a function of orbit height.

Hypothesis: The Markov model assumes constant drift. If there's a height range
where drift weakens or reverses ("shelf"), orbits reaching it get trapped → slow mode.
"""

import os, sys, warnings, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit, prange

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
def _compute_log_orbits(limit, max_steps):
    """Full orbits in log-space. Returns log_vals[i, step] and orbit_lens[i]."""
    log_vals = np.full((limit, max_steps), np.nan, dtype=np.float64)
    orbit_lens = np.zeros(limit, dtype=np.int32)
    for i in prange(limit):
        n = i + 1
        step = 0
        while n > 1 and step < max_steps:
            log_vals[i, step] = np.log(float(n))
            if n & 1:
                n = 3 * n + 1
            else:
                n = n >> 1
            step += 1
        if n == 1 and step < max_steps:
            log_vals[i, step] = 0.0  # log(1) = 0
        orbit_lens[i] = step
    return log_vals, orbit_lens


# ═════════════════════════════════════════════════════════════════════════
# Experiment 40
# ═════════════════════════════════════════════════════════════════════════

def exp40_local_drift(small, crossover=198):
    """
    Experiment 40 — Local drift rate vs orbit height.

    Part A: Empirical local drift as a function of log(n).
    Part B: Drift separated by fast/slow orbits.
    Part C: Dwell time per height band, fast vs slow.
    """
    print("\n" + "=" * 60)
    print("[Exp 40] Local drift rate vs orbit height")
    print("=" * 60)

    MAX_STEPS = 600

    h = CollatzHistogram(small).compute()
    lengths = h.lengths[:small].astype(float)
    fast_mask = lengths < crossover
    slow_mask = lengths >= crossover
    print(f"  Crossover = {crossover}: fast = {fast_mask.sum():,}, slow = {slow_mask.sum():,}")

    print("  Computing log-space orbits...")
    t0 = time.time()
    log_vals, orbit_lens = _compute_log_orbits(small, MAX_STEPS)
    print(f"  Done in {time.time() - t0:.1f}s")

    # ── Part A: Empirical local drift ──────────────────────────

    print("\n  Part A: Empirical local drift")
    print("  " + "-" * 50)

    # Collect all (log_n, delta_log) pairs
    n_bins = 50
    # Determine range of log values
    all_valid = log_vals[np.isfinite(log_vals)]
    log_min, log_max = np.percentile(all_valid, [1, 99])
    bin_edges = np.linspace(log_min, log_max, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Accumulate drift per bin (all, fast, slow)
    drift_sum_all = np.zeros(n_bins)
    drift_count_all = np.zeros(n_bins)
    drift_sum_fast = np.zeros(n_bins)
    drift_count_fast = np.zeros(n_bins)
    drift_sum_slow = np.zeros(n_bins)
    drift_count_slow = np.zeros(n_bins)
    # Dwell counts
    dwell_fast = np.zeros(n_bins)
    dwell_slow = np.zeros(n_bins)

    for i in range(small):
        L = int(orbit_lens[i])
        if L < 2:
            continue
        is_fast = fast_mask[i]
        for j in range(L - 1):
            lv = log_vals[i, j]
            lv_next = log_vals[i, j + 1]
            if np.isnan(lv) or np.isnan(lv_next):
                continue
            delta = lv_next - lv
            b = int((lv - log_min) / (log_max - log_min) * n_bins)
            if b < 0 or b >= n_bins:
                continue
            drift_sum_all[b] += delta
            drift_count_all[b] += 1
            if is_fast:
                drift_sum_fast[b] += delta
                drift_count_fast[b] += 1
                dwell_fast[b] += 1
            else:
                drift_sum_slow[b] += delta
                drift_count_slow[b] += 1
                dwell_slow[b] += 1

    drift_mean_all = np.where(drift_count_all > 0, drift_sum_all / drift_count_all, np.nan)
    drift_mean_fast = np.where(drift_count_fast > 0, drift_sum_fast / drift_count_fast, np.nan)
    drift_mean_slow = np.where(drift_count_slow > 0, drift_sum_slow / drift_count_slow, np.nan)

    # Markov constant drift per raw step:
    # Each step is either odd (prob ~0.4) → Δlog = log(3)+log(2)-log(2) ... actually:
    # odd step: n -> (3n+1)/2 if we combine, but raw: n -> 3n+1 then 3n+1 -> (3n+1)/2
    # Per raw step: odd → Δlog ≈ log(3) + log(1+1/n) ≈ log(3); even → Δlog = -log(2)
    # Empirical p_odd ≈ 0.4 (from Markov chain on mod 2)
    # But per raw step at a given height, the expected drift = p_odd*log(3) + p_even*(-log(2))
    # With p_odd ≈ ln2/(ln2+ln3) ≈ 0.387
    p_odd = np.log(2) / (np.log(2) + np.log(3))
    markov_drift = p_odd * np.log(3) + (1 - p_odd) * (-np.log(2))
    print(f"  Markov constant drift/step = {markov_drift:.4f}")
    print(f"  p_odd (Markov) = {p_odd:.4f}")

    # Find shelf: where drift is significantly weaker than Markov
    valid_bins = drift_count_all > 100
    if valid_bins.any():
        drift_dev = drift_mean_all - markov_drift
        max_dev_idx = np.nanargmax(np.where(valid_bins, drift_dev, -np.inf))
        print(f"  Max positive drift deviation at log(n) = {bin_centers[max_dev_idx]:.2f}")
        print(f"    drift = {drift_mean_all[max_dev_idx]:.4f} vs Markov = {markov_drift:.4f}")
        print(f"    deviation = {drift_dev[max_dev_idx]:.4f}")

    # ── Part B: Drift by fast/slow ─────────────────────────────

    print("\n  Part B: Drift by fast vs slow")
    print("  " + "-" * 50)

    # Compare drift profiles
    both_valid = (drift_count_fast > 50) & (drift_count_slow > 50)
    if both_valid.any():
        diff = drift_mean_slow[both_valid] - drift_mean_fast[both_valid]
        max_diff_local = np.nanmax(np.abs(diff))
        mean_diff = np.nanmean(diff)
        print(f"  Mean drift difference (slow - fast): {mean_diff:.5f}")
        print(f"  Max |drift difference|: {max_diff_local:.5f}")

    # ── Part C: Dwell time per height band ─────────────────────

    print("\n  Part C: Dwell time per height band")
    print("  " + "-" * 50)

    # Normalize dwell by number of orbits in each class
    n_fast = fast_mask.sum()
    n_slow = slow_mask.sum()
    dwell_fast_norm = dwell_fast / max(n_fast, 1)
    dwell_slow_norm = dwell_slow / max(n_slow, 1)

    # Sticky bands: where slow orbits spend disproportionately more time
    dwell_ratio = dwell_slow_norm / np.maximum(dwell_fast_norm, 1e-10)
    sticky_idx = np.nanargmax(np.where(dwell_fast_norm > 0.1, dwell_ratio, 0))
    print(f"  Stickiest band for slow orbits: log(n) ≈ {bin_centers[sticky_idx]:.2f}")
    print(f"    dwell ratio (slow/fast) = {dwell_ratio[sticky_idx]:.2f}")
    print(f"    slow mean steps/orbit in band: {dwell_slow_norm[sticky_idx]:.2f}")
    print(f"    fast mean steps/orbit in band: {dwell_fast_norm[sticky_idx]:.2f}")

    # ── Figure ─────────────────────────────────────────────────

    print("\n  Generating figure...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Panel 1: Local drift vs log(n) + Markov constant
    ax = axes[0, 0]
    valid_a = drift_count_all > 100
    ax.plot(bin_centers[valid_a], drift_mean_all[valid_a], 'k-o', ms=3, lw=1.2,
            label='Empirical drift')
    ax.axhline(markov_drift, color='red', ls='--', lw=1.5,
               label=f'Markov constant = {markov_drift:.4f}')
    ax.axhline(0, color='gray', ls=':', alpha=0.5)
    ax.fill_between(bin_centers[valid_a], markov_drift, drift_mean_all[valid_a],
                    alpha=0.2, color='orange')
    ax.set_xlabel('log(n)')
    ax.set_ylabel('Mean Δlog(n) per step')
    ax.set_title('A. Local drift rate vs orbit height')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 2: Local drift fast vs slow
    ax = axes[0, 1]
    vf = drift_count_fast > 50
    vs = drift_count_slow > 50
    ax.plot(bin_centers[vf], drift_mean_fast[vf], 'b-o', ms=3, lw=1, label='Fast', alpha=0.8)
    ax.plot(bin_centers[vs], drift_mean_slow[vs], 'r-o', ms=3, lw=1, label='Slow', alpha=0.8)
    ax.axhline(markov_drift, color='gray', ls='--', lw=1, alpha=0.5, label='Markov')
    ax.axhline(0, color='gray', ls=':', alpha=0.3)
    ax.set_xlabel('log(n)')
    ax.set_ylabel('Mean Δlog(n) per step')
    ax.set_title('B. Local drift: fast vs slow orbits')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 3: Dwell-time heatmap by height band
    ax = axes[1, 0]
    width = (bin_edges[1] - bin_edges[0]) * 0.4
    ax.bar(bin_centers - width/2, dwell_fast_norm, width=width, color='blue',
           alpha=0.6, label='Fast')
    ax.bar(bin_centers + width/2, dwell_slow_norm, width=width, color='red',
           alpha=0.6, label='Slow')
    ax.set_xlabel('log(n)')
    ax.set_ylabel('Mean steps per orbit in band')
    ax.set_title('C. Dwell time per height band')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 4: Summary
    ax = axes[1, 1]
    ax.axis("off")
    lines = [
        "Experiment 40 — Local drift rate vs orbit height",
        "",
        f"N = {small:,}   crossover = {crossover}",
        f"fast = {n_fast:,}   slow = {n_slow:,}",
        "",
        f"Markov constant drift/step = {markov_drift:.4f}",
        f"p_odd (Markov) = {p_odd:.4f}",
        "",
    ]
    if valid_bins.any():
        lines += [
            f"Max drift deviation: log(n) ≈ {bin_centers[max_dev_idx]:.2f}",
            f"  drift = {drift_mean_all[max_dev_idx]:.4f} (Δ = {drift_dev[max_dev_idx]:+.4f})",
        ]
    if both_valid.any():
        lines += [
            f"Mean drift diff (slow−fast) = {mean_diff:+.5f}",
            f"Max |drift diff| = {max_diff_local:.5f}",
        ]
    lines += [
        "",
        f"Stickiest band: log(n) ≈ {bin_centers[sticky_idx]:.2f}",
        f"  dwell ratio (slow/fast) = {dwell_ratio[sticky_idx]:.2f}",
    ]
    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            fontsize=9, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.8))

    plt.suptitle("Experiment 40 — Local drift rate vs orbit height", fontsize=13)
    plt.tight_layout()
    savefig("40_local_drift.png")

    results = {
        "markov_drift": markov_drift,
        "p_odd": p_odd,
        "sticky_band_log": bin_centers[sticky_idx],
        "sticky_dwell_ratio": dwell_ratio[sticky_idx],
    }
    if valid_bins.any():
        results["max_dev_log"] = bin_centers[max_dev_idx]
        results["max_dev_value"] = drift_dev[max_dev_idx]
    if both_valid.any():
        results["mean_drift_diff_slow_fast"] = mean_diff
        results["max_abs_drift_diff"] = max_diff_local

    print("\n  Exp 40 complete.")
    return results


# ═════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)

    SMALL = 200_000
    CROSSOVER = 198

    t_total = time.time()
    results = exp40_local_drift(SMALL, CROSSOVER)
    elapsed = time.time() - t_total

    print("\n" + "=" * 60)
    print(f"Experiment 40 complete in {elapsed:.0f}s.")
    print("Figures in ./figures/")
    print("=" * 60)
