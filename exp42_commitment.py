#!/usr/bin/env python3
"""
Experiment 42 — Commitment point analysis.

Hypothesis: There's a step during the orbit where the outcome commits to fast
or slow. A narrow early window of parity flips determines everything.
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
def _compute_parity_sequences(limit, max_L, parity_out, seq_lengths_out):
    """Dense (limit × max_L) uint8 parity array."""
    for i in prange(limit):
        n = i + 1
        step = 0
        while n > 1 and step < max_L:
            if n & 1:
                parity_out[i, step] = 1
                n = 3 * n + 1
            else:
                parity_out[i, step] = 0
                n = n >> 1
            step += 1
        seq_lengths_out[i] = step


# ═════════════════════════════════════════════════════════════════════════
# Experiment 42
# ═════════════════════════════════════════════════════════════════════════

def exp42_commitment(small, crossover=198):
    """
    Experiment 42 — Commitment point analysis.

    Part A: Running prediction accuracy at each step.
    Part B: Conditional entropy H(fast/slow | drift_at_step_j).
    Part C: Marginal information gain ΔH per step.
    """
    print("\n" + "=" * 60)
    print("[Exp 42] Commitment point analysis")
    print("=" * 60)

    MAX_L = 600

    h = CollatzHistogram(small).compute()
    lengths = h.lengths[:small].astype(float)
    fast_mask = lengths < crossover
    slow_mask = lengths >= crossover
    n_fast = fast_mask.sum()
    n_slow = slow_mask.sum()
    print(f"  Crossover = {crossover}: fast = {n_fast:,}, slow = {n_slow:,}")

    print("  Computing parity sequences...")
    t0 = time.time()
    parity = np.zeros((small, MAX_L), dtype=np.uint8)
    seq_lengths = np.zeros(small, dtype=np.int32)
    _compute_parity_sequences(small, MAX_L, parity, seq_lengths)
    print(f"  Done in {time.time() - t0:.1f}s")

    # Compute cumulative drift for each integer at each step
    # drift per step: odd → log(3), even → -log(2)
    # But the parity encodes what happened: 1 = odd step (3n+1), 0 = even step (n/2)
    log3 = np.log(3)
    log2 = np.log(2)
    drift_per_step = parity.astype(np.float64) * (log3 + log2) - log2
    cum_drift = np.cumsum(drift_per_step, axis=1)

    # Binary label
    is_slow = slow_mask.astype(np.int32)

    # Base entropy H(fast/slow)
    p_slow = n_slow / small
    p_fast = n_fast / small
    H_base = -(p_fast * np.log2(max(p_fast, 1e-15)) + p_slow * np.log2(max(p_slow, 1e-15)))
    print(f"  Base entropy H(fast/slow) = {H_base:.4f} bits")

    max_step = 100  # analyze first 100 steps

    # ── Part A: Running prediction accuracy ────────────────────

    print("\n  Part A: Running prediction accuracy")
    print("  " + "-" * 50)

    accuracies = np.zeros(max_step)
    for j in range(max_step):
        # Only include integers whose orbit is at least j+1 steps long
        valid = seq_lengths > j
        if valid.sum() < 100:
            accuracies[j] = np.nan
            continue
        drift_j = cum_drift[valid, j]
        label_j = is_slow[valid]
        # Optimal threshold: median of drift
        thresh = np.median(drift_j)
        pred = (drift_j < thresh).astype(np.int32)  # lower drift → slow
        # Try both directions, pick better
        acc1 = (pred == label_j).mean()
        acc2 = (1 - pred == label_j).mean()
        accuracies[j] = max(acc1, acc2)

    # Find commitment point: first step where accuracy > 0.9 * max_accuracy
    max_acc = np.nanmax(accuracies)
    threshold_90 = 0.9 * max_acc
    commitment_step = max_step
    for j in range(max_step):
        if not np.isnan(accuracies[j]) and accuracies[j] >= threshold_90:
            commitment_step = j
            break
    print(f"  Max accuracy = {max_acc:.4f} at step {np.nanargmax(accuracies)}")
    print(f"  Commitment point (90% of max) = step {commitment_step}")
    print(f"  Accuracy at step 10: {accuracies[min(9, max_step-1)]:.4f}")
    print(f"  Accuracy at step 20: {accuracies[min(19, max_step-1)]:.4f}")
    print(f"  Accuracy at step 50: {accuracies[min(49, max_step-1)]:.4f}")

    # ── Part B: Conditional entropy ────────────────────────────

    print("\n  Part B: Conditional entropy")
    print("  " + "-" * 50)

    n_drift_bins = 20
    cond_entropy = np.zeros(max_step)

    for j in range(max_step):
        valid = seq_lengths > j
        if valid.sum() < 100:
            cond_entropy[j] = H_base
            continue
        drift_j = cum_drift[valid, j]
        label_j = is_slow[valid]
        n_valid = valid.sum()

        # Bin drift values
        percentiles = np.linspace(0, 100, n_drift_bins + 1)
        bin_edges_d = np.percentile(drift_j, percentiles)
        bin_edges_d[-1] += 1e-10  # ensure max value is included
        bin_idx = np.digitize(drift_j, bin_edges_d) - 1
        bin_idx = np.clip(bin_idx, 0, n_drift_bins - 1)

        H_j = 0.0
        for b in range(n_drift_bins):
            in_bin = bin_idx == b
            n_bin = in_bin.sum()
            if n_bin == 0:
                continue
            p_bin = n_bin / n_valid
            n_slow_bin = label_j[in_bin].sum()
            n_fast_bin = n_bin - n_slow_bin
            # Entropy within bin
            h_bin = 0.0
            for count in [n_slow_bin, n_fast_bin]:
                if count > 0:
                    p = count / n_bin
                    h_bin -= p * np.log2(p)
            H_j += p_bin * h_bin
        cond_entropy[j] = H_j

    print(f"  H at step 0:  {cond_entropy[0]:.4f} bits")
    print(f"  H at step 10: {cond_entropy[min(9, max_step-1)]:.4f} bits")
    print(f"  H at step 20: {cond_entropy[min(19, max_step-1)]:.4f} bits")
    print(f"  H at step 50: {cond_entropy[min(49, max_step-1)]:.4f} bits")
    print(f"  Min H = {np.min(cond_entropy):.4f} at step {np.argmin(cond_entropy)}")

    # ── Part C: Marginal information gain ──────────────────────

    print("\n  Part C: Marginal information gain")
    print("  " + "-" * 50)

    delta_H = np.zeros(max_step)
    delta_H[0] = H_base - cond_entropy[0]
    for j in range(1, max_step):
        delta_H[j] = cond_entropy[j - 1] - cond_entropy[j]

    # Top 5 most informative steps
    top5_idx = np.argsort(delta_H)[::-1][:5]
    print("  Top 5 most informative steps:")
    for rank, idx in enumerate(top5_idx):
        print(f"    #{rank+1}: step {idx}, ΔH = {delta_H[idx]:.5f} bits")

    # Map peak steps to typical orbit height
    # Compute mean log(n) at each step for the first 100 steps
    print("\n  Typical orbit height at informative steps:")
    for idx in top5_idx[:3]:
        valid = seq_lengths > idx
        if valid.sum() == 0:
            continue
        # We need actual orbit values at step idx. Recompute from parity.
        # cum_drift[i, j] ≈ log(n at step j+1) - log(n at step 0)
        # So log(n at step j) ≈ log(start) + cum_drift[i, j-1]
        start_log = np.log(np.arange(1, small + 1, dtype=np.float64))
        if idx > 0:
            height_at_step = start_log[valid] + cum_drift[valid, idx - 1]
        else:
            height_at_step = start_log[valid]
        mean_height = np.mean(height_at_step)
        print(f"    Step {idx}: mean log(n) ≈ {mean_height:.2f} (n ≈ {np.exp(mean_height):.0f})")

    # ── Figure ─────────────────────────────────────────────────

    print("\n  Generating figure...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    steps = np.arange(max_step)

    # Panel 1: Prediction accuracy vs step
    ax = axes[0, 0]
    ax.plot(steps, accuracies, 'b-', lw=1.5)
    ax.axhline(0.5, color='gray', ls=':', alpha=0.5, label='Chance')
    ax.axvline(commitment_step, color='red', ls='--', alpha=0.7,
               label=f'Commitment ≈ step {commitment_step}')
    ax.set_xlabel('Step j')
    ax.set_ylabel('Prediction accuracy')
    ax.set_title(f'A. Running accuracy (max = {max_acc:.3f})')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    ax.set_ylim(0.45, 1.02)

    # Panel 2: Conditional entropy vs step
    ax = axes[0, 1]
    ax.plot(steps, cond_entropy, 'r-', lw=1.5, label='H(fast/slow | drift at j)')
    ax.axhline(H_base, color='gray', ls='--', alpha=0.7,
               label=f'H(fast/slow) = {H_base:.3f}')
    ax.axvline(commitment_step, color='blue', ls='--', alpha=0.5)
    ax.set_xlabel('Step j')
    ax.set_ylabel('Conditional entropy (bits)')
    ax.set_title('B. Conditional entropy vs step')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 3: Marginal ΔH bar chart
    ax = axes[1, 0]
    colors = ['red' if idx in top5_idx else 'steelblue' for idx in range(max_step)]
    ax.bar(steps, delta_H, color=colors, width=1.0, alpha=0.7)
    ax.set_xlabel('Step j')
    ax.set_ylabel('ΔH (bits)')
    ax.set_title('C. Marginal information gain per step')
    ax.grid(alpha=0.2)
    # Annotate top steps
    for idx in top5_idx[:3]:
        ax.annotate(f'step {idx}', xy=(idx, delta_H[idx]),
                    xytext=(idx + 5, delta_H[idx]),
                    fontsize=7, arrowprops=dict(arrowstyle='->', color='gray'))

    # Panel 4: Summary
    ax = axes[1, 1]
    ax.axis("off")
    lines = [
        "Experiment 42 — Commitment point analysis",
        "",
        f"N = {small:,}   crossover = {crossover}",
        f"fast = {n_fast:,}   slow = {n_slow:,}",
        "",
        f"Base entropy H = {H_base:.4f} bits",
        f"Max accuracy = {max_acc:.4f}",
        f"Commitment point = step {commitment_step}",
        "",
        "Top informative steps:",
    ]
    for rank, idx in enumerate(top5_idx[:5]):
        lines.append(f"  #{rank+1}: step {idx}, ΔH = {delta_H[idx]:.5f}")
    lines += [
        "",
        f"H at step 10 = {cond_entropy[min(9, max_step-1)]:.4f}",
        f"H at step 50 = {cond_entropy[min(49, max_step-1)]:.4f}",
        f"Min H = {cond_entropy.min():.4f} at step {np.argmin(cond_entropy)}",
    ]
    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            fontsize=9, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.8))

    plt.suptitle("Experiment 42 — Commitment point analysis", fontsize=13)
    plt.tight_layout()
    savefig("42_commitment.png")

    results = {
        "H_base": H_base,
        "max_accuracy": max_acc,
        "commitment_step": commitment_step,
        "H_at_step_10": cond_entropy[min(9, max_step - 1)],
        "H_at_step_50": cond_entropy[min(49, max_step - 1)],
        "min_H": cond_entropy.min(),
        "min_H_step": int(np.argmin(cond_entropy)),
        "top_informative_steps": top5_idx.tolist(),
    }
    print("\n  Exp 42 complete.")
    return results


# ═════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)

    SMALL = 200_000
    CROSSOVER = 198

    t_total = time.time()
    results = exp42_commitment(SMALL, CROSSOVER)
    elapsed = time.time() - t_total

    print("\n" + "=" * 60)
    print(f"Experiment 42 complete in {elapsed:.0f}s.")
    print("Figures in ./figures/")
    print("=" * 60)
