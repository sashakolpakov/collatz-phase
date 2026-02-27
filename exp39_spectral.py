#!/usr/bin/env python3
"""
Experiment 39 — Spectral analysis of parity sequences.

Hypothesis: oscillatory structure in parity sequences — a "Collatz demon"
whose phase determines fast vs slow stopping — visible in the Fourier domain.
"""

import os, sys, warnings, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit, prange
from scipy.stats import pointbiserialr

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
    """Dense (limit × max_L) uint8 parity array. parity_out[i, j] = 1 if
    the j-th iterate of integer (i+1) is odd. seq_lengths_out[i] = actual
    number of steps before reaching 1."""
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
# Experiment 39
# ═════════════════════════════════════════════════════════════════════════

def exp39_spectral_analysis(h, parity, seq_lengths, small, crossover=198):
    """
    Experiment 39 — Spectral analysis of parity sequences.

    Part A: Power spectra of fast vs slow parity sequences (FFT).
    Part B: Autocorrelation of the drift process.
    Part C: Phase of dominant spectral component vs stopping time.
    """
    print("\n" + "=" * 60)
    print("[Exp 39] Spectral analysis of parity sequences")
    print("=" * 60)

    lengths = seq_lengths[:small].astype(float)
    fast_mask = lengths < crossover
    slow_mask = lengths >= crossover
    n_fast = fast_mask.sum()
    n_slow = slow_mask.sum()
    print(f"  Crossover = {crossover}: fast = {n_fast:,}, slow = {n_slow:,}")

    # ── Part A: Power spectra ──────────────────────────────────

    print("\n  Part A: Power spectra of fast vs slow")
    print("  " + "-" * 50)

    # We'll compute spectra on a common length grid.
    # Use the median sequence length as the FFT length for averaging.
    max_len_for_fft = int(np.median(lengths[lengths > 0]))
    print(f"  FFT length (median seq length): {max_len_for_fft}")

    def mean_power_spectrum(mask, max_len):
        """Average |FFT|^2 over all sequences in mask, each truncated/padded to its own length."""
        indices = np.where(mask)[0]
        # We accumulate on a grid up to max_len//2+1 frequencies
        n_freqs = max_len // 2 + 1
        accum = np.zeros(n_freqs)
        count = 0
        for idx in indices:
            L = int(seq_lengths[idx])
            if L < 4:
                continue
            seq = parity[idx, :L].astype(np.float64)
            # Remove mean to focus on oscillatory content
            seq = seq - seq.mean()
            ft = np.fft.rfft(seq, n=L)
            ps = np.abs(ft) ** 2 / L
            # Interpolate onto common frequency grid [0, 0.5] in normalized freq
            freqs_orig = np.linspace(0, 0.5, len(ps))
            freqs_target = np.linspace(0, 0.5, n_freqs)
            ps_interp = np.interp(freqs_target, freqs_orig, ps)
            accum += ps_interp
            count += 1
        if count > 0:
            accum /= count
        return accum, count

    n_freqs = max_len_for_fft // 2 + 1
    freqs = np.linspace(0, 0.5, n_freqs)

    ps_fast, cnt_fast = mean_power_spectrum(fast_mask, max_len_for_fft)
    ps_slow, cnt_slow = mean_power_spectrum(slow_mask, max_len_for_fft)
    print(f"  Averaged {cnt_fast} fast, {cnt_slow} slow spectra")

    # Spectral ratio
    eps = np.percentile(ps_fast[ps_fast > 0], 1) if (ps_fast > 0).any() else 1e-10
    spectral_ratio = ps_slow / np.maximum(ps_fast, eps)

    # Find demon frequency (max |difference|, excluding DC)
    diff = np.abs(ps_slow - ps_fast)
    diff[0] = 0  # exclude DC
    f_star_idx = np.argmax(diff)
    f_star = freqs[f_star_idx]
    print(f"  Demon frequency f* = {f_star:.4f} (index {f_star_idx})")
    print(f"  Spectral ratio at f*: {spectral_ratio[f_star_idx]:.3f}")

    # ── Part B: Autocorrelation of drift ──────────────────────

    print("\n  Part B: Autocorrelation of drift process")
    print("  " + "-" * 50)

    log3 = np.log(3)
    log2 = np.log(2)
    max_lag = 50

    def mean_autocorrelation(mask, max_lag):
        """Compute mean ACF of drift process Δlog for sequences in mask."""
        indices = np.where(mask)[0]
        acf_accum = np.zeros(max_lag + 1)
        count = 0
        for idx in indices:
            L = int(seq_lengths[idx])
            if L < max_lag + 2:
                continue
            par = parity[idx, :L].astype(np.float64)
            # drift per step
            drift = par * (log3 + log2) - log2
            drift = drift - drift.mean()
            var = np.dot(drift, drift)
            if var < 1e-15:
                continue
            for lag in range(max_lag + 1):
                acf_accum[lag] += np.dot(drift[:L - lag], drift[lag:L]) / var
            count += 1
        if count > 0:
            acf_accum /= count
        return acf_accum, count

    acf_fast, acf_cnt_fast = mean_autocorrelation(fast_mask, max_lag)
    acf_slow, acf_cnt_slow = mean_autocorrelation(slow_mask, max_lag)
    print(f"  ACF computed for {acf_cnt_fast} fast, {acf_cnt_slow} slow sequences")

    # Markov prediction: |λ₂|^k with λ₂ ≈ 0.56
    lam2 = 0.56
    lags = np.arange(max_lag + 1)
    acf_markov = lam2 ** lags

    # Check excess: ratio of empirical to Markov at lag 10, 20
    for lag_check in [5, 10, 20]:
        markov_val = lam2 ** lag_check
        print(f"  Lag {lag_check:2d}: fast ACF={acf_fast[lag_check]:.4f}, "
              f"slow ACF={acf_slow[lag_check]:.4f}, Markov={markov_val:.4f}")

    # ── Part C: Phase at f* vs stopping time ──────────────────

    print("\n  Part C: Phase at f* vs stopping time")
    print("  " + "-" * 50)

    # Extract phase at f* for each integer
    phases = np.full(small, np.nan)
    for i in range(small):
        L = int(seq_lengths[i])
        if L < 4:
            continue
        seq = parity[i, :L].astype(np.float64)
        seq = seq - seq.mean()
        ft = np.fft.rfft(seq, n=L)
        # Frequency index closest to f* in this sequence's FFT
        freq_resolution = 0.5 / (len(ft) - 1) if len(ft) > 1 else 1.0
        k_star = int(round(f_star / freq_resolution))
        k_star = min(k_star, len(ft) - 1)
        phases[i] = np.angle(ft[k_star])

    valid = ~np.isnan(phases)
    phases_valid = phases[valid]
    lengths_valid = lengths[valid]
    fast_label_valid = fast_mask[valid].astype(float)

    # Point-biserial correlation: phase vs fast/slow
    rpb, pval_rpb = pointbiserialr(fast_label_valid, phases_valid)
    print(f"  Point-biserial r(phase, fast/slow) = {rpb:.4f}, p = {pval_rpb:.2e}")

    # Bin by phase
    n_bins = 8
    bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_means = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)
    bin_idx = np.digitize(phases_valid, bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    for b in range(n_bins):
        in_bin = bin_idx == b
        bin_counts[b] = in_bin.sum()
        if in_bin.sum() > 0:
            bin_means[b] = lengths_valid[in_bin].mean()

    phase_range = bin_means.max() - bin_means.min()
    print(f"  Phase-binned mean stopping time range: {phase_range:.1f} steps")
    for b in range(n_bins):
        print(f"    bin {b} (φ={bin_centers[b]:+.2f}): "
              f"mean t = {bin_means[b]:.1f}, n = {int(bin_counts[b]):,}")

    # Circular-linear correlation (Mardia)
    sin_phi = np.sin(phases_valid)
    cos_phi = np.cos(phases_valid)
    r_sin = np.corrcoef(sin_phi, lengths_valid)[0, 1]
    r_cos = np.corrcoef(cos_phi, lengths_valid)[0, 1]
    r_sc = np.corrcoef(sin_phi, cos_phi)[0, 1]
    r_circ_lin = np.sqrt((r_sin**2 + r_cos**2 - 2*r_sin*r_cos*r_sc) /
                         (1 - r_sc**2 + 1e-15))
    print(f"  Circular-linear correlation: {r_circ_lin:.4f}")

    # ── Figure ─────────────────────────────────────────────────

    print("\n  Generating figure...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Panel 1: Mean power spectra
    ax = axes[0, 0]
    ax.semilogy(freqs[1:], ps_fast[1:], 'b-', alpha=0.7, lw=0.8, label=f'Fast (n={cnt_fast:,})')
    ax.semilogy(freqs[1:], ps_slow[1:], 'r-', alpha=0.7, lw=0.8, label=f'Slow (n={cnt_slow:,})')
    ax.axvline(f_star, color='green', ls='--', alpha=0.5, label=f'f* = {f_star:.3f}')
    # Highlight divergent region
    ax.fill_between(freqs[1:], ps_fast[1:], ps_slow[1:], alpha=0.15, color='purple')
    ax.set_xlabel('Normalized frequency')
    ax.set_ylabel('Mean power spectral density')
    ax.set_title('A. Mean power spectra: fast vs slow')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 2: Spectral ratio
    ax = axes[0, 1]
    ax.plot(freqs[1:], spectral_ratio[1:], 'k-', lw=0.8)
    ax.axhline(1.0, color='gray', ls=':', alpha=0.5)
    ax.axvline(f_star, color='green', ls='--', alpha=0.5, label=f'f* = {f_star:.3f}')
    ax.set_xlabel('Normalized frequency')
    ax.set_ylabel('Spectral ratio (slow / fast)')
    ax.set_title('B. Spectral ratio with demon frequency f*')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 3: Autocorrelation
    ax = axes[1, 0]
    ax.plot(lags, acf_fast, 'b-o', ms=3, lw=1, label='Fast (empirical)')
    ax.plot(lags, acf_slow, 'r-o', ms=3, lw=1, label='Slow (empirical)')
    ax.plot(lags, acf_markov, 'k--', lw=1.5, label=f'Markov λ₂^k (λ₂={lam2})')
    ax.set_xlabel('Lag k')
    ax.set_ylabel('Autocorrelation')
    ax.set_title('C. Drift ACF: empirical vs Markov prediction')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    ax.set_xlim(0, max_lag)

    # Panel 4: Phase at f* vs stopping time
    ax = axes[1, 1]
    # Use hexbin for density
    valid_finite = np.isfinite(phases_valid) & np.isfinite(lengths_valid)
    hb = ax.hexbin(phases_valid[valid_finite], lengths_valid[valid_finite],
                   gridsize=40, cmap='inferno', mincnt=1)
    plt.colorbar(hb, ax=ax, label='Count')
    # Overlay binned means
    ax.plot(bin_centers, bin_means, 'c-o', ms=5, lw=2, label='Binned mean')
    ax.set_xlabel(f'Phase φ at f* = {f_star:.3f}')
    ax.set_ylabel('Stopping time')
    ax.set_title(f'D. Phase vs stopping time (r_pb={rpb:.3f})')
    ax.legend(fontsize=8)

    plt.suptitle("Experiment 39 — Spectral analysis of parity sequences", fontsize=13)
    plt.tight_layout()
    savefig("39_spectral.png")

    results = {
        "f_star": f_star,
        "f_star_idx": f_star_idx,
        "spectral_ratio_at_fstar": spectral_ratio[f_star_idx],
        "rpb_phase_fastlow": rpb,
        "rpb_pval": pval_rpb,
        "phase_range": phase_range,
        "circular_linear_r": r_circ_lin,
        "acf_fast_lag10": acf_fast[10],
        "acf_slow_lag10": acf_slow[10],
        "acf_markov_lag10": lam2 ** 10,
    }
    print("\n  Exp 39 complete.")
    return results


# ═════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)

    SMALL = 200_000
    MAX_L = 600
    CROSSOVER = 198

    print("=" * 60)
    print(f"Computing parity sequences (N = {SMALL:,}) ...")
    print("=" * 60)

    t0 = time.time()
    # We need a CollatzHistogram just for consistency, but the main data
    # is the parity sequences computed separately for SMALL integers.
    h = CollatzHistogram(SMALL).compute()

    parity = np.zeros((SMALL, MAX_L), dtype=np.uint8)
    seq_lengths = np.zeros(SMALL, dtype=np.int32)
    _compute_parity_sequences(SMALL, MAX_L, parity, seq_lengths)
    print(f"  Parity sequences computed in {time.time() - t0:.1f}s")

    t_total = time.time()
    results = exp39_spectral_analysis(h, parity, seq_lengths, SMALL, CROSSOVER)
    elapsed = time.time() - t_total

    print("\n" + "=" * 60)
    print(f"Experiment 39 complete in {elapsed:.0f}s.")
    print("Figures in ./figures/")
    print("=" * 60)
