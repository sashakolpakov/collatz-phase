# -*- coding: utf-8 -*-
"""
Experiment 44 — Coupled HMM Simulation

Tests whether enriching the Markov walk model with k-gram parity memory
(2^k hidden states) can recover bimodality and/or pair anti-correlation.

Part A: Single-walk bimodality sweep (k=1..5)
Part B: Coupled pair simulation with merge-time measurement (k=1..5)
Part C: Burst anti-covariance — early-window odd-count covariance vs merge distance
"""

import numpy as np
from numba import njit, prange
from scipy.optimize import curve_fit
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Parameters ────────────────────────────────────────────────────────────────

N_WALKS = 1_000_000
N_PAIRS = 500_000
N_UNIVERSE = 10_000_000
K_VALUES = [1, 2, 3, 4, 5]
MAX_STEPS = 5000
PARITY_LIMIT = 200_000
PARITY_MAX_L = 600
BURST_WINDOWS = np.array([10, 20, 50, 100], dtype=np.int32)

LOG2 = np.log(2.0)
LOG3 = np.log(3.0)


# ── Fitting primitives (from collatz_core.py) ────────────────────────────────

def lognormal(x, a, mu, s):
    x_safe = np.where(x <= 0, 1e-9, x)
    return (a / (x_safe * s)) * np.exp(-(np.log(x_safe) - mu) ** 2 / (2 * s ** 2))

def double_lognormal(x, a1, mu1, s1, a2, mu2, s2):
    return lognormal(x, a1, mu1, s1) + lognormal(x, a2, mu2, s2)


# ── BIC fitting (from phase5_structure.py) ────────────────────────────────────

def _bic44(y_obs, y_pred, k):
    rss = np.sum((y_obs - y_pred) ** 2)
    n = len(y_obs)
    if rss <= 0:
        return np.inf
    return n * np.log(rss / n) + k * np.log(n)


def _fit_and_bic44(bin_centers, hist_density):
    """Fit uni- and bi-lognormal with multiple restarts."""
    x, y = bin_centers, hist_density
    med = np.average(x, weights=np.maximum(y, 1e-12))
    log_med = np.log(max(med, 1))
    peak = np.max(y)

    best_uni, popt_uni = np.inf, None
    for p0 in [
        [peak * med * 0.5, log_med, 0.5],
        [1.5, 5.0, 0.5],
        [peak * med * 0.3, log_med, 0.3],
        [peak * med * 0.7, log_med, 0.8],
    ]:
        try:
            p, _ = curve_fit(lognormal, x, y, p0=p0, maxfev=10000,
                             bounds=([0, 0, 0.01], [np.inf, 20, 5]))
            b = _bic44(y, lognormal(x, *p), 3)
            if b < best_uni:
                best_uni, popt_uni = b, p
        except Exception:
            pass
    bic_uni = best_uni

    best_bi, popt_bi = np.inf, None
    for p0 in [
        [1.5, 4.7, 0.3, 1.0, 5.5, 0.4],
        [peak * med * 0.3, log_med - 0.3, 0.3,
         peak * med * 0.2, log_med + 0.3, 0.4],
        [peak * med * 0.4, log_med - 0.2, 0.2,
         peak * med * 0.15, log_med + 0.4, 0.5],
        [0.015, log_med - 0.25, 0.25,
         0.010, log_med + 0.25, 0.35],
        [peak * med * 0.5, log_med - 0.15, 0.15,
         peak * med * 0.1, log_med + 0.5, 0.6],
    ]:
        try:
            p, _ = curve_fit(double_lognormal, x, y, p0=p0, maxfev=10000,
                             bounds=([0, 0, 0.01, 0, 0, 0.01],
                                     [np.inf, 20, 5, np.inf, 20, 5]))
            if p[1] > p[4]:
                p = p[[3, 4, 5, 0, 1, 2]]
            b = _bic44(y, double_lognormal(x, *p), 6)
            if b < best_bi:
                best_bi, popt_bi = b, p
        except Exception:
            pass
    bic_bi = best_bi

    delta = bic_bi - bic_uni
    return bic_uni, bic_bi, delta, popt_uni, popt_bi


# ── Numba kernels (from phase4_dynamics.py) ───────────────────────────────────

@njit(parallel=True)
def _compute_parity_sequences(limit, max_L, parity_out, seq_lengths_out):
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


@njit
def _build_kgram_transition(parity, seq_lengths, k, limit):
    n_states = 1 << k
    trans = np.zeros((n_states, n_states), dtype=np.int64)
    mask = n_states - 1
    for i in range(limit):
        L = seq_lengths[i]
        if L < k + 1:
            continue
        state = 0
        for j in range(k):
            state = ((state << 1) | parity[i, j]) & mask
        for j in range(k, L):
            new_state = ((state << 1) | parity[i, j]) & mask
            trans[state, new_state] += 1
            state = new_state
    return trans


# ── Experiment-specific kernels ───────────────────────────────────────────────

@njit(parallel=True)
def _compute_initial_kgrams(ns, k):
    n_walks = len(ns)
    states = np.zeros(n_walks, dtype=np.int32)
    mask = (1 << k) - 1
    for i in prange(n_walks):
        n = ns[i]
        code = 0
        for j in range(k):
            if n <= 1:
                break
            bit = n & 1
            code = ((code << 1) | bit) & mask
            if bit:
                n = 3 * n + 1
            else:
                n = n >> 1
        states[i] = code
    return states


@njit(parallel=True)
def _walk44_kgram(heights, init_states, p_odd_table, k, log2, log3, max_steps):
    """Single-walk kernel for Part A."""
    n = len(heights)
    mask = (1 << k) - 1
    fpt = np.zeros(n, dtype=np.int32)
    for i in prange(n):
        h = heights[i]
        state = init_states[i]
        steps = 0
        while h > 0.0 and steps < max_steps:
            if np.random.random() < p_odd_table[state]:
                h += log3
                next_bit = 1
            else:
                h -= log2
                next_bit = 0
            state = ((state << 1) | next_bit) & mask
            steps += 1
        fpt[i] = steps
    return fpt


@njit
def _walk44_coupled(heights_a, heights_b, states_a, states_b,
                    p_odd_table, k, log2, log3, max_steps,
                    burst_windows):
    """Coupled-pair kernel with merge-time tracking and burst statistics.

    Merge = first step where both walks occupy the same hidden state.
    After merge, shared randomness so they co-evolve identically in state space
    (heights still differ by the gap at merge time).

    Also records cumulative odd-bit count at each burst window for both walks.
    """
    n = len(heights_a)
    n_bw = len(burst_windows)
    mask = (1 << k) - 1
    fpt_a = np.zeros(n, dtype=np.int32)
    fpt_b = np.zeros(n, dtype=np.int32)
    merge_step = np.full(n, -1, dtype=np.int32)
    # Burst: odd-count at each window for both walks
    burst_a = np.zeros((n, n_bw), dtype=np.int16)
    burst_b = np.zeros((n, n_bw), dtype=np.int16)

    for i in prange(n):
        ha = heights_a[i]
        hb = heights_b[i]
        sa = states_a[i]
        sb = states_b[i]
        merged = False
        mt = -1
        steps = 0
        done_a = ha <= 0.0
        done_b = hb <= 0.0
        odds_a = 0
        odds_b = 0
        bw_idx = 0  # next burst window to record

        while steps < max_steps and not (done_a and done_b):
            # Check merge condition: same hidden state, not yet merged
            if not merged and sa == sb:
                merged = True
                mt = steps

            if merged:
                # Shared coin after merge
                coin = np.random.random()
                p = p_odd_table[sa]
                if coin < p:
                    bit = 1
                else:
                    bit = 0

                if not done_a:
                    if bit:
                        ha += log3
                        odds_a += 1
                    else:
                        ha -= log2
                    sa = ((sa << 1) | bit) & mask
                    if ha <= 0.0:
                        done_a = True
                        fpt_a[i] = steps + 1

                if not done_b:
                    if bit:
                        hb += log3
                        odds_b += 1
                    else:
                        hb -= log2
                    sb = ((sb << 1) | bit) & mask
                    if hb <= 0.0:
                        done_b = True
                        fpt_b[i] = steps + 1
            else:
                # Independent coins before merge
                if not done_a:
                    if np.random.random() < p_odd_table[sa]:
                        ha += log3
                        bit_a = 1
                        odds_a += 1
                    else:
                        ha -= log2
                        bit_a = 0
                    sa = ((sa << 1) | bit_a) & mask
                    if ha <= 0.0:
                        done_a = True
                        fpt_a[i] = steps + 1

                if not done_b:
                    if np.random.random() < p_odd_table[sb]:
                        hb += log3
                        bit_b = 1
                        odds_b += 1
                    else:
                        hb -= log2
                        bit_b = 0
                    sb = ((sb << 1) | bit_b) & mask
                    if hb <= 0.0:
                        done_b = True
                        fpt_b[i] = steps + 1

            steps += 1

            # Record burst windows
            if bw_idx < n_bw and steps == burst_windows[bw_idx]:
                burst_a[i, bw_idx] = odds_a
                burst_b[i, bw_idx] = odds_b
                bw_idx += 1

        if not done_a:
            fpt_a[i] = max_steps
        if not done_b:
            fpt_b[i] = max_steps
        merge_step[i] = mt

        # Fill remaining burst windows
        while bw_idx < n_bw:
            burst_a[i, bw_idx] = odds_a
            burst_b[i, bw_idx] = odds_b
            bw_idx += 1

    return fpt_a, fpt_b, merge_step, burst_a, burst_b


# ── Build empirical p_odd table ──────────────────────────────────────────────

def build_p_odd_table(k, parity, seq_lengths, limit):
    """Build per-state P(next bit = 1 | current k-gram) from empirical data."""
    trans = _build_kgram_transition(parity, seq_lengths, k, limit)
    n_states = 1 << k
    p_odd = np.zeros(n_states, dtype=np.float64)
    for s in range(n_states):
        mask = (1 << k) - 1
        s_next_0 = ((s << 1) | 0) & mask
        s_next_1 = ((s << 1) | 1) & mask
        count_0 = trans[s, s_next_0]
        count_1 = trans[s, s_next_1]
        total = count_0 + count_1
        if total > 0:
            p_odd[s] = count_1 / total
        else:
            p_odd[s] = 0.5
    return p_odd


# ── Analysis helpers ─────────────────────────────────────────────────────────

def correlation_vs_merge(fpt_a, fpt_b, merge_step, n_bins=8):
    """Bin pairs by merge distance, compute Pearson r in each bin.
    Returns bin_centers, bin_rs, bin_counts."""
    valid = (merge_step >= 0) & (fpt_a > 0) & (fpt_a < MAX_STEPS) & \
            (fpt_b > 0) & (fpt_b < MAX_STEPS)
    mt = merge_step[valid].astype(np.float64)
    fa = fpt_a[valid].astype(np.float64)
    fb = fpt_b[valid].astype(np.float64)

    if len(mt) < 100:
        return np.array([]), np.array([]), np.array([])

    # Use quantile-based bins for even population
    edges = np.percentile(mt, np.linspace(0, 100, n_bins + 1))
    edges = np.unique(edges)
    n_actual = len(edges) - 1
    bin_centers = np.zeros(n_actual)
    bin_rs = np.zeros(n_actual)
    bin_counts = np.zeros(n_actual, dtype=int)

    for b in range(n_actual):
        lo, hi = edges[b], edges[b + 1]
        if b < n_actual - 1:
            mask = (mt >= lo) & (mt < hi)
        else:
            mask = (mt >= lo) & (mt <= hi)
        cnt = np.sum(mask)
        bin_counts[b] = cnt
        if cnt > 20:
            bin_centers[b] = np.mean(mt[mask])
            bin_rs[b], _ = pearsonr(fa[mask], fb[mask])
        else:
            bin_centers[b] = (lo + hi) / 2
            bin_rs[b] = np.nan

    return bin_centers, bin_rs, bin_counts


def burst_covariance_vs_merge(burst_a, burst_b, merge_step, fpt_a, fpt_b,
                              burst_windows, n_bins=6):
    """For each burst window J, bin by merge distance, compute Cov(odds_a, odds_b).
    Returns dict: J -> (bin_centers, bin_covs)."""
    valid = (merge_step >= 0) & (fpt_a > 0) & (fpt_a < MAX_STEPS) & \
            (fpt_b > 0) & (fpt_b < MAX_STEPS)
    mt = merge_step[valid].astype(np.float64)

    if len(mt) < 100:
        return {}

    edges = np.percentile(mt, np.linspace(0, 100, n_bins + 1))
    edges = np.unique(edges)
    n_actual = len(edges) - 1

    results = {}
    for j_idx, J in enumerate(burst_windows):
        ba = burst_a[valid, j_idx].astype(np.float64)
        bb = burst_b[valid, j_idx].astype(np.float64)
        centers = np.zeros(n_actual)
        covs = np.zeros(n_actual)
        for b in range(n_actual):
            lo, hi = edges[b], edges[b + 1]
            if b < n_actual - 1:
                mask = (mt >= lo) & (mt < hi)
            else:
                mask = (mt >= lo) & (mt <= hi)
            cnt = np.sum(mask)
            if cnt > 20:
                centers[b] = np.mean(mt[mask])
                covs[b] = np.cov(ba[mask], bb[mask])[0, 1]
            else:
                centers[b] = (lo + hi) / 2
                covs[b] = np.nan
        results[J] = (centers, covs)

    return results


# ── Main experiment ──────────────────────────────────────────────────────────

def run_exp44():
    print("\n" + "=" * 60)
    print("[Exp 44] Coupled HMM Simulation")
    print("=" * 60)

    # ── Step 1: Build parity sequences ──
    print(f"\nBuilding parity sequences from {PARITY_LIMIT:,} integers...")
    parity = np.zeros((PARITY_LIMIT, PARITY_MAX_L), dtype=np.uint8)
    seq_lengths = np.zeros(PARITY_LIMIT, dtype=np.int32)
    _compute_parity_sequences(PARITY_LIMIT, PARITY_MAX_L, parity, seq_lengths)
    print(f"  Done. Median seq length = {np.median(seq_lengths):.0f}")

    # ── Step 2: Build p_odd tables for each k ──
    p_odd_tables = {}
    for k in K_VALUES:
        p_odd = build_p_odd_table(k, parity, seq_lengths, PARITY_LIMIT)
        p_odd_tables[k] = p_odd
        n_states = 1 << k
        print(f"\n  k={k}: {n_states} states")
        for s in range(n_states):
            bits = format(s, f'0{k}b')
            print(f"    state {bits}: p_odd = {p_odd[s]:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # Part A: Single-walk bimodality sweep
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print("Part A: Single-walk bimodality sweep")
    print(f"{'─'*60}")

    rng = np.random.default_rng(44)
    sample_ns = rng.integers(1, N_UNIVERSE + 1, size=N_WALKS, dtype=np.int64)
    heights = np.log(sample_ns.astype(np.float64))

    results_a = {}  # k -> (delta_bic, popt_uni, popt_bi, valid, centers, hist)

    for k in K_VALUES:
        print(f"\n  k={k}: sampling {N_WALKS:,} walks...")
        init_states = _compute_initial_kgrams(sample_ns, k)
        fpt = _walk44_kgram(heights, init_states, p_odd_tables[k],
                            k, LOG2, LOG3, MAX_STEPS)
        valid = fpt[(fpt > 0) & (fpt < MAX_STEPS)]
        print(f"    Valid FPTs: {len(valid):,} / {N_WALKS:,}")
        print(f"    Mean={np.mean(valid):.1f}, Std={np.std(valid):.1f}")

        bins = np.linspace(1, np.percentile(valid, 99.5), 120)
        hist, edges = np.histogram(valid, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])

        bic_uni, bic_bi, delta, popt_uni, popt_bi = _fit_and_bic44(centers, hist)
        results_a[k] = (delta, popt_uni, popt_bi, valid, centers, hist)
        label = "BIMODAL" if delta < -10 else "unimodal"
        print(f"    ΔBIC = {delta:+.1f} → {label}")

    # ══════════════════════════════════════════════════════════════════════
    # Part B: Coupled pair simulation with merge-time
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print("Part B: Coupled pair simulation (merge-time)")
    print(f"{'─'*60}")

    pair_ns = rng.integers(2, N_UNIVERSE, size=N_PAIRS, dtype=np.int64)
    pair_ns_plus1 = pair_ns + 1
    heights_n = np.log(pair_ns.astype(np.float64))
    heights_n1 = np.log(pair_ns_plus1.astype(np.float64))

    bw = BURST_WINDOWS

    # k -> (r_all, p_val, merge_centers, merge_rs, merge_counts,
    #        burst_results, fpt_a, fpt_b, merge_step)
    results_b = {}

    for k in K_VALUES:
        print(f"\n  k={k}: running {N_PAIRS:,} coupled pairs...")
        states_n = _compute_initial_kgrams(pair_ns, k)
        states_n1 = _compute_initial_kgrams(pair_ns_plus1, k)

        fpt_a, fpt_b, merge_step, burst_a, burst_b = _walk44_coupled(
            heights_n, heights_n1, states_n, states_n1,
            p_odd_tables[k], k, LOG2, LOG3, MAX_STEPS, bw)

        # Overall correlation
        valid_mask = (fpt_a > 0) & (fpt_a < MAX_STEPS) & \
                     (fpt_b > 0) & (fpt_b < MAX_STEPS)
        fa = fpt_a[valid_mask].astype(np.float64)
        fb = fpt_b[valid_mask].astype(np.float64)
        print(f"    Valid pairs: {len(fa):,}")

        r_all, p_val = pearsonr(fa, fb)
        print(f"    Overall Pearson r = {r_all:.4f} (p = {p_val:.2e})")

        # Merge statistics
        merged_mask = merge_step >= 0
        n_merged = np.sum(merged_mask & valid_mask)
        n_never = np.sum(~merged_mask & valid_mask)
        print(f"    Merged: {n_merged:,} / Never merged: {n_never:,}")
        if n_merged > 0:
            mt_valid = merge_step[merged_mask & valid_mask]
            print(f"    Merge time: median={np.median(mt_valid):.0f}, "
                  f"mean={np.mean(mt_valid):.1f}, max={np.max(mt_valid)}")

        # Correlation vs merge distance (Exp 26 analog)
        mc, mr, mcnt = correlation_vs_merge(fpt_a, fpt_b, merge_step, n_bins=8)
        print(f"    Corr vs merge-distance ({len(mc)} bins):")
        for i in range(len(mc)):
            if not np.isnan(mr[i]):
                print(f"      merge~{mc[i]:.0f}: r={mr[i]:+.4f} (n={mcnt[i]})")

        # Burst anti-covariance (Part C)
        burst_res = burst_covariance_vs_merge(
            burst_a, burst_b, merge_step, fpt_a, fpt_b, bw, n_bins=6)

        results_b[k] = (r_all, p_val, mc, mr, mcnt, burst_res,
                        fpt_a, fpt_b, merge_step)

    # ══════════════════════════════════════════════════════════════════════
    # Part C: Burst anti-covariance summary
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print("Part C: Burst anti-covariance (early-window odd-count)")
    print(f"{'─'*60}")

    for k in K_VALUES:
        burst_res = results_b[k][5]
        if not burst_res:
            print(f"  k={k}: no data")
            continue
        print(f"\n  k={k}:")
        for J in BURST_WINDOWS:
            if J not in burst_res:
                continue
            centers, covs = burst_res[J]
            valid_covs = covs[~np.isnan(covs)]
            if len(valid_covs) == 0:
                continue
            print(f"    J={J:3d}: Cov range [{np.min(valid_covs):+.4f}, "
                  f"{np.max(valid_covs):+.4f}], "
                  f"early={covs[0]:+.4f}, late={covs[-1]:+.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # Summary tables
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    print("\nPart A — ΔBIC by k:")
    print(f"  {'k':>3}  {'ΔBIC':>8}  {'Verdict':>10}")
    for k in K_VALUES:
        delta = results_a[k][0]
        v = "BIMODAL" if delta < -10 else "unimodal"
        print(f"  {k:>3}  {delta:>+8.1f}  {v:>10}")

    print("\nPart B — Pair correlations by k:")
    print(f"  {'k':>3}  {'r_all':>8}  {'r_early':>8}  {'r_late':>8}")
    for k in K_VALUES:
        r_all = results_b[k][0]
        mr = results_b[k][3]
        r_early = mr[0] if len(mr) > 0 and not np.isnan(mr[0]) else np.nan
        r_late = mr[-1] if len(mr) > 0 and not np.isnan(mr[-1]) else np.nan
        print(f"  {k:>3}  {r_all:>+8.4f}  {r_early:>+8.4f}  {r_late:>+8.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # Figure: 44_coupled_hmm.png (4×3)
    # ══════════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(4, 3, figsize=(16, 18))
    fig.suptitle("Exp 44 — Coupled HMM: k-gram Memory Walk", fontsize=14, y=0.98)

    # ── Row 0: FPT histograms for k=1,2,3 ──
    for col, k in enumerate([1, 2, 3]):
        ax = axes[0, col]
        delta, popt_uni, popt_bi, valid, centers, hist = results_a[k]
        ax.bar(centers, hist, width=centers[1]-centers[0], alpha=0.5,
               color='steelblue', label='FPT histogram')
        xf = np.linspace(centers[0], centers[-1], 300)
        if popt_uni is not None:
            ax.plot(xf, lognormal(xf, *popt_uni), 'r-', lw=1.5, label='Uni-LN')
        if popt_bi is not None:
            ax.plot(xf, double_lognormal(xf, *popt_bi), 'g--', lw=1.5, label='Bi-LN')
        bimod = "BIMODAL" if delta < -10 else "unimodal"
        ax.set_title(f"k={k}  ΔBIC={delta:+.1f} ({bimod})", fontsize=10)
        ax.set_xlabel("FPT (steps)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)

    # ── Row 1: FPT histograms k=4,5 + ΔBIC vs k ──
    for col, k in enumerate([4, 5]):
        ax = axes[1, col]
        delta, popt_uni, popt_bi, valid, centers, hist = results_a[k]
        ax.bar(centers, hist, width=centers[1]-centers[0], alpha=0.5,
               color='steelblue', label='FPT histogram')
        xf = np.linspace(centers[0], centers[-1], 300)
        if popt_uni is not None:
            ax.plot(xf, lognormal(xf, *popt_uni), 'r-', lw=1.5, label='Uni-LN')
        if popt_bi is not None:
            ax.plot(xf, double_lognormal(xf, *popt_bi), 'g--', lw=1.5, label='Bi-LN')
        bimod = "BIMODAL" if delta < -10 else "unimodal"
        ax.set_title(f"k={k}  ΔBIC={delta:+.1f} ({bimod})", fontsize=10)
        ax.set_xlabel("FPT (steps)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)

    ax = axes[1, 2]
    deltas = [results_a[k][0] for k in K_VALUES]
    ax.plot(K_VALUES, deltas, 'bo-', lw=2, markersize=8)
    ax.axhline(-10, color='red', ls='--', lw=1, label='Bimodal threshold')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("k (memory depth)")
    ax.set_ylabel("ΔBIC (bi − uni)")
    ax.set_title("ΔBIC vs k", fontsize=10)
    ax.legend(fontsize=8)
    ax.set_xticks(K_VALUES)

    # ── Row 2: Merge-time analysis ──

    # (2,0): r vs k bar chart
    ax = axes[2, 0]
    rs = [results_b[k][0] for k in K_VALUES]
    colors = ['steelblue' if r >= 0 else 'salmon' for r in rs]
    ax.bar(K_VALUES, rs, color=colors, edgecolor='black', width=0.6)
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("k (memory depth)")
    ax.set_ylabel("Pearson r(FPT_n, FPT_{n+1})")
    ax.set_title("Overall pair correlation vs k", fontsize=10)
    ax.set_xticks(K_VALUES)

    # (2,1): Correlation vs merge-distance (Exp 26 analog) for best k
    ax = axes[2, 1]
    best_k = max(K_VALUES, key=lambda k: len(results_b[k][3]))
    mc, mr, mcnt = results_b[best_k][2:5]
    valid_pts = ~np.isnan(mr)
    if np.any(valid_pts):
        ax.plot(mc[valid_pts], mr[valid_pts], 'ko-', lw=2, markersize=6)
        ax.fill_between(mc[valid_pts], mr[valid_pts], 0,
                        where=mr[valid_pts] < 0, alpha=0.2, color='salmon')
        ax.fill_between(mc[valid_pts], mr[valid_pts], 0,
                        where=mr[valid_pts] >= 0, alpha=0.2, color='steelblue')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("Merge distance (steps)")
    ax.set_ylabel("Pearson r")
    ax.set_title(f"r vs merge distance (k={best_k})", fontsize=10)

    # (2,2): Correlation vs merge-distance overlay for all k
    ax = axes[2, 2]
    cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(K_VALUES)))
    for idx, k in enumerate(K_VALUES):
        mc, mr, _ = results_b[k][2:5]
        valid_pts = ~np.isnan(mr)
        if np.any(valid_pts):
            ax.plot(mc[valid_pts], mr[valid_pts], 'o-', color=cmap[idx],
                    lw=1.5, markersize=4, label=f'k={k}')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("Merge distance (steps)")
    ax.set_ylabel("Pearson r")
    ax.set_title("r vs merge distance (all k)", fontsize=10)
    ax.legend(fontsize=7)

    # ── Row 3: Burst anti-covariance + summary ──

    # (3,0): Burst Cov vs merge distance for best k, multiple J
    ax = axes[3, 0]
    burst_res = results_b[best_k][5]
    colors_j = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for j_idx, J in enumerate(BURST_WINDOWS):
        if J not in burst_res:
            continue
        centers, covs = burst_res[J]
        valid_pts = ~np.isnan(covs)
        if np.any(valid_pts):
            ax.plot(centers[valid_pts], covs[valid_pts], 'o-',
                    color=colors_j[j_idx], lw=1.5, markersize=4,
                    label=f'J={J}')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("Merge distance (steps)")
    ax.set_ylabel("Cov(odds_a, odds_b)")
    ax.set_title(f"Burst anti-covariance (k={best_k})", fontsize=10)
    ax.legend(fontsize=7)

    # (3,1): Burst Cov at J=50 for all k
    ax = axes[3, 1]
    J_focus = 50
    for idx, k in enumerate(K_VALUES):
        br = results_b[k][5]
        if J_focus not in br:
            continue
        centers, covs = br[J_focus]
        valid_pts = ~np.isnan(covs)
        if np.any(valid_pts):
            ax.plot(centers[valid_pts], covs[valid_pts], 'o-',
                    color=cmap[idx], lw=1.5, markersize=4, label=f'k={k}')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("Merge distance (steps)")
    ax.set_ylabel(f"Cov(odds_a, odds_b) at J={J_focus}")
    ax.set_title(f"Burst Cov J={J_focus} (all k)", fontsize=10)
    ax.legend(fontsize=7)

    # (3,2): Summary table
    ax = axes[3, 2]
    ax.axis('off')
    table_data = []
    for k in K_VALUES:
        delta = results_a[k][0]
        r_all = results_b[k][0]
        mr = results_b[k][3]
        r_early = mr[0] if len(mr) > 0 and not np.isnan(mr[0]) else np.nan
        r_late = mr[-1] if len(mr) > 0 and not np.isnan(mr[-1]) else np.nan
        bimodal = "Yes" if delta < -10 else "No"
        table_data.append([str(k), f"{delta:+.1f}", bimodal,
                           f"{r_all:+.4f}", f"{r_early:+.3f}",
                           f"{r_late:+.3f}"])
    table = ax.table(
        cellText=table_data,
        colLabels=['k', 'ΔBIC', 'Bimod?', 'r(all)', 'r(early)', 'r(late)'],
        loc='center',
        cellLoc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)
    ax.set_title("Summary", fontsize=10, pad=20)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = "figures/44_coupled_hmm.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nFigure saved → {out_path}")


if __name__ == "__main__":
    run_exp44()
