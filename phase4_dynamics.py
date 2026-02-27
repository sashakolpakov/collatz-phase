#!/usr/bin/env python3
"""
Phase 4 — Symbolic Dynamics: parity-sequence analysis of Collatz orbits.

Experiments 27–35:
  27  Parity transition structure — conditional entropy and memory depth
  28  Block frequencies and forbidden words — k-gram statistics vs null
  29  Symbolic divergence of neighbors — parity agreement by merge regime
  30  Symbolic features vs stopping time — proxy or independent information?
  31  Transfer matrix on k-gram states — de Bruijn eigenspectrum and mixing
  32  Markov random-walk model — first-order theory vs empirical distribution
  33  Second-order Markov correction — k=2 chain, initial k-grams, and bimodality
  34  Collatz tree topology and non-ergodicity — residue-class partitioning
  35  Explaining bimodality — significance tests and conditional bands
"""

import os, sys, warnings, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit, prange
from scipy.stats import entropy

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


# ═════════════════════════════════════════════════════════════════════════
# Helper functions — parity sequence computation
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


@njit
def _compute_pair_divergence(parity, seq_lengths, n1_idx, n2_idx, max_L):
    """For a pair of integers, compute step-by-step parity agreement and
    cumulative Hamming distance."""
    L = min(seq_lengths[n1_idx], seq_lengths[n2_idx])
    L = min(L, max_L)
    agree = np.zeros(L, dtype=np.int32)
    hamming = np.zeros(L, dtype=np.int32)
    cum = 0
    for j in range(L):
        if parity[n1_idx, j] == parity[n2_idx, j]:
            agree[j] = 1
        else:
            cum += 1
        hamming[j] = cum
    return agree, hamming, L


@njit
def _count_kgrams(parity_row, seq_len, k):
    """Count k-grams in a single parity sequence using bit-shift encoding.
    Returns array of counts indexed by k-gram code (0 to 2^k - 1)."""
    n_grams = 1 << k
    counts = np.zeros(n_grams, dtype=np.int64)
    if seq_len < k:
        return counts
    code = 0
    mask = n_grams - 1
    # Initialize first k-1 bits
    for j in range(k - 1):
        code = ((code << 1) | parity_row[j]) & mask
    # Slide
    for j in range(k - 1, seq_len):
        code = ((code << 1) | parity_row[j]) & mask
        counts[code] += 1
    return counts


@njit
def _count_kgrams_all(parity, seq_lengths, k, limit):
    """Aggregate k-gram counts across all sequences."""
    n_grams = 1 << k
    total = np.zeros(n_grams, dtype=np.int64)
    for i in range(limit):
        c = _count_kgrams(parity[i], seq_lengths[i], k)
        for g in range(n_grams):
            total[g] += c[g]
    return total


@njit
def _build_kgram_transition(parity, seq_lengths, k, limit):
    """Empirical de Bruijn transition matrix for k-gram states.
    State = k-bit code. trans[s, s'] = count of s -> s' transitions."""
    n_states = 1 << k
    trans = np.zeros((n_states, n_states), dtype=np.int64)
    mask = n_states - 1
    for i in range(limit):
        L = seq_lengths[i]
        if L < k + 1:
            continue
        # Initial state
        state = 0
        for j in range(k):
            state = ((state << 1) | parity[i, j]) & mask
        # Transitions
        for j in range(k, L):
            new_state = ((state << 1) | parity[i, j]) & mask
            trans[state, new_state] += 1
            state = new_state
    return trans


@njit
def _lz_complexity_numba(seq, length):
    """Lempel-Ziv complexity of a binary sequence."""
    if length == 0:
        return 0
    c = 1
    l = 1
    k = 1
    k_max = 1
    i = 0
    while i + k <= length:
        # Check if seq[i+1..i+k] occurs in seq[0..i+l-1]
        if i + k >= length:
            break
        # Simple: extend current phrase
        found = False
        # Search for seq[i..i+k-1] in seq[0..i-1]
        if k <= i:
            for start in range(i):
                match = True
                for j in range(k):
                    if start + j >= i or seq[start + j] != seq[i + j]:
                        match = False
                        break
                if match:
                    found = True
                    break
        if found:
            k += 1
        else:
            c += 1
            i += k
            k = 1
    return c


# ═════════════════════════════════════════════════════════════════════════
# Experiment 27 — Parity Transition Structure
# ═════════════════════════════════════════════════════════════════════════

def exp27_parity_transitions(parity, seq_lengths, clf, lengths, limit):
    """
    Conditional entropy H(sigma_{t+1} | sigma_{t-k:t}) for memory depth k=0..8.
    Prediction accuracy vs k. Fast vs slow entropy rate comparison.
    """
    print("\n" + "=" * 60)
    print("[Exp 27] Parity transition structure")
    print("=" * 60)

    max_k = 8

    # Compute conditional entropy and accuracy for each k
    entropies = []
    accuracies = []
    for k in range(max_k + 1):
        if k == 0:
            # H(sigma_{t+1}) = entropy of global odd fraction
            total_bits = 0
            total_odd = 0
            for i in range(limit):
                L = seq_lengths[i]
                for j in range(L):
                    total_bits += 1
                    total_odd += parity[i, j]
            p_odd = total_odd / max(total_bits, 1)
            h = -p_odd * np.log2(max(p_odd, 1e-15)) - (1 - p_odd) * np.log2(max(1 - p_odd, 1e-15))
            acc = max(p_odd, 1 - p_odd)
            entropies.append(h)
            accuracies.append(acc)
            print(f"  k={k}: H={h:.4f} bits, accuracy={acc:.4f}, p(odd)={p_odd:.4f}")
        else:
            # Build transition counts: context -> {0, 1}
            trans = _build_kgram_transition(parity, seq_lengths, k, limit)
            # Each row sums to count of transitions from that state
            row_sums = trans.sum(axis=1)
            total_trans = row_sums.sum()
            # Conditional entropy = sum over states s of P(s) * H(next | s)
            h_cond = 0.0
            correct = 0
            for s in range(trans.shape[0]):
                n_s = row_sums[s]
                if n_s == 0:
                    continue
                p_s = n_s / total_trans
                # Next bit: trans[s] has two possible successors
                # s -> (s<<1|0) & mask and s -> (s<<1|1) & mask
                p0 = trans[s].sum()  # total from state s
                # Actually trans already counts all transitions from s
                # We need P(0|s) and P(1|s)
                # The successor states are (s<<1) & mask | 0 and (s<<1) & mask | 1
                mask = (1 << k) - 1
                s0 = ((s << 1) | 0) & mask
                s1 = ((s << 1) | 1) & mask
                c0 = trans[s, s0]
                c1 = trans[s, s1]
                total_s = c0 + c1
                if total_s == 0:
                    continue
                p_s = total_s / total_trans
                p_0 = c0 / total_s
                p_1 = c1 / total_s
                h_s = 0.0
                if p_0 > 0:
                    h_s -= p_0 * np.log2(p_0)
                if p_1 > 0:
                    h_s -= p_1 * np.log2(p_1)
                h_cond += p_s * h_s
                correct += max(c0, c1)
            acc = correct / max(total_trans, 1)
            entropies.append(h_cond)
            accuracies.append(acc)
            print(f"  k={k}: H(next|context)={h_cond:.4f} bits, accuracy={acc:.4f}")

    # Fast vs slow entropy rate (k=3)
    # Use crossover split (not ternary, which yields 0 slow at high confidence)
    p_fast_arr, _ = safe_posterior(clf, lengths[:limit])
    fast_mask = p_fast_arr > 0.5
    slow_mask = ~fast_mask

    def _entropy_rate_group(mask, k_val=3):
        trans = _build_kgram_transition(parity, seq_lengths, k_val,
                                        min(limit, parity.shape[0]))
        # Recompute for subset
        n_states = 1 << k_val
        sub_trans = np.zeros((n_states, n_states), dtype=np.int64)
        state_mask = n_states - 1
        indices = np.where(mask)[0]
        for idx in indices:
            if idx >= limit:
                continue
            L = seq_lengths[idx]
            if L < k_val + 1:
                continue
            state = 0
            for j in range(k_val):
                state = ((state << 1) | int(parity[idx, j])) & state_mask
            for j in range(k_val, L):
                new_state = ((state << 1) | int(parity[idx, j])) & state_mask
                sub_trans[state, new_state] += 1
                state = new_state
        row_sums = sub_trans.sum(axis=1)
        total = row_sums.sum()
        h = 0.0
        for s in range(n_states):
            s0 = ((s << 1) | 0) & state_mask
            s1 = ((s << 1) | 1) & state_mask
            c0 = sub_trans[s, s0]
            c1 = sub_trans[s, s1]
            ts = c0 + c1
            if ts == 0:
                continue
            p_s = ts / max(total, 1)
            p0 = c0 / ts
            p1 = c1 / ts
            h_s = 0.0
            if p0 > 0:
                h_s -= p0 * np.log2(p0)
            if p1 > 0:
                h_s -= p1 * np.log2(p1)
            h += p_s * h_s
        return h

    h_fast = _entropy_rate_group(fast_mask)
    h_slow = _entropy_rate_group(slow_mask)
    print(f"  Entropy rate (k=3): fast={h_fast:.4f}, slow={h_slow:.4f}")

    # Transition heatmaps for k=1 and k=2
    trans_k1 = _build_kgram_transition(parity, seq_lengths, 1, limit)
    trans_k2 = _build_kgram_transition(parity, seq_lengths, 2, limit)

    # Normalize to probabilities
    def _normalize_trans(t):
        rs = t.sum(axis=1, keepdims=True).astype(float)
        rs[rs == 0] = 1
        return t.astype(float) / rs

    p_k1 = _normalize_trans(trans_k1)
    p_k2 = _normalize_trans(trans_k2)

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # Panel 1: Conditional entropy vs k
    ax = axes[0, 0]
    ax.plot(range(max_k + 1), entropies, "o-", color="steelblue", lw=2, ms=7)
    ax.set_xlabel("Memory depth k")
    ax.set_ylabel("H(next bit | k-bit context)")
    ax.set_title("Conditional entropy vs memory depth")
    ax.set_xticks(range(max_k + 1))
    ax.grid(alpha=0.2)

    # Panel 2: Prediction accuracy vs k
    ax = axes[0, 1]
    ax.plot(range(max_k + 1), accuracies, "s-", color="darkorange", lw=2, ms=7)
    ax.set_xlabel("Memory depth k")
    ax.set_ylabel("Prediction accuracy")
    ax.set_title("Next-bit prediction accuracy vs memory depth")
    ax.set_xticks(range(max_k + 1))
    ax.set_ylim(0.5, 1.0)
    ax.grid(alpha=0.2)

    # Panel 3: Transition heatmaps k=1 and k=2
    ax = axes[1, 0]
    # k=2 heatmap (4x4)
    im = ax.imshow(p_k2, cmap="YlOrRd", vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["00", "01", "10", "11"], fontsize=9)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["00", "01", "10", "11"], fontsize=9)
    ax.set_xlabel("Next state")
    ax.set_ylabel("Current state")
    ax.set_title("k=2 transition probabilities")
    for r in range(4):
        for c in range(4):
            ax.text(c, r, f"{p_k2[r, c]:.2f}", ha="center", va="center",
                    fontsize=9, color="black" if p_k2[r, c] < 0.6 else "white")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Panel 4: Fast vs slow entropy rate bar chart
    ax = axes[1, 1]
    k_vals = [1, 2, 3, 4, 5]
    h_fast_list = []
    h_slow_list = []
    for kv in k_vals:
        hf = _entropy_rate_group(fast_mask, kv)
        hs = _entropy_rate_group(slow_mask, kv)
        h_fast_list.append(hf)
        h_slow_list.append(hs)

    x_pos = np.arange(len(k_vals))
    w = 0.35
    ax.bar(x_pos - w / 2, h_fast_list, w, color="#4477AA", label="Fast mode", alpha=0.8)
    ax.bar(x_pos + w / 2, h_slow_list, w, color="#CC6677", label="Slow mode", alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"k={kv}" for kv in k_vals])
    ax.set_ylabel("Entropy rate (bits)")
    ax.set_title("Entropy rate: fast vs slow mode")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, axis="y")

    plt.suptitle("Experiment 27 — Parity transition structure: memory and prediction",
                 fontsize=13)
    plt.tight_layout()
    savefig("27_parity_transitions.png")

    return entropies, accuracies


# ═════════════════════════════════════════════════════════════════════════
# Experiment 28 — Block Frequencies and Forbidden Words
# ═════════════════════════════════════════════════════════════════════════

def exp28_block_frequencies(parity, seq_lengths, clf, lengths, limit):
    """
    Count all k-grams (k=2..8), compare against i.i.d. null,
    separate fast vs slow, compute enrichment/depletion.
    """
    print("\n" + "=" * 60)
    print("[Exp 28] Block frequencies and forbidden words")
    print("=" * 60)

    # Global odd fraction for null model
    total_bits = 0
    total_odd = 0
    for i in range(limit):
        total_bits += seq_lengths[i]
        for j in range(seq_lengths[i]):
            total_odd += parity[i, j]
    p_odd = total_odd / max(total_bits, 1)
    print(f"  Global odd fraction: {p_odd:.4f}")

    # k-gram frequencies for multiple k
    k_range = range(2, 9)
    all_kgram_data = {}
    for k in k_range:
        counts = _count_kgrams_all(parity, seq_lengths, k, limit)
        total = counts.sum()
        freqs = counts / max(total, 1)

        # Null model: i.i.d. Bernoulli(p_odd)
        n_grams = 1 << k
        null_freqs = np.zeros(n_grams)
        for g in range(n_grams):
            p = 1.0
            for bit in range(k):
                if (g >> (k - 1 - bit)) & 1:
                    p *= p_odd
                else:
                    p *= (1 - p_odd)
            null_freqs[g] = p

        all_kgram_data[k] = {"counts": counts, "freqs": freqs, "null": null_freqs}
        # Top enriched / depleted
        ratio = np.log2(freqs / np.maximum(null_freqs, 1e-15))
        top_enrich = np.argsort(ratio)[-3:][::-1]
        top_deplete = np.argsort(ratio)[:3]
        print(f"  k={k}: top enriched = {[format(g, f'0{k}b') for g in top_enrich]}, "
              f"top depleted = {[format(g, f'0{k}b') for g in top_deplete]}")

    # Fast vs slow k-gram frequencies (k=4)
    crossover = clf.crossover if clf.crossover else 200
    fast_mask = np.where(lengths[:limit] < crossover)[0]
    slow_mask = np.where(lengths[:limit] >= crossover)[0]

    k_compare = 4
    n_g = 1 << k_compare

    def _kgram_subset(indices, k):
        n_grams = 1 << k
        total = np.zeros(n_grams, dtype=np.int64)
        for idx in indices:
            if idx >= limit:
                continue
            c = _count_kgrams(parity[idx], seq_lengths[idx], k)
            for g in range(n_grams):
                total[g] += c[g]
        s = total.sum()
        return total / max(s, 1)

    fast_freqs = _kgram_subset(fast_mask, k_compare)
    slow_freqs = _kgram_subset(slow_mask, k_compare)

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Panel 1: Sorted k-gram frequencies vs null (k=6)
    ax = axes[0, 0]
    k_show = 6
    d = all_kgram_data[k_show]
    sort_idx = np.argsort(d["freqs"])[::-1]
    ax.semilogy(d["freqs"][sort_idx], "o-", color="steelblue", ms=2, lw=1,
                label=f"Empirical (k={k_show})")
    ax.semilogy(d["null"][sort_idx], "s--", color="darkorange", ms=2, lw=1,
                label=f"i.i.d. null (p={p_odd:.3f})")
    ax.set_xlabel(f"k-gram rank (sorted by frequency)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"k={k_show}-gram frequencies: empirical vs i.i.d. null")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # Panel 2: de Bruijn heatmap (k=4)
    ax = axes[0, 1]
    trans_k4 = _build_kgram_transition(parity, seq_lengths, k_compare, limit)
    rs = trans_k4.sum(axis=1, keepdims=True).astype(float)
    rs[rs == 0] = 1
    p_k4 = trans_k4.astype(float) / rs
    im = ax.imshow(p_k4, cmap="viridis", aspect="equal")
    ax.set_xlabel("Next state")
    ax.set_ylabel("Current state")
    ax.set_title(f"k={k_compare} de Bruijn transition matrix")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Panel 3: Fast vs slow scatter (k=4)
    ax = axes[1, 0]
    ax.scatter(fast_freqs, slow_freqs, s=20, color="purple", alpha=0.7, edgecolors="none")
    lims = [0, max(fast_freqs.max(), slow_freqs.max()) * 1.1]
    ax.plot(lims, lims, "k--", lw=0.8, alpha=0.5)
    for g in range(n_g):
        if abs(fast_freqs[g] - slow_freqs[g]) > 0.01:
            ax.annotate(format(g, f"0{k_compare}b"),
                        (fast_freqs[g], slow_freqs[g]), fontsize=6)
    ax.set_xlabel(f"Fast-mode {k_compare}-gram frequency")
    ax.set_ylabel(f"Slow-mode {k_compare}-gram frequency")
    ax.set_title(f"Fast vs slow k={k_compare}-gram frequencies")
    ax.grid(alpha=0.2)

    # Panel 4: Enrichment/depletion bar chart (k=4)
    ax = axes[1, 1]
    d4 = all_kgram_data[k_compare]
    log_ratio = np.log2(d4["freqs"] / np.maximum(d4["null"], 1e-15))
    sort_idx4 = np.argsort(log_ratio)
    labels = [format(g, f"0{k_compare}b") for g in sort_idx4]
    colors = ["#CC6677" if lr < 0 else "#4477AA" for lr in log_ratio[sort_idx4]]
    ax.barh(range(n_g), log_ratio[sort_idx4], color=colors, alpha=0.8)
    ax.set_yticks(range(n_g))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("log₂(empirical / null)")
    ax.set_title(f"k={k_compare}-gram enrichment vs i.i.d. null")
    ax.axvline(0, color="black", lw=0.5)
    ax.grid(alpha=0.2, axis="x")

    plt.suptitle("Experiment 28 — Block frequencies and forbidden words",
                 fontsize=13)
    plt.tight_layout()
    savefig("28_block_frequencies.png")

    return all_kgram_data


# ═════════════════════════════════════════════════════════════════════════
# Experiment 29 — Symbolic Divergence of Neighbors
# ═════════════════════════════════════════════════════════════════════════

def exp29_symbolic_divergence(parity, seq_lengths, clf, lengths, limit):
    """
    For consecutive pairs (n, n+1), compute step-by-step parity agreement
    conditioned on merge-distance regime.
    """
    print("\n" + "=" * 60)
    print("[Exp 29] Symbolic divergence of neighbors")
    print("=" * 60)

    N_PAIRS = min(50_000, limit - 1)
    max_L = parity.shape[1]

    # Compute merge distances (reuse approach from Exp 26)
    print("  Computing merge distances ...")
    merge_dists = np.zeros(N_PAIRS, dtype=np.int32)

    def _collatz_trajectory(n, max_steps=500):
        traj = [n]
        x = n
        for _ in range(max_steps):
            if x <= 1:
                break
            if x & 1:
                x = 3 * x + 1
            else:
                x >>= 1
            traj.append(x)
        return traj

    for idx in range(N_PAIRS):
        n1 = idx + 1
        n2 = idx + 2
        t1 = _collatz_trajectory(n1)
        t2 = _collatz_trajectory(n2)
        set1 = {}
        set2 = {}
        ml = max(len(t1), len(t2))
        merge_step = ml
        for step in range(ml):
            if step < len(t1):
                v1 = t1[step]
                if v1 in set2:
                    merge_step = max(step, set2[v1])
                    break
                set1[v1] = step
            if step < len(t2):
                v2 = t2[step]
                if v2 in set1:
                    merge_step = max(set1[v2], step)
                    break
                set2[v2] = step
        merge_dists[idx] = merge_step

    # Define regimes
    early_mask = merge_dists < 28
    inter_mask = (merge_dists >= 28) & (merge_dists <= 115)
    late_mask = merge_dists > 115

    regime_names = ["Early (<28)", "Intermediate (28-115)", "Late (>115)"]
    regime_masks = [early_mask, inter_mask, late_mask]

    print(f"  Regime counts: early={early_mask.sum()}, inter={inter_mask.sum()}, late={late_mask.sum()}")

    # Compute mean parity agreement and cumulative Hamming per regime
    max_compare_L = 300
    regime_agreement = []
    regime_hamming = []

    for ri, (rname, rmask) in enumerate(zip(regime_names, regime_masks)):
        indices = np.where(rmask)[0]
        if len(indices) == 0:
            regime_agreement.append(np.zeros(max_compare_L))
            regime_hamming.append(np.zeros(max_compare_L))
            continue
        n_sample = min(len(indices), 5000)
        rng = np.random.default_rng(42 + ri)
        sample_idx = rng.choice(indices, n_sample, replace=False)

        agree_sum = np.zeros(max_compare_L, dtype=np.float64)
        hamming_sum = np.zeros(max_compare_L, dtype=np.float64)
        agree_count = np.zeros(max_compare_L, dtype=np.float64)

        for idx in sample_idx:
            n1_idx = idx
            n2_idx = idx + 1
            if n2_idx >= limit:
                continue
            a, h, L = _compute_pair_divergence(parity, seq_lengths, n1_idx, n2_idx, max_compare_L)
            for j in range(L):
                agree_sum[j] += a[j]
                hamming_sum[j] += h[j]
                agree_count[j] += 1

        agree_count[agree_count == 0] = 1
        regime_agreement.append(agree_sum / agree_count)
        regime_hamming.append(hamming_sum / agree_count)

        # Print summary statistics
        ra = regime_agreement[-1]
        rh = regime_hamming[-1]
        for step_report in [25, 50, 100]:
            if agree_count[step_report] > 0:
                print(f"    {rname}: step {step_report}: agreement={ra[step_report]:.3f}, "
                      f"Hamming={rh[step_report]:.1f} (random={step_report * 0.5:.0f})")

    # Posteriors for scatter
    p_fast, _ = safe_posterior(clf, lengths[:N_PAIRS + 1])
    p_n = p_fast[:N_PAIRS]
    p_n1 = p_fast[1:N_PAIRS + 1]
    corr_sign = (p_n - 0.5) * (p_n1 - 0.5)

    # Per-pair cumulative Hamming at step 100
    pair_hamming_100 = np.zeros(N_PAIRS)
    for idx in range(N_PAIRS):
        n2_idx = idx + 1
        if n2_idx >= limit:
            continue
        _, h_arr, L = _compute_pair_divergence(parity, seq_lengths, idx, n2_idx, 101)
        if L > 100:
            pair_hamming_100[idx] = h_arr[100]
        elif L > 0:
            pair_hamming_100[idx] = h_arr[L - 1]

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    regime_colors = ["steelblue", "darkorange", "green"]

    # Panel 1: Mean parity agreement vs step per regime
    ax = axes[0, 0]
    for ri, (rname, ra) in enumerate(zip(regime_names, regime_agreement)):
        ax.plot(ra[:200], color=regime_colors[ri], lw=1.5, alpha=0.8, label=rname)
    ax.axhline(0.5, color="gray", ls=":", lw=0.8, label="Random baseline")
    ax.set_xlabel("Step")
    ax.set_ylabel("Mean parity agreement")
    ax.set_title("Parity agreement by merge-distance regime")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 2: Cumulative Hamming distance per regime
    ax = axes[0, 1]
    for ri, (rname, rh) in enumerate(zip(regime_names, regime_hamming)):
        ax.plot(rh[:200], color=regime_colors[ri], lw=1.5, alpha=0.8, label=rname)
    # Random baseline: step * 0.5
    ax.plot(np.arange(200) * 0.5, "k--", lw=0.8, alpha=0.5, label="Random (d/2)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Cumulative Hamming distance")
    ax.set_title("Cumulative parity divergence by regime")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 3: Agreement fraction distribution at step 50 per regime
    ax = axes[1, 0]
    step_check = 50
    for ri, (rname, rmask) in enumerate(zip(regime_names, regime_masks)):
        indices = np.where(rmask)[0]
        if len(indices) == 0:
            continue
        n_sample = min(len(indices), 5000)
        rng = np.random.default_rng(100 + ri)
        sample_idx = rng.choice(indices, n_sample, replace=False)
        agree_fracs = []
        for idx in sample_idx:
            n2_idx = idx + 1
            if n2_idx >= limit:
                continue
            a, _, L = _compute_pair_divergence(parity, seq_lengths, idx, n2_idx, step_check + 1)
            use_L = min(L, step_check + 1)
            if use_L > 0:
                agree_fracs.append(a[:use_L].sum() / use_L)
        if agree_fracs:
            ax.hist(agree_fracs, bins=30, color=regime_colors[ri], alpha=0.5,
                    density=True, label=rname, histtype="stepfilled")
    ax.set_xlabel(f"Agreement fraction (first {step_check} steps)")
    ax.set_ylabel("Density")
    ax.set_title(f"Parity agreement distribution at step {step_check}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 4: Scatter merge distance vs Hamming colored by correlation sign
    ax = axes[1, 1]
    rng = np.random.default_rng(42)
    n_show = min(15000, N_PAIRS)
    show_idx = rng.choice(N_PAIRS, n_show, replace=False)
    colors = np.where(corr_sign[show_idx] > 0, "#4477AA", "#CC6677")
    ax.scatter(merge_dists[show_idx], pair_hamming_100[show_idx],
               s=2, c=colors, alpha=0.3)
    ax.set_xlabel("Merge distance (steps)")
    ax.set_ylabel("Hamming distance at step 100")
    ax.set_title("Merge distance vs symbolic divergence\n(blue=concordant, red=discordant)")
    ax.grid(alpha=0.2)

    plt.suptitle("Experiment 29 — Symbolic divergence of neighbors by merge regime",
                 fontsize=13)
    plt.tight_layout()
    savefig("29_symbolic_divergence.png")

    return regime_agreement, regime_hamming


# ═════════════════════════════════════════════════════════════════════════
# Experiment 30 — Parity-Sequence Entropy and Mode Separation
# ═════════════════════════════════════════════════════════════════════════

def exp30_entropy_modes(parity, seq_lengths, clf, lengths, limit):
    """
    Per-integer symbolic features: are they independent of stopping time,
    or just proxies? Measure odd fraction, LZ complexity, block entropy,
    then test residual variation within constant-t slices.
    """
    print("\n" + "=" * 60)
    print("[Exp 30] Parity-sequence entropy and mode separation")
    print("=" * 60)

    # Compute per-integer features
    print("  Computing per-integer symbolic features ...")
    n_use = min(limit, 100_000)  # subsample for speed

    odd_fracs = np.zeros(n_use)
    block_entropies = np.zeros(n_use)  # k=3 block entropy rate
    lz_complexities = np.zeros(n_use)

    k_block = 3

    for i in range(n_use):
        L = seq_lengths[i]
        if L == 0:
            continue
        # Odd fraction
        odd_count = 0
        for j in range(L):
            odd_count += parity[i, j]
        odd_fracs[i] = odd_count / L

        # Block entropy (k=3)
        counts = _count_kgrams(parity[i], L, k_block)
        total_c = counts.sum()
        if total_c > 0:
            probs = counts.astype(np.float64) / total_c
            probs = probs[probs > 0]
            block_entropies[i] = -np.sum(probs * np.log2(probs)) / k_block

        # LZ complexity (normalized by log2(L))
        lz = _lz_complexity_numba(parity[i], L)
        if L > 1:
            lz_complexities[i] = lz / (np.log2(L) + 1e-10)
        else:
            lz_complexities[i] = 0

    st = lengths[:n_use].astype(float)

    # --- Key question: how much of odd fraction is explained by stopping time? ---
    # Bin by stopping time and measure within-bin variation
    st_bins = np.arange(20, 350, 10)
    bin_means_of = []
    bin_stds_of = []
    bin_means_lz = []
    bin_stds_lz = []
    bin_centers = []
    bin_counts = []
    for i in range(len(st_bins) - 1):
        mask = (st >= st_bins[i]) & (st < st_bins[i + 1])
        cnt = mask.sum()
        if cnt < 20:
            continue
        bin_centers.append((st_bins[i] + st_bins[i + 1]) / 2)
        bin_counts.append(cnt)
        bin_means_of.append(odd_fracs[mask].mean())
        bin_stds_of.append(odd_fracs[mask].std())
        bin_means_lz.append(lz_complexities[mask].mean())
        bin_stds_lz.append(lz_complexities[mask].std())

    bin_centers = np.array(bin_centers)
    bin_means_of = np.array(bin_means_of)
    bin_stds_of = np.array(bin_stds_of)
    bin_means_lz = np.array(bin_means_lz)
    bin_stds_lz = np.array(bin_stds_lz)

    # Correlation between stopping time and odd fraction
    valid = st > 0
    r_of_st = np.corrcoef(st[valid], odd_fracs[valid])[0, 1]
    r_lz_st = np.corrcoef(st[valid], lz_complexities[valid])[0, 1]
    r_be_st = np.corrcoef(st[valid], block_entropies[valid])[0, 1]

    # Within-bin coefficient of variation (residual after removing t-dependence)
    mean_cv_of = np.mean(bin_stds_of / np.maximum(bin_means_of, 1e-10))
    mean_cv_lz = np.mean(bin_stds_lz / np.maximum(bin_means_lz, 1e-10))

    print(f"  Correlation with stopping time:")
    print(f"    odd fraction:   r = {r_of_st:.4f}")
    print(f"    LZ complexity:  r = {r_lz_st:.4f}")
    print(f"    block entropy:  r = {r_be_st:.4f}")
    print(f"  Mean within-bin CV: odd fraction = {mean_cv_of:.4f}, LZ = {mean_cv_lz:.4f}")
    print(f"  Overall: odd fraction = {odd_fracs[valid].mean():.4f} +/- {odd_fracs[valid].std():.4f}")
    print(f"  Overall: LZ complexity = {lz_complexities[valid].mean():.4f} +/- {lz_complexities[valid].std():.4f}")
    print(f"  Overall: block entropy = {block_entropies[valid].mean():.4f} +/- {block_entropies[valid].std():.4f}")

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Panel 1: Stopping time vs odd fraction — the tight relationship
    ax = axes[0, 0]
    rng = np.random.default_rng(42)
    n_show = min(20000, n_use)
    show_idx = rng.choice(n_use, n_show, replace=False)
    ax.scatter(st[show_idx], odd_fracs[show_idx], s=1, c="steelblue", alpha=0.15)
    ax.plot(bin_centers, bin_means_of, "r-", lw=2, label="Bin mean")
    ax.fill_between(bin_centers, bin_means_of - bin_stds_of, bin_means_of + bin_stds_of,
                     color="red", alpha=0.15, label="±1 std within bin")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Odd-step fraction")
    ax.set_title(f"Odd fraction vs stopping time (r = {r_of_st:.3f})\nTight relationship — not an independent feature")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # Panel 2: Stopping time vs LZ complexity
    ax = axes[0, 1]
    ax.scatter(st[show_idx], lz_complexities[show_idx], s=1, c="darkorange", alpha=0.15)
    ax.plot(bin_centers, bin_means_lz, "r-", lw=2, label="Bin mean")
    ax.fill_between(bin_centers, bin_means_lz - bin_stds_lz, bin_means_lz + bin_stds_lz,
                     color="red", alpha=0.15, label="±1 std within bin")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Normalized LZ complexity")
    ax.set_title(f"LZ complexity vs stopping time (r = {r_lz_st:.3f})\nLonger orbits are more complex")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # Panel 3: Within-bin standard deviation (residual variation)
    ax = axes[1, 0]
    ax.plot(bin_centers, bin_stds_of, "o-", color="steelblue", ms=4, lw=1.5,
            label=f"Odd fraction (mean CV={mean_cv_of:.3f})")
    ax2 = ax.twinx()
    ax2.plot(bin_centers, bin_stds_lz, "s-", color="darkorange", ms=4, lw=1.5,
             label=f"LZ complexity (mean CV={mean_cv_lz:.3f})")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Within-bin std (odd fraction)", color="steelblue")
    ax2.set_ylabel("Within-bin std (LZ complexity)", color="darkorange")
    ax.set_title("Residual variation within constant-t slices")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 4: Summary text
    ax = axes[1, 1]
    ax.axis("off")
    txt = "Symbolic features vs stopping time\n" + "=" * 42 + "\n\n"
    txt += f"{'Feature':20s} {'r(t)':>8s} {'mean CV':>10s}\n"
    txt += "-" * 42 + "\n"
    txt += f"{'Odd fraction':20s} {r_of_st:>8.4f} {mean_cv_of:>10.4f}\n"
    txt += f"{'LZ complexity':20s} {r_lz_st:>8.4f} {mean_cv_lz:>10.4f}\n"
    txt += f"{'Block entropy (k=3)':20s} {r_be_st:>8.4f} {'--':>10s}\n"
    txt += "\n"
    txt += "Interpretation:\n\n"
    txt += "Odd fraction is almost entirely determined\n"
    txt += "by stopping time (very tight band). It is\n"
    txt += "a proxy for t, not an independent feature.\n\n"
    txt += "LZ complexity grows with t (longer sequences\n"
    txt += "are more complex) but has wider residual\n"
    txt += "variation — some genuine within-t diversity.\n\n"
    txt += "Block entropy (k=3) is nearly constant\n"
    txt += "across all stopping times — it measures\n"
    txt += "local transition structure, which is\n"
    txt += "universal across the Collatz map.\n"
    ax.text(0.02, 0.5, txt, fontsize=9, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 30 — Symbolic features: proxies for stopping time or independent information?",
                 fontsize=13)
    plt.tight_layout()
    savefig("30_entropy_modes.png")

    return odd_fracs, block_entropies, lz_complexities


# ═════════════════════════════════════════════════════════════════════════
# Experiment 31 — Transfer Matrix on k-gram States
# ═════════════════════════════════════════════════════════════════════════

def exp31_kgram_spectrum(parity, seq_lengths, clf, lengths, limit):
    """
    Build empirical de Bruijn transition matrix for k=3..6.
    Eigenspectrum analysis: look for oscillation periods, mixing time.
    """
    print("\n" + "=" * 60)
    print("[Exp 31] Transfer matrix on k-gram states")
    print("=" * 60)

    k_values = [3, 4, 5, 6]
    spectra = {}

    for k in k_values:
        print(f"\n  Building transition matrix for k={k} ...")
        trans = _build_kgram_transition(parity, seq_lengths, k, limit)
        n_states = 1 << k

        # Normalize to stochastic matrix
        row_sums = trans.sum(axis=1).astype(float)
        row_sums[row_sums == 0] = 1
        P = trans.astype(float) / row_sums[:, None]

        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eig(P)
        # Sort by modulus
        sort_idx = np.argsort(-np.abs(eigenvalues))
        eigenvalues = eigenvalues[sort_idx]

        moduli = np.abs(eigenvalues)
        phases = np.angle(eigenvalues)
        periods = np.where(np.abs(phases) > 1e-6, 2 * np.pi / np.abs(phases), np.inf)

        print(f"    Top 5 eigenvalue moduli: {moduli[:5]}")
        print(f"    Non-trivial periods: {[f'{p:.1f}' for p in periods[1:6] if p < 1000]}")

        spectra[k] = {
            "eigenvalues": eigenvalues, "moduli": moduli,
            "phases": phases, "periods": periods, "P": P,
        }

    # Spectral autocorrelation prediction vs empirical
    # Use k=4 matrix
    k_pred = 4
    P_pred = spectra[k_pred]["P"]
    evals = spectra[k_pred]["eigenvalues"]
    evecs = np.linalg.eig(P_pred)[1]

    # Stationary distribution
    row_sums_pred = _build_kgram_transition(parity, seq_lengths, k_pred, limit).sum(axis=1).astype(float)
    pi_stat = row_sums_pred / max(row_sums_pred.sum(), 1)

    # Empirical autocorrelation of parity sequence
    max_lag = 200
    n_sample_ac = min(5000, limit)
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(limit, n_sample_ac, replace=False)

    empirical_ac = np.zeros(max_lag)
    ac_count = np.zeros(max_lag)

    for idx in sample_indices:
        L = seq_lengths[idx]
        if L < max_lag + 1:
            continue
        seq = parity[idx, :L].astype(float)
        mean_s = seq.mean()
        var_s = seq.var()
        if var_s < 1e-12:
            continue
        for lag in range(max_lag):
            if lag >= L:
                break
            c = ((seq[:L - lag] - mean_s) * (seq[lag:L] - mean_s)).mean() / var_s
            empirical_ac[lag] += c
            ac_count[lag] += 1

    ac_count[ac_count == 0] = 1
    empirical_ac /= ac_count

    # Spectral prediction: C(d) = sum |c_i|^2 * lambda_i^d (real part)
    spectral_ac = np.zeros(max_lag)
    for d in range(max_lag):
        c = 0.0
        for i in range(1, len(evals)):  # skip eigenvalue 1
            c += np.real(evals[i] ** d) * (np.abs(evals[i]) ** 2)
        spectral_ac[d] = c
    # Normalize
    if abs(spectral_ac[0]) > 1e-12:
        spectral_ac /= spectral_ac[0]

    # Mixing time: ||P^d - pi||_TV vs d
    max_mix_d = 150
    mixing_data = {}
    for k in k_values:
        P_k = spectra[k]["P"]
        n_s = P_k.shape[0]
        pi_k = _build_kgram_transition(parity, seq_lengths, k, limit).sum(axis=1).astype(float)
        pi_k_total = pi_k.sum()
        if pi_k_total > 0:
            pi_k /= pi_k_total
        tv_distances = []
        Pd = np.eye(n_s)
        for d in range(max_mix_d):
            # TV distance: max over starting states of 0.5 * ||P^d[s,:] - pi||_1
            max_tv = 0.0
            for s in range(n_s):
                tv = 0.5 * np.sum(np.abs(Pd[s, :] - pi_k))
                max_tv = max(max_tv, tv)
            tv_distances.append(max_tv)
            Pd = Pd @ P_k
        mixing_data[k] = tv_distances

    # --- Plot ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Panel 1: Eigenvalue spectrum in complex plane (k=4,5,6)
    ax = axes[0, 0]
    for k in [4, 5, 6]:
        ev = spectra[k]["eigenvalues"]
        ax.scatter(np.real(ev), np.imag(ev), s=30, alpha=0.7, label=f"k={k}")
    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(np.cos(theta), np.sin(theta), "k--", lw=0.5, alpha=0.3)
    ax.set_xlabel("Re(λ)")
    ax.set_ylabel("Im(λ)")
    ax.set_title("Eigenvalue spectrum in complex plane")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 2: Sorted moduli for multiple k
    ax = axes[0, 1]
    for k in k_values:
        m = spectra[k]["moduli"]
        ax.plot(range(len(m)), m, "o-", ms=4, lw=1.5, label=f"k={k}")
    ax.set_xlabel("Eigenvalue rank")
    ax.set_ylabel("|λ|")
    ax.set_title("Sorted eigenvalue moduli")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 3: Phase vs modulus with period annotations
    ax = axes[0, 2]
    for k in [4, 5, 6]:
        ev = spectra[k]["eigenvalues"]
        mod = np.abs(ev)
        phase = np.angle(ev)
        period = np.where(np.abs(phase) > 1e-6, 2 * np.pi / np.abs(phase), np.inf)
        ax.scatter(mod, np.abs(phase), s=30, alpha=0.7, label=f"k={k}")
        # Annotate eigenvalues with periods near 115
        for i in range(len(period)):
            if 50 < period[i] < 300 and mod[i] > 0.3:
                ax.annotate(f"T={period[i]:.0f}", (mod[i], abs(phase[i])),
                            fontsize=6, alpha=0.7)
    ax.set_xlabel("|λ|")
    ax.set_ylabel("|phase| (radians)")
    ax.set_title("Modulus vs phase (period annotations)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 4: Spectral prediction vs empirical autocorrelation
    ax = axes[1, 0]
    lags = np.arange(max_lag)
    ax.plot(lags, empirical_ac, color="steelblue", lw=1.5, label="Empirical")
    ax.plot(lags, spectral_ac, color="darkorange", lw=1.5, ls="--", label=f"Spectral (k={k_pred})")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("Lag (steps)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Parity autocorrelation: empirical vs spectral prediction")
    ax.legend(fontsize=9)
    ax.set_xlim(0, max_lag)
    ax.grid(alpha=0.2)

    # Panel 5: Mixing time curves
    ax = axes[1, 1]
    for k in k_values:
        ax.plot(range(max_mix_d), mixing_data[k], lw=1.5, label=f"k={k}")
    ax.axhline(0.01, color="red", ls=":", lw=0.8, label="TV=0.01 threshold")
    ax.set_xlabel("Steps d")
    ax.set_ylabel("Total variation distance")
    ax.set_title("Mixing time: ||P^d − π||_TV")
    ax.legend(fontsize=8)
    ax.set_yscale("log")
    ax.grid(alpha=0.2)

    # Panel 6: Summary table
    ax = axes[1, 2]
    ax.axis("off")
    txt = "k-gram Transition Matrix Summary\n" + "=" * 40 + "\n\n"
    txt += f"{'k':>3s} {'States':>7s} {'|λ₂|':>8s} {'|λ₃|':>8s} {'Mix(TV<.01)':>12s}\n"
    txt += "-" * 42 + "\n"
    for k in k_values:
        m = spectra[k]["moduli"]
        lam2 = m[1] if len(m) > 1 else 0
        lam3 = m[2] if len(m) > 2 else 0
        # Mixing time at TV < 0.01
        tvd = mixing_data[k]
        mix_step = max_mix_d
        for d, tv in enumerate(tvd):
            if tv < 0.01:
                mix_step = d
                break
        mix_str = f"{mix_step}" if mix_step < max_mix_d else f">{max_mix_d}"
        txt += f"{k:>3d} {1 << k:>7d} {lam2:>8.4f} {lam3:>8.4f} {mix_str:>12s}\n"
    txt += "\n"
    # Note about periods near 115
    txt += "Eigenvalues with period near 115:\n"
    for k in [5, 6]:
        ev = spectra[k]["eigenvalues"]
        for i, e in enumerate(ev):
            phase = abs(np.angle(e))
            if phase > 1e-6:
                period = 2 * np.pi / phase
                if 80 < period < 150 and abs(e) > 0.3:
                    txt += f"  k={k}: λ={e:.3f}, |λ|={abs(e):.3f}, T={period:.1f}\n"
    ax.text(0.02, 0.5, txt, fontsize=9, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 31 — Transfer matrix on k-gram states: de Bruijn eigenspectrum",
                 fontsize=13)
    plt.tight_layout()
    savefig("31_kgram_spectrum.png")

    return spectra, mixing_data


# ═════════════════════════════════════════════════════════════════════════
# Experiment 32 — Markov Random-Walk Model vs Empirical Stopping Times
# ═════════════════════════════════════════════════════════════════════════

def exp32_markov_model(parity, seq_lengths, h, limit):
    """
    First-order Markov model of parity dynamics → predicted stopping-time
    distribution.  Compare to empirical. Measure the residual: where does
    the model fail?  Is that where bimodality lives?

    Theory:
    - The forbidden 1→1 transition (odd step always produces even) gives
      a first-order Markov chain with 3 free parameters.
    - Each step changes log(n) by +log(3) (odd) or -log(2) (even).
    - Stopping time = first-passage time of this random walk to reach 0.
    - We simulate the Markov walk and compare the resulting distribution
      to the empirical one.
    """
    print("\n" + "=" * 60)
    print("[Exp 32] Markov random-walk model vs empirical stopping times")
    print("=" * 60)

    # --- Step 1: Measure the empirical transition matrix (k=1) ---
    trans_k1 = _build_kgram_transition(parity, seq_lengths, 1, limit)
    # States: 0 (even), 1 (odd)
    # trans_k1[from, to]
    rs = trans_k1.sum(axis=1).astype(float)
    rs[rs == 0] = 1
    P_emp = trans_k1.astype(float) / rs[:, None]

    p00 = P_emp[0, 0]  # even → even
    p01 = P_emp[0, 1]  # even → odd
    p10 = P_emp[1, 0]  # odd → even (should be ~1.0)
    p11 = P_emp[1, 1]  # odd → odd  (should be ~0.0, forbidden)

    print(f"  Empirical k=1 transition matrix:")
    print(f"    P(even→even) = {p00:.6f}")
    print(f"    P(even→odd)  = {p01:.6f}")
    print(f"    P(odd→even)  = {p10:.6f}  (expected ~1.0, forced by 3n+1)")
    print(f"    P(odd→odd)   = {p11:.6f}  (expected ~0.0, forbidden)")

    # Global odd fraction
    total_bits = int(seq_lengths.sum())
    total_odd = 0
    for i in range(limit):
        for j in range(seq_lengths[i]):
            total_odd += parity[i, j]
    p_odd = total_odd / max(total_bits, 1)

    # Stationary distribution of the Markov chain
    # pi_1 = p01 / (p01 + p10), pi_0 = p10 / (p01 + p10)
    pi_odd = p01 / (p01 + p10)
    pi_even = p10 / (p01 + p10)
    print(f"  Stationary distribution: pi(odd)={pi_odd:.4f}, pi(even)={pi_even:.4f}")
    print(f"  Empirical p(odd) = {p_odd:.4f}")

    # --- Step 2: Analytical predictions via reduced chain ---
    #
    # The forbidden 1→1 transition means every odd step is immediately
    # followed by an even step. So the process decomposes into "moves"
    # between even states:
    #   Move A: even→even  (prob p00, 1 step,  Δlog = -log2)
    #   Move B: even→odd→even (prob p01, 2 steps, Δlog = log3 - log2 = log(3/2))
    #
    # The reduced chain operates on moves, not steps.

    log2 = np.log(2)
    log3 = np.log(3)
    log32 = np.log(1.5)  # log(3/2)

    # Per-move statistics
    drift_move = p00 * (-log2) + p01 * log32
    var_move = p00 * log2**2 + p01 * log32**2 - drift_move**2
    steps_per_move = p00 * 1 + p01 * 2  # E[steps per move]
    var_steps_move = p00 * (1 - steps_per_move)**2 + p01 * (2 - steps_per_move)**2

    # Per-step drift (for E[T] calculation — same as naive, just derived differently)
    drift = drift_move / steps_per_move
    mu = abs(drift)

    print(f"\n  Reduced-chain parameters (moves between even states):")
    print(f"    Move A (even→even):     prob={p00:.4f}, 1 step,  Δlog = -log2 = {-log2:.4f}")
    print(f"    Move B (even→odd→even): prob={p01:.4f}, 2 steps, Δlog = +log(3/2) = {log32:+.4f}")
    print(f"    E[Δlog] per move   = {drift_move:.6f}")
    print(f"    Var[Δlog] per move = {var_move:.6f}")
    print(f"    E[steps] per move  = {steps_per_move:.4f}")
    print(f"    Var[steps] per move= {var_steps_move:.4f}")
    print(f"    E[Δlog] per step   = {drift:.6f}  (= drift_move / steps_per_move)")

    # First-passage time predictions (inverse Gaussian on moves, then
    # convert to steps via Wald's identity):
    #   E[M] = d / |μ_move|        (moves to reach displacement -d)
    #   Var[M] = d × σ²_move / |μ_move|³
    #   E[T] = E[M] × E[s]         (steps = moves × steps/move)
    #   Var[T] = E[M]×Var[s] + Var[M]×E[s]²   (Wald's identity)
    mu_move = abs(drift_move)

    # Check predictions at several n values
    test_ns = [1000, 10_000, 100_000, 1_000_000, 10_000_000]
    print(f"\n  Predicted vs empirical mean stopping time:")
    print(f"    {'n':>12s} {'ln(n)':>8s} {'E[t]':>8s} {'emp':>8s} {'std(t)':>8s}")
    for n_test in test_ns:
        d = np.log(n_test)
        e_moves = d / mu_move
        var_moves = d * var_move / mu_move**3
        et_pred = e_moves * steps_per_move
        vt_pred = e_moves * var_steps_move + var_moves * steps_per_move**2
        st_pred = np.sqrt(max(vt_pred, 0))
        # Empirical: mean of stopping times for integers near n_test
        if n_test <= h.limit:
            lo = max(0, n_test - n_test // 10)
            hi = min(h.limit, n_test + n_test // 10)
            emp_mean_local = h.lengths[lo:hi].mean()
        else:
            emp_mean_local = float('nan')
        print(f"    {n_test:>12,} {d:>8.2f} {et_pred:>8.1f} {emp_mean_local:>8.1f} {st_pred:>8.1f}")

    # Store for summary panel
    d_ref = np.log(100_000)
    e_moves_ref = d_ref / mu_move
    var_moves_ref = d_ref * var_move / mu_move**3
    vt_ref = e_moves_ref * var_steps_move + var_moves_ref * steps_per_move**2
    std_ref = np.sqrt(max(vt_ref, 0))

    # --- Step 3: Simulate the Markov random walk ---
    print(f"\n  Simulating {limit} Markov random walks ...")
    rng = np.random.default_rng(42)
    n_sim = limit
    sim_stopping_times = np.zeros(n_sim, dtype=np.int32)
    max_steps_sim = 2000

    # For each integer i+1 in [1, limit], simulate a random walk
    # starting at log(i+1), using the empirical Markov transition matrix
    for i in range(n_sim):
        log_n = np.log(float(i + 1))
        if log_n <= 0:
            sim_stopping_times[i] = 0
            continue
        state = 0  # start with even (arbitrary — stationary quickly)
        # Actually start with actual parity of (i+1)
        state = (i + 1) & 1
        steps = 0
        while log_n > 0 and steps < max_steps_sim:
            if state == 1:  # odd
                log_n += np.log(3)
                state = 0  # always goes to even (forced)
            else:  # even
                log_n -= np.log(2)
                # Next state: odd with probability p01
                state = 1 if rng.random() < p01 else 0
            steps += 1
        sim_stopping_times[i] = steps

    # --- Step 4: Compare distributions ---
    emp_lengths = h.lengths[:limit].astype(float)
    sim_lengths = sim_stopping_times.astype(float)

    emp_mean = emp_lengths.mean()
    sim_mean = sim_lengths.mean()
    emp_std = emp_lengths.std()
    sim_std = sim_lengths.std()
    emp_median = np.median(emp_lengths)
    sim_median = np.median(sim_lengths)

    print(f"\n  Distribution comparison (first {limit:,} integers):")
    print(f"    {'':15s} {'Empirical':>12s} {'Markov sim':>12s} {'Ratio':>8s}")
    print(f"    {'Mean':15s} {emp_mean:>12.1f} {sim_mean:>12.1f} {sim_mean/emp_mean:>8.3f}")
    print(f"    {'Std':15s} {emp_std:>12.1f} {sim_std:>12.1f} {sim_std/emp_std:>8.3f}")
    print(f"    {'Median':15s} {emp_median:>12.0f} {sim_median:>12.0f} {sim_median/emp_median:>8.3f}")

    # Bin both distributions for comparison
    bin_edges = np.arange(0, 600, 3)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    emp_hist, _ = np.histogram(emp_lengths, bins=bin_edges, density=True)
    sim_hist, _ = np.histogram(sim_lengths, bins=bin_edges, density=True)

    # Residual = empirical - simulated
    residual = emp_hist - sim_hist

    # KL divergence (empirical || simulated)
    mask_kl = (emp_hist > 0) & (sim_hist > 0)
    kl_div = np.sum(emp_hist[mask_kl] * np.log(emp_hist[mask_kl] / sim_hist[mask_kl])) * 3  # bin width
    print(f"    KL(empirical || Markov) = {kl_div:.6f} nats")

    # --- Step 5: Where does bimodality live in the residual? ---
    # Fit the bi-log-normal to the residual? No — instead check if the
    # residual has structure (positive in some regions, negative in others)
    # that corresponds to the bimodal peaks.
    crossover = 198.5  # from BIC tournament
    residual_before = residual[bin_centers < crossover].sum() * 3
    residual_after = residual[bin_centers >= crossover].sum() * 3
    print(f"\n  Residual (empirical - Markov) integrated:")
    print(f"    t < {crossover:.0f} (fast region):  {residual_before:+.6f}")
    print(f"    t >= {crossover:.0f} (slow region): {residual_after:+.6f}")

    # --- Plot ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Panel 1: Overlaid distributions
    ax = axes[0, 0]
    ax.plot(bin_centers, emp_hist, color="steelblue", lw=1.5, label="Empirical Collatz")
    ax.plot(bin_centers, sim_hist, color="darkorange", lw=1.5, ls="--", label="Markov simulation")
    ax.axvline(crossover, color="red", ls=":", lw=0.8, alpha=0.5, label=f"Crossover ({crossover:.0f})")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("Stopping-time distribution: empirical vs Markov model")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 500)
    ax.grid(alpha=0.2)

    # Panel 2: Residual (empirical - Markov)
    ax = axes[0, 1]
    colors_r = np.where(residual > 0, "#4477AA", "#CC6677")
    ax.bar(bin_centers, residual, width=3, color=colors_r, alpha=0.7)
    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(crossover, color="red", ls=":", lw=0.8, alpha=0.5)
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density residual (emp − Markov)")
    ax.set_title("Residual: what the Markov model misses")
    ax.set_xlim(0, 500)
    ax.grid(alpha=0.2)

    # Panel 3: Q-Q plot
    ax = axes[0, 2]
    n_qq = 200
    emp_quantiles = np.percentile(emp_lengths, np.linspace(1, 99, n_qq))
    sim_quantiles = np.percentile(sim_lengths, np.linspace(1, 99, n_qq))
    ax.scatter(sim_quantiles, emp_quantiles, s=10, color="purple", alpha=0.7)
    qq_min = min(emp_quantiles.min(), sim_quantiles.min())
    qq_max = max(emp_quantiles.max(), sim_quantiles.max())
    ax.plot([qq_min, qq_max], [qq_min, qq_max], "k--", lw=0.8)
    ax.set_xlabel("Markov model quantiles")
    ax.set_ylabel("Empirical quantiles")
    ax.set_title("Q-Q plot: empirical vs Markov")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

    # Panel 4: Predicted E[t] vs empirical across integer ranges
    ax = axes[1, 0]
    # Compute in windows
    window_size = 10_000
    n_windows = limit // window_size
    win_ns = []
    win_emp = []
    win_pred = []
    for w in range(n_windows):
        lo = w * window_size
        hi = (w + 1) * window_size
        mid_n = (lo + hi) / 2 + 1
        win_ns.append(mid_n)
        win_emp.append(emp_lengths[lo:hi].mean())
        win_pred.append(np.log(mid_n) / mu)
    ax.plot(np.log10(win_ns), win_emp, color="steelblue", lw=1, alpha=0.7, label="Empirical mean")
    ax.plot(np.log10(win_ns), win_pred, color="darkorange", lw=2, ls="--", label="Markov prediction: ln(n)/|μ|")
    ax.set_xlabel("log₁₀(n)")
    ax.set_ylabel("Mean stopping time")
    ax.set_title(f"Mean stopping time: ln(n)/|μ| with |μ|={mu:.4f}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # Panel 5: Cumulative residual
    ax = axes[1, 1]
    cum_residual = np.cumsum(residual) * 3  # multiply by bin width
    ax.plot(bin_centers, cum_residual, color="purple", lw=2)
    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(crossover, color="red", ls=":", lw=0.8, alpha=0.5, label=f"Crossover ({crossover:.0f})")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Cumulative residual")
    ax.set_title("Cumulative density residual\n(+: Collatz has more mass than Markov)")
    ax.set_xlim(0, 500)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # Panel 6: Summary
    ax = axes[1, 2]
    ax.axis("off")
    txt = "First-order Markov random-walk model\n" + "=" * 44 + "\n\n"
    txt += "Reduced chain (moves between even states):\n"
    txt += f"  even→even: p={p00:.3f}, 1 step, Δlog=-ln2\n"
    txt += f"  even→odd→even: p={p01:.3f}, 2 steps,\n"
    txt += f"                 Δlog=+ln(3/2)\n\n"
    txt += f"π(odd) = {pi_odd:.4f} ≈ 1/3\n"
    txt += f"Drift/move  = {drift_move:.6f}\n"
    txt += f"Var/move    = {var_move:.4f}\n"
    txt += f"Steps/move  = {steps_per_move:.4f}\n\n"
    txt += f"E[t] = ln(n) / {mu:.4f}\n"
    txt += f"     = {1/mu:.2f} × ln(n)\n"
    txt += f"std[t] = {std_ref:.1f} at n=100K (Wald)\n\n"
    txt += f"{'':15s} {'Empirical':>10s} {'Markov':>10s}\n"
    txt += f"{'Mean':15s} {emp_mean:>10.1f} {sim_mean:>10.1f}\n"
    txt += f"{'Std':15s} {emp_std:>10.1f} {sim_std:>10.1f}\n"
    txt += f"{'Median':15s} {emp_median:>10.0f} {sim_median:>10.0f}\n\n"
    txt += f"KL(emp||Markov) = {kl_div:.4f} nats\n"
    ax.text(0.02, 0.5, txt, fontsize=8.5, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 32 — First-order Markov model: how much of the stopping-time distribution is explained?",
                 fontsize=13)
    plt.tight_layout()
    savefig("32_markov_model.png")

    return {
        "P_emp": P_emp, "drift": drift, "drift_move": drift_move,
        "var_move": var_move, "steps_per_move": steps_per_move,
        "emp_mean": emp_mean, "sim_mean": sim_mean,
        "kl_div": kl_div, "residual": residual,
        "p00": p00, "p01": p01,
    }


# ═════════════════════════════════════════════════════════════════════════
# Experiment 33 — Second-Order Markov Correction
# ═════════════════════════════════════════════════════════════════════════

def exp33_second_order(parity, seq_lengths, h, exp32_results, limit):
    """
    The first-order Markov model (Exp 32) captures the mean stopping time
    within 1–2% and gives KL ≈ 0.05 nats. Can a second-order correction
    close the gap?

    The key insight: Δlog at each step is *exactly* determined by the
    parity bit (log3 if odd, −log2 if even). There is no "drift noise" —
    the only stochastic element is which parity bit comes next. The
    first-order model uses P(σ_{t+1} | σ_t); the second-order correction
    uses P(σ_{t+1} | σ_{t-1}, σ_t).

    In the Itô analogy: the first-order Markov chain is the constant-
    coefficient SDE dX = μ dt + σ dW. The second-order correction adds
    state-dependent coefficients: dX = μ(X_recent) dt + σ(X_recent) dW,
    where X_recent encodes the k=2 parity history.

    We measure:
    1. The k=2 transition matrix and quantify the correction to p01.
    2. Simulate both k=1 and k=2 Markov walks, compare KL to empirical.
    3. Condition on initial k-gram (first 3–4 parity bits, determined by
       n mod 2^k) — test whether initial symbolic pattern predicts mode.
    """
    print("\n" + "=" * 60)
    print("[Exp 33] Second-order Markov correction: k=2 chain and initial k-grams")
    print("=" * 60)

    p00 = exp32_results["p00"]
    p01 = exp32_results["p01"]

    log2 = np.log(2)
    log3 = np.log(3)

    # --- Step 1: Measure k=2 transition matrix ---
    # States are bigrams: 00, 01, 10 (11 is forbidden).
    # P(next | prev two) has 3 × 2 = 6 entries, but 01→1 is forbidden
    # (because 01 means "...even, odd" → next is forced even).
    print("  Measuring k=2 transition matrix ...")

    trans_k2 = _build_kgram_transition(parity, seq_lengths, 2, limit)
    # trans_k2 is (4, 4): states 00=0, 01=1, 10=2, 11=3
    # Row = current bigram, Col = next bigram
    # But the "next bigram" given current (a,b) and next bit c is (b,c).
    # So from state (a,b), we go to state (b,0) or (b,1).
    # From 00 (=0): → 00 (=0) or 01 (=1)
    # From 01 (=1): → 10 (=2) or 11 (=3) — but 11 is forbidden, so → 10 always
    # From 10 (=2): → 00 (=0) or 01 (=1)
    # From 11 (=3): forbidden state

    # Extract the interesting transition probabilities
    rs2 = trans_k2.sum(axis=1).astype(float)
    rs2[rs2 == 0] = 1
    P_k2 = trans_k2.astype(float) / rs2[:, None]

    # The key second-order parameters:
    # P(next=1 | current even, prev=even) = P(00 → 01) = p_001
    # P(next=1 | current even, prev=odd)  = P(10 → 01) = p_101
    # The first-order model says both = p01. The difference is the correction.
    p_001 = P_k2[0, 1]  # 00 → 01
    p_100 = P_k2[2, 0]  # 10 → 00
    p_101 = P_k2[2, 1]  # 10 → 01
    p_010 = P_k2[1, 2]  # 01 → 10 (should be ~1.0, forced)

    print(f"  k=2 transition probabilities:")
    print(f"    P(odd | even, prev_even) = P(00→01) = {p_001:.6f}")
    print(f"    P(odd | even, prev_odd)  = P(10→01) = {p_101:.6f}")
    print(f"    First-order P(odd|even)  = p01      = {p01:.6f}")
    print(f"    Second-order correction: Δp = {p_101 - p_001:.6f}")
    print(f"      (after seeing an odd step, next odd is {'more' if p_101 > p_001 else 'less'} likely)")
    print(f"    P(even | odd)            = P(01→10) = {p_010:.6f}  (forced ≈1)")

    # Interpret the correction in terms of drift
    # After an odd move (even→odd→even), the next move is more/less likely
    # to be another odd move. This creates serial correlation in the
    # random walk increments — a second-order effect on the displacement.
    drift_after_even = p_001 * np.log(1.5) + (1 - p_001) * (-log2)
    drift_after_odd = p_101 * np.log(1.5) + (1 - p_101) * (-log2)
    print(f"\n  State-dependent drift (per move from even state):")
    print(f"    After even→even move: drift = {drift_after_even:.6f}")
    print(f"    After even→odd→even move: drift = {drift_after_odd:.6f}")
    print(f"    Difference: {drift_after_odd - drift_after_even:.6f}")

    # --- Step 2: Simulate k=1 and k=2 Markov walks ---
    print(f"\n  Simulating k=1 and k=2 Markov random walks ...")

    n_sim = min(limit, 200_000)
    sim_k1 = np.zeros(n_sim, dtype=np.int32)
    sim_k2 = np.zeros(n_sim, dtype=np.int32)
    max_steps_sim = 2000

    rng = np.random.default_rng(42)

    for i in range(n_sim):
        log_n1 = np.log(float(i + 1))
        log_n2 = log_n1
        if log_n1 <= 0:
            continue

        # k=1 model
        state1 = (i + 1) & 1  # initial parity
        steps1 = 0
        while log_n1 > 0 and steps1 < max_steps_sim:
            if state1 == 1:
                log_n1 += log3
                state1 = 0
            else:
                log_n1 -= log2
                state1 = 1 if rng.random() < p01 else 0
            steps1 += 1
        sim_k1[i] = steps1

        # k=2 model
        state2 = (i + 1) & 1
        prev2 = 0  # assume prev was even (we're at step 0)
        steps2 = 0
        while log_n2 > 0 and steps2 < max_steps_sim:
            if state2 == 1:
                log_n2 += log3
                prev2 = 1
                state2 = 0  # forced
            else:
                log_n2 -= log2
                # Use k=2 transition probability
                p_next_odd = p_101 if prev2 == 1 else p_001
                prev2 = 0
                state2 = 1 if rng.random() < p_next_odd else 0
            steps2 += 1
        sim_k2[i] = steps2

    emp_lengths = h.lengths[:n_sim].astype(float)

    # Compare distributions
    bin_edges = np.arange(0, 600, 3)
    bc = (bin_edges[:-1] + bin_edges[1:]) / 2
    emp_h_arr, _ = np.histogram(emp_lengths, bins=bin_edges, density=True)
    k1_h, _ = np.histogram(sim_k1.astype(float), bins=bin_edges, density=True)
    k2_h, _ = np.histogram(sim_k2.astype(float), bins=bin_edges, density=True)

    # KL divergences
    def kl_div(p, q, bw=3):
        m = (p > 0) & (q > 0)
        return np.sum(p[m] * np.log(p[m] / q[m])) * bw

    kl_k1 = kl_div(emp_h_arr, k1_h)
    kl_k2 = kl_div(emp_h_arr, k2_h)

    print(f"\n  Distribution comparison (N={n_sim:,}):")
    print(f"    {'':18s} {'Empirical':>10s} {'k=1 Markov':>10s} {'k=2 Markov':>10s}")
    print(f"    {'Mean':18s} {emp_lengths.mean():>10.1f} {sim_k1.mean():>10.1f} {sim_k2.mean():>10.1f}")
    print(f"    {'Std':18s} {emp_lengths.std():>10.1f} {sim_k1.std():>10.1f} {sim_k2.std():>10.1f}")
    print(f"    {'KL from empirical':18s} {'--':>10s} {kl_k1:>10.4f} {kl_k2:>10.4f}")
    print(f"    KL improvement k=2 vs k=1: {(kl_k1 - kl_k2)/kl_k1*100:.1f}%")

    # --- Step 3: Initial k-gram conditioning ---
    # The first few parity bits are determined by n mod 2^k.
    # Group integers by their initial 3-bit pattern and check if
    # different patterns lead to different stopping-time distributions.
    print(f"\n  Conditioning on initial k-gram (k=3, first 3 parity bits) ...")

    k_init = 3
    n_patterns = 1 << k_init  # 8 patterns
    pattern_lengths = {p: [] for p in range(n_patterns)}
    n_cond = min(limit, 200_000)

    for i in range(n_cond):
        L = seq_lengths[i]
        if L < k_init:
            continue
        code = 0
        for j in range(k_init):
            code = (code << 1) | parity[i, j]
        pattern_lengths[code].append(float(h.lengths[i]))

    # Compute per-pattern statistics
    print(f"    {'Pattern':>8s} {'Binary':>8s} {'Count':>8s} {'Mean t':>8s} {'Std t':>8s} {'Median':>8s}")
    pattern_stats = {}
    for p in range(n_patterns):
        arr = np.array(pattern_lengths[p])
        if len(arr) < 10:
            continue
        bits = format(p, f'0{k_init}b')
        pattern_stats[p] = {
            "count": len(arr), "mean": arr.mean(),
            "std": arr.std(), "median": np.median(arr), "data": arr,
        }
        print(f"    {p:>8d} {bits:>8s} {len(arr):>8d} {arr.mean():>8.1f} "
              f"{arr.std():>8.1f} {np.median(arr):>8.0f}")

    # ANOVA-style: fraction of variance explained by initial pattern
    all_lengths = np.concatenate([pattern_stats[p]["data"] for p in pattern_stats])
    grand_mean = all_lengths.mean()
    ss_between = sum(
        pattern_stats[p]["count"] * (pattern_stats[p]["mean"] - grand_mean)**2
        for p in pattern_stats
    )
    ss_total = np.sum((all_lengths - grand_mean)**2)
    eta_sq = ss_between / max(ss_total, 1e-15)
    print(f"\n    Variance explained by initial 3-gram: η² = {eta_sq:.6f} ({eta_sq*100:.3f}%)")

    # Also test k=4 initial patterns
    print(f"\n  Conditioning on initial k-gram (k=4) ...")
    k_init4 = 4
    n_patterns4 = 1 << k_init4
    pattern_lengths4 = {p: [] for p in range(n_patterns4)}
    for i in range(n_cond):
        L = seq_lengths[i]
        if L < k_init4:
            continue
        code = 0
        for j in range(k_init4):
            code = (code << 1) | parity[i, j]
        pattern_lengths4[code].append(float(h.lengths[i]))

    pattern_stats4 = {}
    for p in range(n_patterns4):
        arr = np.array(pattern_lengths4[p])
        if len(arr) < 10:
            pattern_stats4[p] = None
            continue
        pattern_stats4[p] = {
            "count": len(arr), "mean": arr.mean(), "std": arr.std(),
        }

    all_lengths4 = np.concatenate([np.array(pattern_lengths4[p])
                                    for p in range(n_patterns4)
                                    if pattern_stats4.get(p) is not None])
    gm4 = all_lengths4.mean()
    ss_b4 = sum(
        pattern_stats4[p]["count"] * (pattern_stats4[p]["mean"] - gm4)**2
        for p in range(n_patterns4) if pattern_stats4.get(p) is not None
    )
    ss_t4 = np.sum((all_lengths4 - gm4)**2)
    eta_sq4 = ss_b4 / max(ss_t4, 1e-15)
    print(f"    Variance explained by initial 4-gram: η² = {eta_sq4:.6f} ({eta_sq4*100:.3f}%)")

    # --- Step 4: Which initial patterns are "fast" vs "slow"? ---
    # Identify patterns whose mean stopping time is significantly above/below global mean
    crossover = 198.5
    print(f"\n  Fast vs slow classification by initial 3-gram:")
    fast_patterns = []
    slow_patterns = []
    for p in sorted(pattern_stats.keys()):
        s = pattern_stats[p]
        frac_slow = np.mean(s["data"] > crossover)
        label = "FAST" if s["mean"] < grand_mean - 5 else ("SLOW" if s["mean"] > grand_mean + 5 else "neutral")
        bits = format(p, f'0{k_init}b')
        print(f"    {bits}: mean={s['mean']:.1f}, frac_slow={frac_slow:.3f}  [{label}]")
        if label == "FAST":
            fast_patterns.append(p)
        elif label == "SLOW":
            slow_patterns.append(p)

    # --- Plot ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Panel 1: k=2 transition structure
    ax = axes[0, 0]
    labels = ["00→00", "00→01", "01→10", "10→00", "10→01"]
    values = [1 - p_001, p_001, p_010, p_100, p_101]
    k1_ref = [1 - p01, p01, 1.0, 1 - p01, p01]
    x_pos = np.arange(len(labels))
    w_bar = 0.35
    ax.bar(x_pos - w_bar/2, values, w_bar, color="steelblue", label="k=2 (empirical)")
    ax.bar(x_pos + w_bar/2, k1_ref, w_bar, color="darkorange", alpha=0.7, label="k=1 (reference)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Transition probability")
    ax.set_title("k=2 vs k=1 transition probabilities")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, axis="y")

    # Panel 2: k=1 vs k=2 vs empirical distributions
    ax = axes[0, 1]
    ax.plot(bc, emp_h_arr, color="steelblue", lw=1.5, label="Empirical")
    ax.plot(bc, k1_h, color="darkorange", lw=1.5, ls="--", label=f"k=1 (KL={kl_k1:.4f})")
    ax.plot(bc, k2_h, color="green", lw=1.5, ls="-.", label=f"k=2 (KL={kl_k2:.4f})")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("Stopping-time distribution: k=1 vs k=2 Markov")
    ax.set_xlim(0, 500)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # Panel 3: Residual comparison
    ax = axes[0, 2]
    resid_k1 = emp_h_arr - k1_h
    resid_k2 = emp_h_arr - k2_h
    ax.bar(bc, resid_k1, width=3, color="darkorange", alpha=0.4, label="k=1 residual")
    ax.plot(bc, resid_k2, color="green", lw=2, label="k=2 residual")
    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(crossover, color="red", ls=":", lw=0.8, alpha=0.5)
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density residual (emp − model)")
    ax.set_title("Residual: k=1 vs k=2 Markov")
    ax.set_xlim(0, 500)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # Panel 4: Stopping-time distributions by initial 3-gram
    ax = axes[1, 0]
    # Show the most extreme fast and slow patterns, plus one neutral
    show_patterns = sorted(pattern_stats.keys(),
                           key=lambda p: pattern_stats[p]["mean"])
    colors_pat = plt.cm.coolwarm(np.linspace(0, 1, len(show_patterns)))
    for idx, p in enumerate(show_patterns):
        s = pattern_stats[p]
        if s["count"] < 50:
            continue
        bits = format(p, f'0{k_init}b')
        hist_p, _ = np.histogram(s["data"], bins=bin_edges, density=True)
        ax.plot(bc, hist_p, lw=1.2, color=colors_pat[idx], alpha=0.8,
                label=f"{bits} (μ={s['mean']:.0f}, n={s['count']})")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("Stopping-time distribution by initial 3-gram")
    ax.set_xlim(0, 500)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.2)

    # Panel 5: Mean stopping time by initial pattern (sorted)
    ax = axes[1, 1]
    sorted_pats = sorted(pattern_stats.keys(), key=lambda p: pattern_stats[p]["mean"])
    pat_labels = [format(p, f'0{k_init}b') for p in sorted_pats]
    pat_means = [pattern_stats[p]["mean"] for p in sorted_pats]
    pat_stds = [pattern_stats[p]["std"] / np.sqrt(pattern_stats[p]["count"]) for p in sorted_pats]
    x_pos2 = np.arange(len(sorted_pats))
    bar_colors = ["#4477AA" if m < grand_mean - 5 else "#CC6677" if m > grand_mean + 5
                   else "#999999" for m in pat_means]
    ax.barh(x_pos2, pat_means, xerr=pat_stds, color=bar_colors, height=0.7, capsize=3)
    ax.axvline(grand_mean, color="black", ls="--", lw=1, label=f"Grand mean = {grand_mean:.1f}")
    ax.set_yticks(x_pos2)
    ax.set_yticklabels(pat_labels, fontsize=9, fontfamily="monospace")
    ax.set_xlabel("Mean stopping time")
    ax.set_title("Mean stopping time by initial 3-gram")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, axis="x")

    # Panel 6: Summary
    ax = axes[1, 2]
    ax.axis("off")
    txt = "Second-order Markov correction\n" + "=" * 40 + "\n\n"
    txt += "k=2 transition probabilities:\n"
    txt += f"  P(odd|even,prev_even) = {p_001:.4f}\n"
    txt += f"  P(odd|even,prev_odd)  = {p_101:.4f}\n"
    txt += f"  Correction Δp = {p_101 - p_001:+.4f}\n\n"
    txt += "State-dependent drift (per move):\n"
    txt += f"  After even move: {drift_after_even:.6f}\n"
    txt += f"  After odd move:  {drift_after_odd:.6f}\n\n"
    txt += f"KL divergence from empirical:\n"
    txt += f"  k=1 Markov:  {kl_k1:.4f} nats\n"
    txt += f"  k=2 Markov:  {kl_k2:.4f} nats\n"
    txt += f"  Improvement: {(kl_k1-kl_k2)/kl_k1*100:.1f}%\n\n"
    txt += f"Initial 3-gram conditioning:\n"
    txt += f"  η² = {eta_sq:.4f} ({eta_sq*100:.2f}%)\n"
    txt += f"Initial 4-gram conditioning:\n"
    txt += f"  η² = {eta_sq4:.4f} ({eta_sq4*100:.2f}%)\n"
    ax.text(0.02, 0.5, txt, fontsize=8.5, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 33 — Second-order Markov correction: k=2 chain and initial k-gram conditioning",
                 fontsize=12)
    plt.tight_layout()
    savefig("33_second_order.png")

    return {
        "p_001": p_001, "p_101": p_101, "kl_k1": kl_k1, "kl_k2": kl_k2,
        "eta_sq_3": eta_sq, "eta_sq_4": eta_sq4,
        "pattern_stats": pattern_stats,
    }


# ═════════════════════════════════════════════════════════════════════════
# Experiment 34 — Collatz Tree Topology and Non-Ergodicity
# ═════════════════════════════════════════════════════════════════════════

@njit(parallel=True)
def _trajectory_mod6_histogram(limit, max_L):
    """For each integer in [1, limit], follow the Collatz trajectory and at
    each step record (value mod 6).  Accumulate into a (max_L × 6) histogram:
    hist[step, r] = count of integers whose trajectory has value ≡ r (mod 6)
    at that step.  O(limit × mean_length) time, O(max_L × 6) memory."""
    # Per-thread accumulators merged at end
    hist = np.zeros((max_L, 6), dtype=np.int64)
    for i in prange(limit):
        n = i + 1
        step = 0
        while n > 1 and step < max_L:
            r = n % 6
            hist[step, r] += 1
            if n & 1:
                n = 3 * n + 1
            else:
                n = n >> 1
            step += 1
    return hist


@njit(parallel=True)
def _odd_fractions_by_class(parity, seq_lengths, limit, mod):
    """Compute per-integer odd fraction, grouped by n mod `mod`.
    Returns (mod,) arrays of sum-of-odd-fractions and counts."""
    sums = np.zeros(mod, dtype=np.float64)
    counts = np.zeros(mod, dtype=np.int64)
    for i in prange(limit):
        L = seq_lengths[i]
        if L == 0:
            continue
        n = i + 1
        r = n % mod
        odd_count = 0
        for j in range(L):
            odd_count += parity[i, j]
        frac = odd_count / L
        sums[r] += frac
        counts[r] += 1
    return sums, counts


def exp34_tree_topology(parity, seq_lengths, h, exp32_results, limit_small):
    """
    Experiment 34 — Collatz tree topology and non-ergodicity.

    The first-order Markov model treats every integer identically: same
    transition probabilities, same walk dynamics. It produces a unimodal
    stopping-time distribution. But the empirical distribution is bimodal.

    Hypothesis: bimodality is a *space* property on the Collatz tree, not a
    *time* property of the parity dynamics. Different integers occupy
    topologically different positions on the tree, creating non-uniform
    initial conditions that the ergodic model averages away.

    Part A: Residue-class partitioning — do mod-M classes have unimodal
             stopping-time distributions whose mixture is bimodal?
    Part B: Tree growth rate — does the branching fraction b(d) at each
             depth correlate with the bimodal structure?
    Part C: Non-ergodic decomposition — compare KL of residue-class mixture
             of log-normals vs single bi-log-normal vs Markov model.
    Part D: Birkhoff test — does the odd fraction depend on residue class,
             violating ergodic averaging?
    """
    print("\n" + "=" * 60)
    print("[Exp 34] Collatz tree topology and non-ergodicity")
    print("=" * 60)

    from scipy.stats import f_oneway
    from scipy.optimize import curve_fit

    LIMIT = h.limit
    lengths_all = h.lengths  # full 10M dataset

    crossover = 198.5
    bin_edges = np.arange(0, 600, 3)
    bc = (bin_edges[:-1] + bin_edges[1:]) / 2
    emp_hist, _ = np.histogram(lengths_all.astype(float), bins=bin_edges, density=True)

    # ── Part A: Residue-class partitioning ────────────────────────────────

    print("\n  Part A: Residue-class partitioning")
    print("  " + "-" * 50)

    moduli = [2, 6, 24, 48, 120]
    eta_sq_results = {}
    class_stats_by_mod = {}

    for M in moduli:
        # Group stopping times by n mod M (vectorized)
        n_vals = np.arange(1, LIMIT + 1)
        residues = n_vals % M
        group_arrays = []
        for r in range(M):
            mask = residues == r
            group_arrays.append(lengths_all[mask].astype(np.float64))
        group_means = np.array([g.mean() for g in group_arrays if len(g) > 0])
        group_sizes = np.array([len(g) for g in group_arrays if len(g) > 0])
        grand_mean = lengths_all.mean()

        # η² = SS_between / SS_total
        ss_between = np.sum(group_sizes * (group_means - grand_mean) ** 2)
        ss_total = np.sum((lengths_all.astype(float) - grand_mean) ** 2)
        eta_sq = ss_between / ss_total
        eta_sq_results[M] = eta_sq

        # Unimodality test per class: fit single log-normal, compute BIC
        # vs bi-log-normal for each class
        n_unimodal = 0
        n_bimodal = 0
        class_fit_params = {}
        for r in range(M):
            g = group_arrays[r] if r < len(group_arrays) else np.array([])
            if len(g) < 100:
                continue
            ghist, _ = np.histogram(g, bins=bin_edges, density=True)
            n_pts = len(bc)
            mu_log = np.log(max(g.mean(), 1))
            # Fit single log-normal (a ~ area param, mu ~ log-mean, s ~ log-std)
            try:
                p0_uni = [1.5, mu_log, 0.4]
                popt_uni, _ = curve_fit(lognormal, bc, ghist, p0=p0_uni,
                                        maxfev=8000, bounds=([0.01, 2, 0.05], [100, 8, 2]))
                resid_uni = ghist - lognormal(bc, *popt_uni)
                rss_uni = np.sum(resid_uni ** 2)
                bic_uni = n_pts * np.log(rss_uni / n_pts + 1e-30) + 3 * np.log(n_pts)
                class_fit_params[r] = popt_uni
            except Exception:
                bic_uni = np.inf
                class_fit_params[r] = None

            # Fit bi-log-normal
            try:
                p0_bi = [1.0, mu_log - 0.2, 0.3, 0.8, mu_log + 0.2, 0.4]
                popt_bi, _ = curve_fit(double_lognormal, bc, ghist, p0=p0_bi,
                                       maxfev=10000,
                                       bounds=([0.01, 2, 0.05, 0.01, 2, 0.05],
                                               [100, 8, 2, 100, 8, 2]))
                resid_bi = ghist - double_lognormal(bc, *popt_bi)
                rss_bi = np.sum(resid_bi ** 2)
                bic_bi = n_pts * np.log(rss_bi / n_pts + 1e-30) + 6 * np.log(n_pts)
            except Exception:
                bic_bi = np.inf

            if bic_uni <= bic_bi:
                n_unimodal += 1
            else:
                n_bimodal += 1

        class_stats_by_mod[M] = {
            "group_arrays": group_arrays, "n_unimodal": n_unimodal,
            "n_bimodal": n_bimodal, "class_fit_params": class_fit_params,
        }
        print(f"    mod {M:>3d}: η²={eta_sq:.6f} ({eta_sq*100:.3f}%), "
              f"unimodal={n_unimodal}, bimodal={n_bimodal}")

    # ── Part B: Tree growth rate ──────────────────────────────────────────

    print("\n  Part B: Tree growth rate and branching fraction")
    print("  " + "-" * 50)

    # N(d) = histogram counts at depth d (already have h.y * h.limit)
    N_d = (h.y * LIMIT).astype(float)
    # Growth rate g(d) = N(d+1) / N(d)
    g_d = np.zeros(len(N_d) - 1)
    for d in range(len(N_d) - 1):
        if N_d[d] > 10:  # avoid noise
            g_d[d] = N_d[d + 1] / N_d[d]
        else:
            g_d[d] = np.nan

    # Branching fraction b(d): fraction of trajectory intermediate values
    # at step d that are ≡ 4 mod 6 (branching nodes on the Collatz tree)
    print(f"    Computing trajectory mod-6 histogram (N={limit_small:,}) ...")
    t0 = time.time()
    MAX_L_b = 600
    mod6_hist = _trajectory_mod6_histogram(limit_small, MAX_L_b)
    print(f"    Done in {time.time() - t0:.1f}s")

    # b(d) = fraction ≡ 4 mod 6 at each step
    step_totals = mod6_hist.sum(axis=1).astype(float)
    b_d = np.zeros(MAX_L_b)
    for d in range(MAX_L_b):
        if step_totals[d] > 10:
            b_d[d] = mod6_hist[d, 4] / step_totals[d]
        else:
            b_d[d] = np.nan

    # Find bimodal peak locations from empirical histogram
    # Smooth and find peaks
    from scipy.ndimage import uniform_filter1d
    emp_smooth = uniform_filter1d(emp_hist, size=7)
    peak_locs = []
    for i in range(5, len(emp_smooth) - 5):
        if emp_smooth[i] > emp_smooth[i-1] and emp_smooth[i] > emp_smooth[i+1]:
            if emp_smooth[i] > 0.001:
                peak_locs.append(bc[i])
    if len(peak_locs) >= 2:
        peak1 = peak_locs[0]
        peak2 = peak_locs[-1]
    else:
        peak1, peak2 = 110, 230  # fallback
    print(f"    Bimodal peaks at t ≈ {peak1:.0f}, {peak2:.0f}")

    # Correlation between g'(d) and b(d) — restrict to range with good data
    trunc = min(len(g_d), MAX_L_b, 350)
    g_filled = np.where(np.isfinite(g_d[:trunc]), g_d[:trunc], 1.0)
    b_filled = np.where(np.isfinite(b_d[:trunc]), b_d[:trunc], 0.0)
    g_smooth = uniform_filter1d(g_filled, size=7)
    b_smooth = uniform_filter1d(b_filled, size=7)
    g_deriv = np.gradient(g_smooth)
    # Use range where both g and b have real data
    valid = np.isfinite(g_d[:trunc]) & np.isfinite(b_d[:trunc]) & (N_d[:trunc] > 50)
    if valid.sum() > 20:
        corr_gb = np.corrcoef(g_deriv[valid], b_smooth[valid])[0, 1]
        print(f"    Corr(g'(d), b(d)) = {corr_gb:.4f}")
    else:
        corr_gb = np.nan
        print(f"    Corr(g'(d), b(d)) = insufficient data")

    # ── Part C: Non-ergodic decomposition ─────────────────────────────────

    print("\n  Part C: Non-ergodic decomposition")
    print("  " + "-" * 50)

    # Pick best modulus (highest η²)
    M_star = max(eta_sq_results, key=eta_sq_results.get)
    print(f"    Best modulus: M*={M_star} (η²={eta_sq_results[M_star]:.6f})")

    # For each modulus, construct mixture of fitted single-log-normals
    kl_results = {}
    for M in moduli:
        cstats = class_stats_by_mod[M]
        group_arrays = cstats["group_arrays"]
        fit_params = cstats["class_fit_params"]

        # Build mixture density from per-class log-normal fits
        mix_density = np.zeros_like(bc, dtype=float)
        total_n = sum(len(g) for g in group_arrays)
        n_fitted = 0
        for r in range(min(M, len(group_arrays))):
            w_r = len(group_arrays[r]) / total_n
            if r in fit_params and fit_params[r] is not None:
                class_density = lognormal(bc, *fit_params[r])
                # Normalize class density to integrate to 1
                area = np.sum(class_density) * 3  # bin width
                if area > 0:
                    class_density /= area
                mix_density += w_r * class_density
                n_fitted += 1

        # Normalize mixture
        mix_area = np.sum(mix_density) * 3
        if mix_area > 0:
            mix_density /= mix_area

        # KL(empirical || mixture)
        mask_kl = (emp_hist > 0) & (mix_density > 0)
        if mask_kl.sum() > 10:
            kl_mix = np.sum(emp_hist[mask_kl] * np.log(emp_hist[mask_kl] / mix_density[mask_kl])) * 3
        else:
            kl_mix = np.inf
        kl_results[M] = kl_mix
        print(f"    mod {M:>3d}: KL(emp||mixture) = {kl_mix:.6f} nats  ({n_fitted}/{M} classes fitted)")

    kl_markov = exp32_results["kl_div"]
    print(f"    Markov model: KL = {kl_markov:.6f} nats")

    # Bi-log-normal fit KL for reference
    mix_obj = DistributionMixture(h.x, h.y).run_tournament()
    bilognorm_params = mix_obj.results[mix_obj.best_name]["params"]
    bilognorm_density = double_lognormal(bc, *bilognorm_params)
    bilognorm_area = np.sum(bilognorm_density) * 3
    if bilognorm_area > 0:
        bilognorm_density /= bilognorm_area
    mask_bl = (emp_hist > 0) & (bilognorm_density > 0)
    kl_bilog = np.sum(emp_hist[mask_bl] * np.log(emp_hist[mask_bl] / bilognorm_density[mask_bl])) * 3
    print(f"    Bi-log-normal fit: KL = {kl_bilog:.6f} nats")

    # ── Part D: Birkhoff test ─────────────────────────────────────────────

    print("\n  Part D: Birkhoff test — odd fraction vs residue class")
    print("  " + "-" * 50)

    # Compute per-integer odd fraction, grouped by n mod 6 (vectorized)
    mod_birk = 6
    # Compute odd fraction for each integer using parity matrix
    odd_counts = np.array([parity[i, :seq_lengths[i]].sum() if seq_lengths[i] > 0 else 0
                           for i in range(limit_small)], dtype=np.float64)
    valid_mask = seq_lengths[:limit_small] > 0
    odd_fracs = np.zeros(limit_small, dtype=np.float64)
    odd_fracs[valid_mask] = odd_counts[valid_mask] / seq_lengths[:limit_small][valid_mask]
    n_vals_small = np.arange(1, limit_small + 1)
    residues_small = n_vals_small % mod_birk

    odd_frac_by_class = {}
    for r in range(mod_birk):
        mask = (residues_small == r) & valid_mask
        odd_frac_by_class[r] = odd_fracs[mask]

    # ANOVA: between-class vs within-class variance in odd fraction
    anova_groups = [odd_frac_by_class[r] for r in range(mod_birk) if len(odd_frac_by_class[r]) > 10]
    if len(anova_groups) >= 2:
        F_stat, p_val = f_oneway(*anova_groups)
        # η² for odd fraction
        grand_mean_of = np.concatenate(anova_groups).mean()
        ss_between_of = sum(len(g) * (g.mean() - grand_mean_of) ** 2 for g in anova_groups)
        ss_total_of = sum(np.sum((g - grand_mean_of) ** 2) for g in anova_groups)
        eta_sq_of = ss_between_of / ss_total_of if ss_total_of > 0 else 0
        print(f"    ANOVA F = {F_stat:.2f}, p = {p_val:.2e}")
        print(f"    η²(odd fraction by n mod 6) = {eta_sq_of:.6f} ({eta_sq_of*100:.3f}%)")
    else:
        F_stat, p_val, eta_sq_of = np.nan, np.nan, 0

    # Mean odd fraction per class and per stopping-time band
    print(f"\n    Mean odd fraction by n mod 6:")
    for r in range(mod_birk):
        if len(odd_frac_by_class[r]) > 0:
            print(f"      n≡{r} (mod 6): mean={odd_frac_by_class[r].mean():.6f}, "
                  f"std={odd_frac_by_class[r].std():.6f}, n={len(odd_frac_by_class[r])}")

    # Odd fraction vs stopping time, split by n mod 6 (vectorized)
    st_bins = np.arange(0, 500, 10)
    st_bc = (st_bins[:-1] + st_bins[1:]) / 2
    sl = seq_lengths[:limit_small].astype(float)
    of_by_st_class = {}
    for r in range(mod_birk):
        class_mask = (residues_small == r) & valid_mask
        of_by_st = np.full(len(st_bc), np.nan)
        for b_idx in range(len(st_bc)):
            lo, hi = st_bins[b_idx], st_bins[b_idx + 1]
            bin_mask = class_mask & (sl >= lo) & (sl < hi)
            if bin_mask.sum() >= 5:
                of_by_st[b_idx] = odd_fracs[bin_mask].mean()
        of_by_st_class[r] = of_by_st

    # ── Figure ────────────────────────────────────────────────────────────

    print("\n  Generating figure ...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Panel 1: Conditional distributions by n mod 6
    ax = axes[0, 0]
    colors6 = plt.cm.Set2(np.linspace(0, 1, 6))
    mod6_groups = class_stats_by_mod[6]["group_arrays"]
    for r in range(6):
        if len(mod6_groups[r]) > 100:
            ghist, _ = np.histogram(mod6_groups[r], bins=bin_edges, density=True)
            ax.plot(bc, ghist, lw=1.3, color=colors6[r], alpha=0.8,
                    label=f"n≡{r} (mod 6)")
    ax.plot(bc, emp_hist, color="black", lw=2, ls="--", alpha=0.7, label="Overall")
    ax.axvline(crossover, color="red", ls=":", lw=0.8, alpha=0.5)
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("Conditional distributions by n mod 6")
    ax.set_xlim(0, 500)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.2)

    # Panel 2: Tree growth rate g(d) and branching fraction b(d)
    ax = axes[0, 1]
    d_range = np.arange(len(g_d))
    valid_g = np.isfinite(g_d) & (d_range < 400)
    g_smooth_plot = uniform_filter1d(np.where(np.isfinite(g_d), g_d, 0), size=7)
    ax.plot(d_range[valid_g], g_smooth_plot[valid_g], color="steelblue", lw=1.5,
            label="Growth rate g(d)", alpha=0.8)
    ax2 = ax.twinx()
    b_range = np.arange(MAX_L_b)
    valid_b = np.isfinite(b_d) & (b_range < 400)
    b_smooth_plot = uniform_filter1d(np.where(np.isfinite(b_d), b_d, 0), size=7)
    ax2.plot(b_range[valid_b], b_smooth_plot[valid_b], color="darkorange", lw=1.5,
             label="Branching frac b(d)", alpha=0.8)
    for pk in [peak1, peak2]:
        ax.axvline(pk, color="red", ls=":", lw=0.8, alpha=0.5)
    ax.set_xlabel("Depth d")
    ax.set_ylabel("Growth rate g(d)", color="steelblue")
    ax2.set_ylabel("Branching fraction b(d)", color="darkorange")
    ax.set_title("Tree growth rate & branching fraction")
    ax.set_xlim(0, 400)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")
    ax.grid(alpha=0.2)

    # Panel 3: η² vs modulus M
    ax = axes[0, 2]
    ms = sorted(eta_sq_results.keys())
    etas = [eta_sq_results[m] * 100 for m in ms]
    ax.plot(ms, etas, "o-", color="purple", lw=2, markersize=8)
    ax.set_xlabel("Modulus M")
    ax.set_ylabel("η² (% variance explained)")
    ax.set_title("Variance explained by residue class")
    ax.set_xscale("log")
    for i, m in enumerate(ms):
        ax.annotate(f"  {etas[i]:.2f}%", (m, etas[i]), fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 4: KL comparison
    ax = axes[1, 0]
    kl_labels = []
    kl_vals = []
    kl_labels.append("Markov (k=1)")
    kl_vals.append(kl_markov)
    for M in moduli:
        if np.isfinite(kl_results[M]):
            kl_labels.append(f"Mixture mod {M}")
            kl_vals.append(kl_results[M])
    kl_labels.append("Bi-log-normal")
    kl_vals.append(kl_bilog)
    x_pos = np.arange(len(kl_labels))
    bar_colors = ["#CC6677"] + ["#4477AA"] * len(moduli) + ["#44AA77"]
    # Trim colors to match
    bar_colors = bar_colors[:len(kl_labels)]
    ax.barh(x_pos, kl_vals, color=bar_colors, height=0.6)
    ax.set_yticks(x_pos)
    ax.set_yticklabels(kl_labels, fontsize=8)
    ax.set_xlabel("KL divergence (nats)")
    ax.set_title("KL(empirical || model) comparison")
    ax.grid(alpha=0.2, axis="x")
    for i, v in enumerate(kl_vals):
        ax.text(v + 0.001, i, f"  {v:.4f}", va="center", fontsize=8)

    # Panel 5: Birkhoff test — mean odd fraction vs stopping time by n mod 6
    ax = axes[1, 1]
    for r in range(mod_birk):
        valid_of = np.isfinite(of_by_st_class[r])
        if valid_of.sum() > 5:
            ax.plot(st_bc[valid_of], of_by_st_class[r][valid_of],
                    lw=1.3, color=colors6[r], alpha=0.8, label=f"n≡{r} (mod 6)")
    ax.axhline(1/3, color="black", ls="--", lw=1.5, alpha=0.7, label="1/3 reference")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Mean odd fraction")
    ax.set_title("Birkhoff test: odd fraction vs stopping time")
    ax.set_xlim(0, 400)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.2)

    # Panel 6: Summary
    ax = axes[1, 2]
    ax.axis("off")
    txt = "Exp 34 — Tree topology & non-ergodicity\n"
    txt += "=" * 44 + "\n\n"
    txt += "Part A: Residue-class partitioning\n"
    for M in moduli:
        cstats = class_stats_by_mod[M]
        txt += f"  mod {M:>3d}: η²={eta_sq_results[M]*100:.3f}%, "
        txt += f"uni={cstats['n_unimodal']}, bi={cstats['n_bimodal']}\n"
    txt += f"\nPart B: Tree growth\n"
    txt += f"  Bimodal peaks: t≈{peak1:.0f}, {peak2:.0f}\n"
    txt += f"  Corr(g'(d), b(d)) = {corr_gb:.4f}\n"
    txt += f"\nPart C: Non-ergodic decomposition\n"
    txt += f"  Best modulus: M*={M_star}\n"
    txt += f"  KL Markov:     {kl_markov:.4f}\n"
    best_mix_kl = min(kl_results.values())
    best_mix_M = min(kl_results, key=kl_results.get)
    txt += f"  KL best mix:   {best_mix_kl:.4f} (mod {best_mix_M})\n"
    txt += f"  KL bi-lognorm: {kl_bilog:.4f}\n"
    txt += f"\nPart D: Birkhoff test\n"
    txt += f"  ANOVA F={F_stat:.1f}, p={p_val:.2e}\n"
    txt += f"  η²(odd frac) = {eta_sq_of*100:.3f}%\n"
    ax.text(0.02, 0.5, txt, fontsize=8, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 34 — Collatz tree topology and non-ergodicity: "
                 "residue-class partitioning, growth rate, and Birkhoff test",
                 fontsize=12)
    plt.tight_layout()
    savefig("34_tree_topology.png")

    results = {
        "eta_sq": eta_sq_results,
        "kl_results": kl_results,
        "kl_markov": kl_markov,
        "kl_bilog": kl_bilog,
        "corr_gb": corr_gb,
        "F_stat": F_stat,
        "p_val": p_val,
        "eta_sq_of": eta_sq_of,
        "M_star": M_star,
        "peak1": peak1,
        "peak2": peak2,
    }
    print("\n  Exp 34 complete.")
    return results


# ═════════════════════════════════════════════════════════════════════════
# Experiment 35 — Explaining Bimodality
# ═════════════════════════════════════════════════════════════════════════

def exp35_bimodality_explanation(h, exp32_results):
    """
    Experiment 35 — Explaining bimodality.

    The bi-log-normal fits the stopping-time distribution best (KL=0.013),
    but no mechanistic model reproduces bimodality. Is the bimodality real
    (two distinct mechanisms) or a parametric artifact?

    Part A: Bimodality significance tests
      - Bootstrap likelihood-ratio test (uni vs bi log-normal)
      - KS test vs best unimodal fit
    Part B: Conditional distributions by log(n) bands
      - Per-band unimodal fits → mixture reconstruction
      - Inverse Gaussian prediction per band
    """
    print("\n" + "=" * 60)
    print("[Exp 35] Explaining bimodality")
    print("=" * 60)

    from scipy.optimize import curve_fit
    from scipy.stats import ks_2samp, lognorm as sp_lognorm

    LIMIT = h.limit
    lengths_all = h.lengths.astype(float)
    log_lengths = np.log(lengths_all[lengths_all > 0])

    bin_edges = np.arange(0, 600, 3)
    bc = (bin_edges[:-1] + bin_edges[1:]) / 2
    emp_hist, _ = np.histogram(lengths_all, bins=bin_edges, density=True)

    # ── Part A: Bimodality significance tests ──────────────────────────

    print("\n  Part A: Bimodality significance tests")
    print("  " + "-" * 50)

    # Fit uni-log-normal and bi-log-normal to empirical histogram
    try:
        p_uni, _ = curve_fit(lognormal, bc, emp_hist,
                             p0=[1.5, 5.0, 0.5], maxfev=5000)
    except Exception:
        p_uni = np.array([1.5, 5.0, 0.5])
    try:
        p_bi, _ = curve_fit(double_lognormal, bc, emp_hist,
                            p0=[1.5, 4.7, 0.3, 1.0, 5.5, 0.4], maxfev=5000)
    except Exception:
        p_bi = np.array([1.5, 4.7, 0.3, 1.0, 5.5, 0.4])

    fit_uni = lognormal(bc, *p_uni)
    fit_bi = double_lognormal(bc, *p_bi)

    # RSS for both models
    rss_uni = np.sum((emp_hist - fit_uni) ** 2)
    rss_bi = np.sum((emp_hist - fit_bi) ** 2)
    n_bins = len(bc)

    # Observed likelihood ratio statistic
    lr_obs = n_bins * (np.log(rss_uni / n_bins) - np.log(rss_bi / n_bins))
    print(f"  RSS(uni) = {rss_uni:.6e}, RSS(bi) = {rss_bi:.6e}")
    print(f"  Observed LR = {lr_obs:.4f}")

    # Bootstrap LR test under H0 (data generated from uni-log-normal)
    n_boot = 500
    rng = np.random.default_rng(42)
    lr_boot = np.zeros(n_boot)

    # Generate samples from fitted uni-log-normal parameters
    # lognormal(x, a, mu, s) has mode params (mu, s) in log-space
    mu_uni, s_uni = p_uni[1], abs(p_uni[2])

    print(f"  Running {n_boot} bootstrap LR samples under H0 (uni-lognormal) ...")
    for b in range(n_boot):
        # Generate synthetic data from uni-log-normal
        synth_samples = rng.lognormal(mean=mu_uni, sigma=s_uni,
                                      size=len(lengths_all))
        synth_hist, _ = np.histogram(synth_samples, bins=bin_edges, density=True)
        # Fit both models to synthetic histogram
        try:
            sp_u, _ = curve_fit(lognormal, bc, synth_hist,
                                p0=p_uni, maxfev=3000)
            sp_b, _ = curve_fit(double_lognormal, bc, synth_hist,
                                p0=p_bi, maxfev=3000)
            rss_u_b = np.sum((synth_hist - lognormal(bc, *sp_u)) ** 2)
            rss_b_b = np.sum((synth_hist - double_lognormal(bc, *sp_b)) ** 2)
            lr_boot[b] = n_bins * (np.log(rss_u_b / n_bins) -
                                   np.log(rss_b_b / n_bins))
        except Exception:
            lr_boot[b] = 0.0

    p_value_lr = np.mean(lr_boot >= lr_obs)
    print(f"  Bootstrap LR p-value = {p_value_lr:.4f} ({n_boot} resamples)")
    print(f"    (fraction of bootstrap LR >= observed {lr_obs:.2f})")

    # KS test: empirical vs fitted uni-log-normal CDF
    synth_from_uni = rng.lognormal(mean=mu_uni, sigma=s_uni,
                                   size=len(lengths_all))
    ks_stat, ks_pval = ks_2samp(lengths_all[lengths_all > 0],
                                synth_from_uni[synth_from_uni > 0])
    print(f"  KS test vs uni-lognormal: D = {ks_stat:.6f}, p = {ks_pval:.2e}")

    # ── Part B: Conditional distributions by log(n) bands ──────────────

    print("\n  Part B: Conditional distributions by log(n) bands")
    print("  " + "-" * 50)

    n_vals = np.arange(1, LIMIT + 1, dtype=float)
    log_n = np.log(n_vals)
    log_n_max = np.log(float(LIMIT))
    n_bands = 10
    band_edges = np.linspace(0, log_n_max, n_bands + 1)

    band_results = []
    band_hists = []
    band_weights = []

    for ib in range(n_bands):
        lo, hi = band_edges[ib], band_edges[ib + 1]
        mask = (log_n >= lo) & (log_n < hi)
        band_lengths = lengths_all[mask]
        mid = (lo + hi) / 2
        count = len(band_lengths)

        if count < 100:
            band_results.append({"mid": mid, "count": count, "skip": True})
            band_hists.append(np.zeros_like(bc))
            band_weights.append(0)
            continue

        band_hist, _ = np.histogram(band_lengths, bins=bin_edges, density=True)
        band_hists.append(band_hist)
        band_weights.append(count)

        # Fit uni-log-normal
        try:
            bp_uni, _ = curve_fit(lognormal, bc, band_hist,
                                  p0=[1.5, 5.0, 0.5], maxfev=3000)
            rss_u = np.sum((band_hist - lognormal(bc, *bp_uni)) ** 2)
            k_u = 3
            bic_uni = count * np.log(rss_u / count + 1e-30) + k_u * np.log(count)
        except Exception:
            bp_uni = p_uni
            bic_uni = np.inf

        # Fit bi-log-normal
        try:
            bp_bi, _ = curve_fit(double_lognormal, bc, band_hist,
                                 p0=[1.5, 4.7, 0.3, 1.0, 5.5, 0.4], maxfev=3000)
            rss_b = np.sum((band_hist - double_lognormal(bc, *bp_bi)) ** 2)
            k_b = 6
            bic_bi = count * np.log(rss_b / count + 1e-30) + k_b * np.log(count)
        except Exception:
            bp_bi = p_bi
            bic_bi = np.inf

        delta_bic = bic_bi - bic_uni  # negative = bimodal wins
        is_bimodal = delta_bic < -10  # strong evidence threshold

        band_results.append({
            "mid": mid, "count": count, "skip": False,
            "bic_uni": bic_uni, "bic_bi": bic_bi, "delta_bic": delta_bic,
            "is_bimodal": is_bimodal, "bp_uni": bp_uni, "bp_bi": bp_bi,
            "mean_st": band_lengths.mean(), "std_st": band_lengths.std(),
        })

        label = "BIMODAL" if is_bimodal else "unimodal"
        print(f"    Band {ib}: log(n) in [{lo:.2f}, {hi:.2f}), "
              f"n={count:,}, mean_t={band_lengths.mean():.1f}, "
              f"ΔBIC={delta_bic:+.1f} ({label})")

    n_bimodal = sum(1 for r in band_results if not r.get("skip", True)
                    and r.get("is_bimodal", False))
    n_valid = sum(1 for r in band_results if not r.get("skip", True))
    print(f"\n  Bands with bimodal preference: {n_bimodal}/{n_valid}")

    # Reconstruct marginal as weighted mixture of per-band uni-log-normal fits
    total_weight = sum(band_weights)
    mixture_recon = np.zeros_like(bc, dtype=float)
    for ib in range(n_bands):
        r = band_results[ib]
        if r.get("skip", True):
            continue
        w = band_weights[ib] / total_weight
        mixture_recon += w * lognormal(bc, *r["bp_uni"])

    # KL of mixture reconstruction
    mask_kl = (emp_hist > 0) & (mixture_recon > 0)
    kl_mixture = np.sum(emp_hist[mask_kl] *
                        np.log(emp_hist[mask_kl] / mixture_recon[mask_kl])) * 3
    print(f"  KL(empirical || band mixture) = {kl_mixture:.4f} nats")

    # Inverse Gaussian prediction per band
    p00 = exp32_results["p00"]
    p01 = exp32_results["p01"]
    drift_move = exp32_results["drift_move"]
    var_move = exp32_results["var_move"]
    steps_per_move = exp32_results["steps_per_move"]
    mu_move = abs(drift_move)

    ig_mixture = np.zeros_like(bc, dtype=float)
    for ib in range(n_bands):
        r = band_results[ib]
        if r.get("skip", True):
            continue
        w = band_weights[ib] / total_weight
        d = r["mid"]  # log(n) at band midpoint
        if d <= 0:
            continue
        # Inverse Gaussian: first-passage time distribution
        # Parameters: mu_ig = d/mu_move * steps_per_move, lambda_ig
        e_moves = d / mu_move
        e_t = e_moves * steps_per_move
        var_t = e_moves * (p00 * (1 - steps_per_move)**2 +
                           p01 * (2 - steps_per_move)**2) + \
                (d * var_move / mu_move**3) * steps_per_move**2
        if var_t <= 0 or e_t <= 0:
            continue
        # IG parameterization: mu_ig = e_t, lambda_ig = e_t^3 / var_t
        mu_ig = e_t
        lam_ig = mu_ig**3 / var_t
        # IG PDF
        with np.errstate(divide="ignore", invalid="ignore"):
            ig_pdf = np.where(
                bc > 0,
                np.sqrt(lam_ig / (2 * np.pi * bc**3)) *
                np.exp(-lam_ig * (bc - mu_ig)**2 / (2 * mu_ig**2 * bc)),
                0.0,
            )
        ig_mixture += w * ig_pdf

    # Normalize IG mixture
    ig_area = np.sum(ig_mixture) * 3
    if ig_area > 0:
        ig_mixture /= ig_area
        ig_mixture *= np.sum(emp_hist) * 3  # match total area

    mask_ig = (emp_hist > 0) & (ig_mixture > 0)
    kl_ig = np.sum(emp_hist[mask_ig] *
                   np.log(emp_hist[mask_ig] / ig_mixture[mask_ig])) * 3
    print(f"  KL(empirical || IG mixture) = {kl_ig:.4f} nats")

    # ── Figure: 2×2 panels ──────────────────────────────────────────────

    print("\n  Generating figure ...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Bootstrap LR test
    ax = axes[0, 0]
    ax.hist(lr_boot, bins=40, color="steelblue", alpha=0.7, density=True,
            label=f"Bootstrap LR (n={n_boot})")
    ax.axvline(lr_obs, color="red", lw=2, ls="--",
               label=f"Observed LR = {lr_obs:.1f}")
    ax.set_xlabel("Likelihood ratio statistic")
    ax.set_ylabel("Density")
    ax.set_title(f"Bootstrap LR test (p = {p_value_lr:.3f})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 2: Per-band conditional distributions
    ax = axes[0, 1]
    cmap = plt.cm.viridis
    for ib in range(n_bands):
        r = band_results[ib]
        if r.get("skip", True):
            continue
        color = cmap(ib / n_bands)
        ax.plot(bc, band_hists[ib], color=color, lw=0.8, alpha=0.7,
                label=f"d={r['mid']:.1f}")
    ax.plot(bc, emp_hist, "k--", lw=1.5, alpha=0.8, label="Overall")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("Conditional distributions by log(n) band")
    ax.set_xlim(0, 500)
    ax.legend(fontsize=6, ncol=2)
    ax.grid(alpha=0.2)

    # Panel 3: Per-band BIC comparison (signed log scale)
    ax = axes[1, 0]
    mids = [r["mid"] for r in band_results if not r.get("skip", True)]
    dbics = [r["delta_bic"] for r in band_results if not r.get("skip", True)]
    # Signed log10 transform: sign(x)*log10(1+|x|) so all bars are visible
    import math
    dbics_log = [math.copysign(math.log10(1 + abs(d)), d) for d in dbics]
    colors_bic = ["#CC6677" if d < 0 else "#4477AA" for d in dbics]
    bw = (band_edges[1] - band_edges[0]) * 0.7
    bars = ax.bar(mids, dbics_log, width=bw, color=colors_bic, alpha=0.8)
    # Annotate each bar with actual ΔBIC value
    for mid, dlog, dval in zip(mids, dbics_log, dbics):
        va = "bottom" if dlog < 0 else "top"
        offset = -0.15 if dlog < 0 else 0.15
        ax.text(mid, dlog + offset, f"{dval:,.0f}", ha="center", va=va,
                fontsize=6, rotation=90)
    ax.axhline(0, color="black", lw=0.5)
    thresh_log = -math.log10(1 + 10)
    ax.axhline(thresh_log, color="red", ls=":", lw=0.8, alpha=0.5,
               label="ΔBIC = −10")
    ax.set_xlabel("log(n) band midpoint")
    ax.set_ylabel("sign(ΔBIC) × log₁₀(1+|ΔBIC|)")
    ax.set_title("Per-band bimodality: ΔBIC < 0 favours bimodal")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 4: Mixture reconstruction
    ax = axes[1, 1]
    ax.plot(bc, emp_hist, "k-", lw=1.5, label="Empirical")
    ax.plot(bc, mixture_recon, "b--", lw=1.5,
            label=f"Band mixture (KL={kl_mixture:.4f})")
    if np.any(ig_mixture > 0):
        ax.plot(bc, ig_mixture, color="darkorange", ls=":", lw=1.5,
                label=f"IG mixture (KL={kl_ig:.4f})")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("Mixture reconstruction vs empirical")
    ax.set_xlim(0, 500)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    plt.suptitle("Experiment 35 — Explaining bimodality: "
                 "significance tests and conditional bands",
                 fontsize=12)
    plt.tight_layout()
    savefig("35_bimodality.png")

    results = {
        "p_value_lr": p_value_lr,
        "lr_obs": lr_obs,
        "ks_stat": ks_stat,
        "ks_pval": ks_pval,
        "n_bimodal": n_bimodal,
        "n_valid": n_valid,
        "kl_mixture": kl_mixture,
        "kl_ig": kl_ig,
        "band_results": band_results,
    }
    print("\n  Exp 35 complete.")
    return results


# ═════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)

    LIMIT = 10_000_000
    SMALL = 200_000
    MAX_L = 600

    print("=" * 60)
    print(f"Computing primary dataset (N = {LIMIT:,}) ...")
    print("=" * 60)
    h = CollatzHistogram(LIMIT).compute()
    mix = DistributionMixture(h.x, h.y).run_tournament()
    clf = CollatzClassifier(mix)

    # Compute parity sequences for SMALL subset
    print(f"\nComputing parity sequences for N = {SMALL:,}, max_L = {MAX_L} ...")
    t0 = time.time()
    parity = np.zeros((SMALL, MAX_L), dtype=np.uint8)
    seq_lengths = np.zeros(SMALL, dtype=np.int32)
    _compute_parity_sequences(SMALL, MAX_L, parity, seq_lengths)
    print(f"  Done in {time.time() - t0:.1f}s  "
          f"(memory: {parity.nbytes / 1e6:.0f} MB, "
          f"mean seq length: {seq_lengths.mean():.0f})")

    # Run experiments
    t_total = time.time()

    exp27_results = exp27_parity_transitions(parity, seq_lengths, clf, h.lengths, SMALL)
    exp28_results = exp28_block_frequencies(parity, seq_lengths, clf, h.lengths, SMALL)
    exp29_results = exp29_symbolic_divergence(parity, seq_lengths, clf, h.lengths, SMALL)
    exp30_results = exp30_entropy_modes(parity, seq_lengths, clf, h.lengths, SMALL)
    exp31_results = exp31_kgram_spectrum(parity, seq_lengths, clf, h.lengths, SMALL)
    exp32_results = exp32_markov_model(parity, seq_lengths, h, SMALL)
    exp33_results = exp33_second_order(parity, seq_lengths, h, exp32_results, SMALL)
    exp34_results = exp34_tree_topology(parity, seq_lengths, h, exp32_results, SMALL)
    exp35_results = exp35_bimodality_explanation(h, exp32_results)

    elapsed = time.time() - t_total
    print("\n" + "=" * 60)
    print(f"Phase-4 experiments (27–35) complete in {elapsed:.0f}s.")
    print("Figures in ./figures/")
    print("=" * 60)
