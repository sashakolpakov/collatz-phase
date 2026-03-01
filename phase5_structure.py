#!/usr/bin/env python3
"""
Phase 5 — Funnel Anatomy, Bimodality Origin, and Structure

Experiments 36–43:
  36  Funnel anatomy — orbit chains, excursion ratios, bottleneck census
  37  Threshold sensitivity — how K choice affects entry-value structure
  38  Bottleneck contribution to bimodality — counterfactual distributions
  39  Spectral analysis of parity sequences
  40  Local drift rate vs orbit height
  41  Orbit topology bifurcation (peak/excursion)
  42  Commitment point analysis
  43  Synthetic walk feature ablation
  44  Coupled HMM simulation (k-gram parity memory)
  45  Quasi-stationary basins on the accelerated odd map
  46  Multi-basin spectral partition (sweep basin count, test anti-correlation)
"""

import os, sys, warnings, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit, prange
from scipy.optimize import curve_fit
from scipy.stats import pointbiserialr, pearsonr
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import eig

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


# ═════════════════════════════════════════════════════════════════════════
# Numba helpers
# ═════════════════════════════════════════════════════════════════════════

@njit
def _collatz_orbit_info(n):
    """Return (stopping_time, peak_value) for a single integer."""
    peak = n
    steps = 0
    val = n
    while val > 1 and steps < 10000:
        if val & 1:
            val = 3 * val + 1
        else:
            val = val >> 1
        if val > peak:
            peak = val
        steps += 1
    return steps, peak


@njit(parallel=True)
def _compute_orbit_stats(limit):
    """For each integer in [1, limit], compute stopping time, peak value,
    and excursion ratio (peak / n)."""
    stop_times = np.zeros(limit, dtype=np.int32)
    peaks = np.zeros(limit, dtype=np.int64)
    for i in prange(limit):
        n = np.int64(i + 1)
        s, p = _collatz_orbit_info(n)
        stop_times[i] = s
        peaks[i] = p
    return stop_times, peaks


@njit(parallel=True)
def _compute_entry_values(limit, threshold_K, max_steps):
    """Record first trajectory value < K for each integer in [1, limit]."""
    entry_vals = np.zeros(limit, dtype=np.int64)
    entry_steps = np.zeros(limit, dtype=np.int32)
    for i in prange(limit):
        n = np.int64(i + 1)
        step = 0
        if n < threshold_K:
            entry_vals[i] = n
            entry_steps[i] = 0
            continue
        while n >= threshold_K and step < max_steps:
            if n & 1:
                n = 3 * n + 1
            else:
                n = n >> 1
            step += 1
        entry_vals[i] = n
        entry_steps[i] = step
    return entry_vals, entry_steps


@njit
def _trace_orbit(n, max_steps):
    """Return the full orbit as an array."""
    orbit = np.zeros(max_steps + 1, dtype=np.int64)
    orbit[0] = n
    step = 0
    while n > 1 and step < max_steps:
        if n & 1:
            n = 3 * n + 1
        else:
            n = n >> 1
        step += 1
        orbit[step] = n
    return orbit[:step + 1]


# ═════════════════════════════════════════════════════════════════════════
# Experiment 36 — Funnel Anatomy
# ═════════════════════════════════════════════════════════════════════════

def exp36_funnel_anatomy(h):
    """
    Experiment 36 — Funnel anatomy: orbit chains, excursion ratios,
    and bottleneck census.

    The Exp 35 entry-value analysis revealed that n=31 (106 remaining
    steps) is a major bottleneck, funneling 9.3% of integers through a
    long tail. But WHY is 31 special? And are there other bottlenecks?

    Part A: Orbit chain analysis for small n — trace every orbit below
            various thresholds K, identify shared chains, find the
            independent bottleneck roots.
    Part B: Excursion ratios — for all n < K, compute peak/n. The
            bottlenecks are values with extreme excursion ratios.
    Part C: The 27-chain — 27 is the REAL root bottleneck. Its orbit
            peaks at 9232 (341× excursion!) and passes through 31, 41,
            47, 54, 55, 62, 63 on the way down. Census of how many
            integers from [1, 10M] funnel through each member.
    Part D: Bottleneck census at larger scales — identify all values
            below 1024 with stopping time > 100, and their funnel
            frequencies.
    """
    print("\n" + "=" * 60)
    print("[Exp 36] Funnel anatomy — orbit chains and bottleneck census")
    print("=" * 60)

    LIMIT = h.limit
    lengths_all = h.lengths.astype(float)

    # ── Part A: Orbit chain analysis ──────────────────────────────────

    print("\n  Part A: Orbit chain analysis for n < 64")
    print("  " + "-" * 50)

    # Compute orbit info for small values
    small_K = 64
    orbit_data = {}
    for n in range(1, small_K):
        orbit = _trace_orbit(np.int64(n), 300)
        orbit_list = list(orbit)
        steps = len(orbit_list) - 1
        peak = max(orbit_list)
        orbit_data[n] = {
            "steps": steps,
            "peak": int(peak),
            "excursion": peak / n if n > 0 else 0,
            "orbit": orbit_list,
        }

    # Find which values share orbit chains
    # A chain: n1 -> ... -> n2 -> ... -> 1 means n1's orbit passes through n2
    chain_root = {}
    for n in range(2, small_K):
        orbit = orbit_data[n]["orbit"]
        # Find first visited value that is smaller and already has a chain root
        root = n
        for v in orbit[1:]:
            if 1 < v < n and v in chain_root:
                root = chain_root[v]
                break
        chain_root[n] = root

    # Group by chain root
    from collections import defaultdict
    chain_groups = defaultdict(list)
    for n, root in chain_root.items():
        chain_groups[root].append((n, orbit_data[n]["steps"]))

    # Show chains with bottleneck members (steps > 50)
    print(f"\n  Orbit chains below {small_K} with bottleneck members (>50 steps):")
    bottleneck_chains = {}
    for root, members in sorted(chain_groups.items()):
        members.sort(key=lambda x: -x[1])
        if any(s > 50 for _, s in members):
            bottleneck_chains[root] = members
            print(f"    Chain rooted at {root} ({len(members)} members):")
            for n, s in members[:10]:
                exc = orbit_data[n]["excursion"]
                print(f"      n={n:3d}: {s:4d} steps, peak={orbit_data[n]['peak']:>6d}, "
                      f"excursion={exc:.1f}×")

    # ── Part B: Excursion ratio analysis ──────────────────────────────

    print("\n  Part B: Excursion ratios for n < 256")
    print("  " + "-" * 50)

    exc_data = []
    for n in range(2, 256):
        s, p = _collatz_orbit_info(np.int64(n))
        exc_data.append((n, int(s), int(p), p / n))

    # Sort by excursion ratio
    exc_data.sort(key=lambda x: -x[3])
    print(f"\n  Top 20 by excursion ratio:")
    print(f"  {'n':>5s} {'steps':>6s} {'peak':>10s} {'peak/n':>8s}")
    for n, s, p, exc in exc_data[:20]:
        print(f"  {n:5d} {s:6d} {p:10d} {exc:8.1f}")

    # ── Part C: The 27-chain in detail ────────────────────────────────

    print("\n  Part C: The 27-chain in detail")
    print("  " + "-" * 50)

    # Trace the orbit of 27 and identify all members < 64 it passes through
    orbit_27 = _trace_orbit(np.int64(27), 300)
    orbit_27_list = list(orbit_27)
    print(f"  Orbit of 27: {len(orbit_27_list)-1} steps, peak = {max(orbit_27_list)}")

    chain_members_below_64 = []
    for i, v in enumerate(orbit_27_list):
        if v < 64 and v > 1:
            remaining = len(orbit_27_list) - 1 - i
            chain_members_below_64.append((int(v), i, remaining))

    print(f"  Values < 64 visited during orbit of 27:")
    seen = set()
    for v, step, rem in chain_members_below_64:
        if v not in seen:
            print(f"    n={v:3d} at step {step:3d} ({rem:3d} remaining steps)")
            seen.add(v)

    # Entry value analysis: how many integers funnel through each chain member?
    print(f"\n  Entry-value census (K=64) for N={LIMIT:,}:")
    t0 = time.time()
    entry_vals_64, entry_steps_64 = _compute_entry_values(LIMIT, 64, 2000)
    print(f"    Computed in {time.time() - t0:.1f}s")

    # Count entries by value
    unique_ev, ev_counts = np.unique(entry_vals_64, return_counts=True)
    ev_dict = dict(zip(unique_ev.astype(int), ev_counts.astype(int)))

    # Show the 27-chain members and their entry frequencies
    chain_27_members = [27, 31, 41, 47, 54, 55, 62, 63]
    total_chain_27 = 0
    print(f"\n  Integers funneling through 27-chain members (K=64):")
    print(f"  {'entry':>6s} {'count':>12s} {'%':>7s} {'remaining':>10s} {'on 27-chain?':>13s}")
    for ev in sorted(unique_ev):
        ev = int(ev)
        if ev < 1 or ev >= 64:
            continue
        ct = ev_dict.get(ev, 0)
        if ct < 100:
            continue
        s = orbit_data.get(ev, {}).get("steps", 0) if ev < small_K else 0
        on_chain = "YES" if ev in chain_27_members else "no"
        pct = ct / LIMIT * 100
        print(f"  {ev:6d} {ct:12,} {pct:6.2f}% {s:10d} {on_chain:>13s}")
        if ev in chain_27_members:
            total_chain_27 += ct

    pct_chain = total_chain_27 / LIMIT * 100
    print(f"\n  Total through 27-chain: {total_chain_27:,} ({pct_chain:.1f}%)")

    # ── Part D: Larger-scale bottleneck census ────────────────────────

    print("\n  Part D: Bottleneck census (n < 1024, steps > 100)")
    print("  " + "-" * 50)

    bottleneck_values = []
    for n in range(2, 1024):
        s, p = _collatz_orbit_info(np.int64(n))
        if s > 100:
            bottleneck_values.append((n, int(s), int(p), p / n))

    bottleneck_values.sort(key=lambda x: -x[1])
    print(f"  {len(bottleneck_values)} values below 1024 with >100 steps")
    print(f"\n  Top 30:")
    print(f"  {'n':>5s} {'steps':>6s} {'peak':>10s} {'peak/n':>8s}")
    for n, s, p, exc in bottleneck_values[:30]:
        print(f"  {n:5d} {s:6d} {p:10d} {exc:8.1f}")

    # Check which are independent roots (not on orbit of a smaller bottleneck)
    print(f"\n  Independent bottleneck roots (not on orbit of smaller value with >100 steps):")
    bn_set = set(n for n, s, p, exc in bottleneck_values)
    independent_roots = []
    for n, s, p, exc in bottleneck_values:
        orbit = _trace_orbit(np.int64(n), 300)
        is_root = True
        for v in orbit[1:]:
            if int(v) in bn_set and int(v) < n:
                is_root = False
                break
        if is_root:
            independent_roots.append((n, s, p, exc))

    print(f"  {len(independent_roots)} independent roots:")
    for n, s, p, exc in independent_roots[:20]:
        # Count how many other bottleneck values are on this root's chain
        orbit = list(_trace_orbit(np.int64(n), 300))
        descendants = [v for v in bn_set if v > n and v in set(int(x) for x in orbit)]
        print(f"    n={n:5d}: {s:4d} steps, peak={p:>10d}, excursion={exc:.1f}×, "
              f"descendants={len(descendants)}")

    # ── Figure: 2×3 panels ────────────────────────────────────────────

    print("\n  Generating figure ...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Panel 1: Stopping times for n < 256, highlighting bottlenecks
    ax = axes[0, 0]
    ns = np.arange(2, 256)
    sts = np.array([_collatz_orbit_info(np.int64(n))[0] for n in ns])
    colors_st = np.where(sts > 100, "red", np.where(sts > 50, "orange", "steelblue"))
    ax.scatter(ns, sts, c=colors_st, s=8, alpha=0.7)
    for n in [27, 31, 41, 47]:
        s = _collatz_orbit_info(np.int64(n))[0]
        ax.annotate(str(n), (n, s), fontsize=7, color="red",
                    textcoords="offset points", xytext=(3, 3))
    ax.set_xlabel("n")
    ax.set_ylabel("Stopping time")
    ax.set_title("Stopping times for n < 256\n(red: >100, orange: >50)")
    ax.grid(alpha=0.2)

    # Panel 2: Excursion ratio for n < 256
    ax = axes[0, 1]
    excs = np.array([_collatz_orbit_info(np.int64(n))[1] / n for n in ns],
                    dtype=float)
    ax.scatter(ns, excs, s=8, c="steelblue", alpha=0.7)
    ax.set_yscale("log")
    for n in [27, 31, 54, 55]:
        exc = _collatz_orbit_info(np.int64(n))[1] / n
        ax.annotate(str(n), (n, exc), fontsize=7, color="red",
                    textcoords="offset points", xytext=(3, 3))
    ax.set_xlabel("n")
    ax.set_ylabel("Peak / n (excursion ratio)")
    ax.set_title("Excursion ratios for n < 256\n(n=27: 342×)")
    ax.grid(alpha=0.2)

    # Panel 3: The orbit of 27
    ax = axes[0, 2]
    orbit_plot = orbit_27_list[:120]
    ax.semilogy(range(len(orbit_plot)), orbit_plot, "b-", lw=0.8)
    ax.axhline(32, color="red", ls=":", lw=0.8, label="K=32")
    ax.axhline(64, color="orange", ls=":", lw=0.8, label="K=64")
    # Mark the bottleneck chain members
    for v, step, rem in chain_members_below_64:
        if v in chain_27_members and v not in {1}:
            ax.plot(step, v, "ro", ms=5)
            ax.annotate(str(v), (step, v), fontsize=6, color="red",
                        textcoords="offset points", xytext=(2, 5))
    ax.set_xlabel("Step")
    ax.set_ylabel("Trajectory value (log scale)")
    ax.set_title("Orbit of n=27 (111 steps)\nPeak = 9232")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)

    # Panel 4: Entry value distribution (K=64) colored by chain membership
    ax = axes[1, 0]
    ev_sorted_idx = np.argsort(-ev_counts)
    top_n_show = min(25, len(unique_ev))
    top_evs = unique_ev[ev_sorted_idx[:top_n_show]]
    top_cts = ev_counts[ev_sorted_idx[:top_n_show]]
    bar_colors = ["red" if int(ev) in chain_27_members else "steelblue"
                  for ev in top_evs]
    ax.bar(range(top_n_show), top_cts / LIMIT * 100, color=bar_colors, alpha=0.8)
    ax.set_xticks(range(top_n_show))
    ax.set_xticklabels([str(int(ev)) for ev in top_evs], rotation=45, fontsize=6)
    ax.set_xlabel("Entry value (first value < K=64)")
    ax.set_ylabel("Frequency (%)")
    ax.set_title("Entry values at K=64\n(red = 27-chain members)")
    ax.grid(alpha=0.2)

    # Panel 5: Stopping time conditional on entry through 27-chain vs not
    ax = axes[1, 1]
    bin_edges = np.arange(0, 600, 3)
    bc = (bin_edges[:-1] + bin_edges[1:]) / 2

    mask_chain = np.isin(entry_vals_64, chain_27_members)
    mask_other = ~mask_chain & (entry_vals_64 > 0)

    h_chain, _ = np.histogram(lengths_all[mask_chain], bins=bin_edges, density=True)
    h_other, _ = np.histogram(lengths_all[mask_other], bins=bin_edges, density=True)
    h_all, _ = np.histogram(lengths_all, bins=bin_edges, density=True)

    ax.plot(bc, h_all, "k-", lw=1.5, label="All integers")
    ax.plot(bc, h_other, "b--", lw=1.2,
            label=f"Non-chain ({(~mask_chain).sum()/LIMIT*100:.1f}%)")
    ax.plot(bc, h_chain, "r-", lw=1.2, alpha=0.8,
            label=f"27-chain ({mask_chain.sum()/LIMIT*100:.1f}%)")
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("Stopping-time distribution\nby 27-chain membership")
    ax.set_xlim(0, 500)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 6: Summary text
    ax = axes[1, 2]
    ax.axis("off")
    txt = "Experiment 36 — Funnel Anatomy\n"
    txt += "=" * 38 + "\n\n"
    txt += "The 27-chain:\n"
    txt += f"  n=27: 111 steps, peak 9232 (342×)\n"
    txt += f"  Orbit: 27→82→41→124→62→31→94→47→...\n"
    txt += f"  All values below 64 on this chain:\n"
    txt += f"  27, 31, 41, 47, 54, 55, 62, 63\n\n"
    txt += f"  Total funnel through chain: {pct_chain:.1f}%\n"
    txt += f"  of all N={LIMIT:,} integers\n\n"
    txt += f"Independent bottleneck roots\n"
    txt += f"(n<1024, steps>100):\n"
    for n, s, p, exc in independent_roots[:8]:
        txt += f"  n={n}: {s} steps, {exc:.0f}× exc.\n"
    txt += f"\nWhy 27?\n"
    txt += f"  27 = 3³ → 3(3³)+1 = 82\n"
    txt += f"  Odd→82→41→124→62→31→94→47\n"
    txt += f"  Every odd step multiplies by ~3/2\n"
    txt += f"  Seven consecutive odd-even pairs\n"
    txt += f"  push n from 27 to peak 9232\n"
    ax.text(0.02, 0.5, txt, fontsize=7.5, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 36 — Funnel anatomy: the 27-chain and "
                 "bottleneck structure near n = 1",
                 fontsize=12)
    plt.tight_layout()
    savefig("36_funnel_anatomy.png")

    results = {
        "chain_27_members": chain_27_members,
        "pct_chain_27": pct_chain,
        "total_chain_27": total_chain_27,
        "independent_roots": independent_roots,
        "entry_vals_64": entry_vals_64,
        "entry_steps_64": entry_steps_64,
    }
    print("\n  Exp 36 complete.")
    return results


# ═════════════════════════════════════════════════════════════════════════
# Experiment 37 — Threshold Sensitivity
# ═════════════════════════════════════════════════════════════════════════

def exp37_threshold_sensitivity(h):
    """
    Experiment 37 — Threshold sensitivity: how does the choice of
    threshold K affect the entry-value structure and the funnel's
    contribution to the stopping-time distribution?

    Part A: Vary K from 8 to 4096. For each K, compute entry values,
            count how many integers funnel through the top bottleneck,
            and measure the remaining-time variance across entry groups.
    Part B: For each K, compute the KL divergence of the discrete-stop
            Markov model (lookup when log(n) < log(K)) vs empirical.
    Part C: Identify the "optimal" K that minimizes Markov KL, and
            understand why.
    """
    print("\n" + "=" * 60)
    print("[Exp 37] Threshold sensitivity")
    print("=" * 60)

    LIMIT = h.limit
    lengths_all = h.lengths.astype(float)
    bin_edges = np.arange(0, 600, 3)
    bc = (bin_edges[:-1] + bin_edges[1:]) / 2
    emp_hist, _ = np.histogram(lengths_all, bins=bin_edges, density=True)

    # Precompute stopping times for values up to 4096
    max_K = 4096
    exact_stop = np.zeros(max_K + 1, dtype=np.int32)
    for n_small in range(2, max_K + 1):
        s, _ = _collatz_orbit_info(np.int64(n_small))
        exact_stop[n_small] = s

    # ── Part A & B: Vary threshold K ──────────────────────────────────

    thresholds = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]

    print("\n  Part A: Entry-value structure by threshold K")
    print("  " + "-" * 50)

    results_by_K = {}

    for K in thresholds:
        t0 = time.time()
        ev, es = _compute_entry_values(LIMIT, K, 2000)
        dt = time.time() - t0

        # Count entries
        unique_ev, ev_counts = np.unique(ev, return_counts=True)
        n_distinct = len(unique_ev[unique_ev > 0])

        # Remaining time stats
        remaining = lengths_all - es.astype(float)
        # Group by entry value, compute variance of means
        group_means = []
        top_ev = int(unique_ev[np.argmax(ev_counts)])
        top_ct = int(ev_counts.max())
        max_remaining = 0
        for i in range(len(unique_ev)):
            if ev_counts[i] >= 100:
                mask = ev == unique_ev[i]
                gm = remaining[mask].mean()
                group_means.append(gm)
                if remaining[mask].mean() > max_remaining:
                    max_remaining = remaining[mask].mean()

        var_of_means = np.var(group_means) if len(group_means) > 1 else 0
        range_of_means = (max(group_means) - min(group_means)) if len(group_means) > 1 else 0

        # Discrete-stop Markov simulation
        # Use empirical transition probabilities from the Phase 4 analysis
        p01 = 0.496012  # from Exp 32
        log_K = np.log(float(K))
        n_sim = min(LIMIT, 200_000)
        rng = np.random.default_rng(42)
        sim_disc = np.zeros(n_sim, dtype=np.int32)

        for i in range(n_sim):
            log_n = np.log(float(i + 1))
            if log_n <= 0:
                sim_disc[i] = 0
                continue
            state = (i + 1) & 1
            steps_walk = 0
            while log_n >= log_K and steps_walk < 2000:
                if state == 1:
                    log_n += np.log(3)
                    state = 0
                else:
                    log_n -= np.log(2)
                    state = 1 if rng.random() < p01 else 0
                steps_walk += 1
            approx_n = int(np.clip(np.exp(log_n), 1, K))
            approx_n = max(1, min(approx_n, K))
            if approx_n <= max_K:
                sim_disc[i] = steps_walk + exact_stop[approx_n]
            else:
                sim_disc[i] = steps_walk

        emp_sub = lengths_all[:n_sim]
        emp_h, _ = np.histogram(emp_sub, bins=bin_edges, density=True)
        disc_h, _ = np.histogram(sim_disc.astype(float), bins=bin_edges, density=True)
        mask_kl = (emp_h > 0) & (disc_h > 0)
        kl_disc = np.sum(emp_h[mask_kl] * np.log(emp_h[mask_kl] / disc_h[mask_kl])) * 3

        results_by_K[K] = {
            "n_distinct": n_distinct,
            "top_ev": top_ev,
            "top_ct": top_ct,
            "top_pct": top_ct / LIMIT * 100,
            "var_of_means": var_of_means,
            "range_of_means": range_of_means,
            "max_remaining": max_remaining,
            "kl_disc": kl_disc,
        }

        print(f"    K={K:5d}: {n_distinct:4d} distinct entries, "
              f"top={top_ev} ({top_ct/LIMIT*100:.1f}%), "
              f"range={range_of_means:.1f} steps, "
              f"KL={kl_disc:.4f} ({dt:.1f}s)")

    # Find optimal K
    best_K = min(results_by_K, key=lambda k: results_by_K[k]["kl_disc"])
    print(f"\n  Best threshold: K={best_K} (KL={results_by_K[best_K]['kl_disc']:.4f})")

    # Baseline: continuous Markov (K=1)
    rng_base = np.random.default_rng(42)
    sim_cont = np.zeros(min(LIMIT, 200_000), dtype=np.int32)
    n_sim_base = len(sim_cont)
    for i in range(n_sim_base):
        log_n = np.log(float(i + 1))
        if log_n <= 0:
            continue
        state = (i + 1) & 1
        steps_walk = 0
        while log_n > 0 and steps_walk < 2000:
            if state == 1:
                log_n += np.log(3)
                state = 0
            else:
                log_n -= np.log(2)
                state = 1 if rng_base.random() < p01 else 0
            steps_walk += 1
        sim_cont[i] = steps_walk

    cont_h, _ = np.histogram(sim_cont.astype(float), bins=bin_edges, density=True)
    mask_cont = (emp_h > 0) & (cont_h > 0)
    kl_cont = np.sum(emp_h[mask_cont] * np.log(emp_h[mask_cont] / cont_h[mask_cont])) * 3
    print(f"  Baseline continuous Markov: KL={kl_cont:.4f}")

    # ── Figure: 2×3 panels ────────────────────────────────────────────

    print("\n  Generating figure ...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Panel 1: KL vs threshold K
    ax = axes[0, 0]
    ks = sorted(results_by_K.keys())
    kls = [results_by_K[k]["kl_disc"] for k in ks]
    ax.semilogx(ks, kls, "bo-", lw=2, ms=8)
    ax.axhline(kl_cont, color="red", ls="--", lw=1, label=f"Continuous (KL={kl_cont:.4f})")
    ax.axvline(best_K, color="green", ls=":", lw=1, label=f"Best K={best_K}")
    ax.set_xlabel("Threshold K")
    ax.set_ylabel("KL(empirical || discrete Markov)")
    ax.set_title("Discrete-stop Markov KL vs threshold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 2: Number of distinct entry values vs K
    ax = axes[0, 1]
    n_distincts = [results_by_K[k]["n_distinct"] for k in ks]
    ax.semilogx(ks, n_distincts, "go-", lw=2, ms=8)
    ax.set_xlabel("Threshold K")
    ax.set_ylabel("Number of distinct entry values")
    ax.set_title("Entry value diversity vs threshold")
    ax.grid(alpha=0.2)

    # Panel 3: Range of group means vs K
    ax = axes[0, 2]
    ranges = [results_by_K[k]["range_of_means"] for k in ks]
    ax.semilogx(ks, ranges, "ro-", lw=2, ms=8)
    ax.set_xlabel("Threshold K")
    ax.set_ylabel("Range of mean remaining time")
    ax.set_title("Remaining-time heterogeneity vs threshold")
    ax.grid(alpha=0.2)

    # Panel 4: Stopping-time distributions for best-K discrete model vs empirical
    ax = axes[1, 0]
    # Recompute for best K
    rng_best = np.random.default_rng(42)
    log_K_best = np.log(float(best_K))
    sim_best = np.zeros(n_sim_base, dtype=np.int32)
    for i in range(n_sim_base):
        log_n = np.log(float(i + 1))
        if log_n <= 0:
            continue
        state = (i + 1) & 1
        steps_walk = 0
        while log_n >= log_K_best and steps_walk < 2000:
            if state == 1:
                log_n += np.log(3)
                state = 0
            else:
                log_n -= np.log(2)
                state = 1 if rng_best.random() < p01 else 0
            steps_walk += 1
        approx_n = int(np.clip(np.exp(log_n), 1, best_K))
        approx_n = max(1, min(approx_n, best_K))
        if approx_n <= max_K:
            sim_best[i] = steps_walk + exact_stop[approx_n]
        else:
            sim_best[i] = steps_walk

    best_h, _ = np.histogram(sim_best.astype(float), bins=bin_edges, density=True)
    ax.plot(bc, emp_h, "k-", lw=1.5, label="Empirical")
    ax.plot(bc, cont_h, "r--", lw=1, label=f"Continuous (KL={kl_cont:.4f})")
    ax.plot(bc, best_h, "b--", lw=1.5,
            label=f"Discrete K={best_K} (KL={results_by_K[best_K]['kl_disc']:.4f})")
    ax.set_xlim(0, 500)
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("Distribution comparison: best discrete model")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)

    # Panel 5: Top entry value share vs K
    ax = axes[1, 1]
    top_pcts = [results_by_K[k]["top_pct"] for k in ks]
    ax.semilogx(ks, top_pcts, "mo-", lw=2, ms=8)
    ax.set_xlabel("Threshold K")
    ax.set_ylabel("Top entry value share (%)")
    ax.set_title("Concentration at top entry value vs threshold")
    ax.grid(alpha=0.2)

    # Panel 6: Summary
    ax = axes[1, 2]
    ax.axis("off")
    txt = "Experiment 37 — Threshold Sensitivity\n"
    txt += "=" * 42 + "\n\n"
    txt += f"Baseline (continuous Markov):\n"
    txt += f"  KL = {kl_cont:.4f} nats\n\n"
    txt += f"Best threshold: K = {best_K}\n"
    txt += f"  KL = {results_by_K[best_K]['kl_disc']:.4f} nats\n"
    txt += f"  Improvement: {(kl_cont - results_by_K[best_K]['kl_disc'])/kl_cont*100:.1f}%\n\n"
    txt += f"{'K':>6s} {'KL':>7s} {'#entries':>8s} {'range':>6s}\n"
    txt += f"{'-'*6:>6s} {'-'*7:>7s} {'-'*8:>8s} {'-'*6:>6s}\n"
    for k in ks:
        r = results_by_K[k]
        txt += f"{k:6d} {r['kl_disc']:7.4f} {r['n_distinct']:8d} {r['range_of_means']:6.0f}\n"
    ax.text(0.02, 0.5, txt, fontsize=7.5, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 37 — Threshold sensitivity: optimal K for "
                 "discrete-stop Markov model",
                 fontsize=12)
    plt.tight_layout()
    savefig("37_threshold_sensitivity.png")

    results_by_K["baseline_kl"] = kl_cont
    results_by_K["best_K"] = best_K
    print("\n  Exp 37 complete.")
    return results_by_K


# ═════════════════════════════════════════════════════════════════════════
# Experiment 38 — Bottleneck Contribution to Bimodality
# ═════════════════════════════════════════════════════════════════════════

def exp38_bottleneck_bimodality(h, exp36_results):
    """
    Experiment 38 — Counterfactual: what would the distribution look
    like without the 27-chain bottleneck?

    Part A: Remove all integers that funnel through 27-chain members
            (entry values 27, 31, 41, 47, 54, 55, 62, 63 at K=64).
            Refit uni and bi-log-normal. Is the residual distribution
            still bimodal?
    Part B: Replace the 27-chain bottleneck with the median remaining
            time. This simulates "smoothing out" the bottleneck while
            keeping the same number of integers.
    Part C: Scale analysis: as N grows, does the bottleneck fraction
            change? Measure entry-value frequencies at multiple N.
    """
    print("\n" + "=" * 60)
    print("[Exp 38] Bottleneck contribution to bimodality")
    print("=" * 60)

    LIMIT = h.limit
    lengths_all = h.lengths.astype(float)
    bin_edges = np.arange(0, 600, 3)
    bc = (bin_edges[:-1] + bin_edges[1:]) / 2
    emp_hist, _ = np.histogram(lengths_all, bins=bin_edges, density=True)

    entry_vals_64 = exp36_results["entry_vals_64"]
    chain_27_members = exp36_results["chain_27_members"]

    # ── Part A: Counterfactual — remove 27-chain ──────────────────────

    print("\n  Part A: Remove 27-chain funneled integers")
    print("  " + "-" * 50)

    mask_chain = np.isin(entry_vals_64, chain_27_members)
    mask_other = ~mask_chain
    lengths_no_chain = lengths_all[mask_other]
    n_removed = mask_chain.sum()
    print(f"  Removed {n_removed:,} integers ({n_removed/LIMIT*100:.1f}%)")
    print(f"  Remaining: {len(lengths_no_chain):,}")

    h_no_chain, _ = np.histogram(lengths_no_chain, bins=bin_edges, density=True)

    # Fit uni and bi-log-normal
    try:
        p_uni_nc, _ = curve_fit(lognormal, bc, h_no_chain,
                                p0=[1.5, 5.0, 0.5], maxfev=5000)
        rss_uni_nc = np.sum((h_no_chain - lognormal(bc, *p_uni_nc)) ** 2)
    except Exception:
        p_uni_nc = np.array([1.5, 5.0, 0.5])
        rss_uni_nc = 1.0

    try:
        p_bi_nc, _ = curve_fit(double_lognormal, bc, h_no_chain,
                               p0=[1.5, 4.7, 0.3, 1.0, 5.5, 0.4], maxfev=5000)
        rss_bi_nc = np.sum((h_no_chain - double_lognormal(bc, *p_bi_nc)) ** 2)
    except Exception:
        p_bi_nc = np.array([1.5, 4.7, 0.3, 1.0, 5.5, 0.4])
        rss_bi_nc = 1.0

    n_nc = len(lengths_no_chain)
    bic_uni_nc = n_nc * np.log(rss_uni_nc / len(bc) + 1e-30) + 3 * np.log(n_nc)
    bic_bi_nc = n_nc * np.log(rss_bi_nc / len(bc) + 1e-30) + 6 * np.log(n_nc)
    delta_bic_nc = bic_bi_nc - bic_uni_nc

    # Compare with full dataset
    try:
        p_uni_all, _ = curve_fit(lognormal, bc, emp_hist,
                                 p0=[1.5, 5.0, 0.5], maxfev=5000)
        rss_uni_all = np.sum((emp_hist - lognormal(bc, *p_uni_all)) ** 2)
    except Exception:
        rss_uni_all = 1.0

    try:
        p_bi_all, _ = curve_fit(double_lognormal, bc, emp_hist,
                                p0=[1.5, 4.7, 0.3, 1.0, 5.5, 0.4], maxfev=5000)
        rss_bi_all = np.sum((emp_hist - double_lognormal(bc, *p_bi_all)) ** 2)
    except Exception:
        rss_bi_all = 1.0

    bic_uni_all = LIMIT * np.log(rss_uni_all / len(bc) + 1e-30) + 3 * np.log(LIMIT)
    bic_bi_all = LIMIT * np.log(rss_bi_all / len(bc) + 1e-30) + 6 * np.log(LIMIT)
    delta_bic_all = bic_bi_all - bic_uni_all

    still_bimodal = delta_bic_nc < -10
    print(f"  Full dataset: ΔBIC = {delta_bic_all:.1f}")
    print(f"  Without 27-chain: ΔBIC = {delta_bic_nc:.1f}")
    print(f"  Still bimodal after removal? {'YES' if still_bimodal else 'NO'}")

    # ── Part B: Counterfactual — smooth the bottleneck ────────────────

    print("\n  Part B: Smooth the bottleneck (replace with median remaining time)")
    print("  " + "-" * 50)

    # For 27-chain integers, replace their stopping time with entry_steps + median_remaining
    median_remaining_other = np.median(lengths_all[mask_other] -
                                       exp36_results["entry_steps_64"][mask_other].astype(float))
    lengths_smoothed = lengths_all.copy()
    lengths_smoothed[mask_chain] = (exp36_results["entry_steps_64"][mask_chain].astype(float) +
                                   median_remaining_other)

    h_smooth, _ = np.histogram(lengths_smoothed, bins=bin_edges, density=True)

    try:
        p_uni_sm, _ = curve_fit(lognormal, bc, h_smooth,
                                p0=[1.5, 5.0, 0.5], maxfev=5000)
        rss_uni_sm = np.sum((h_smooth - lognormal(bc, *p_uni_sm)) ** 2)
    except Exception:
        rss_uni_sm = 1.0

    try:
        p_bi_sm, _ = curve_fit(double_lognormal, bc, h_smooth,
                                p0=[1.5, 4.7, 0.3, 1.0, 5.5, 0.4], maxfev=5000)
        rss_bi_sm = np.sum((h_smooth - double_lognormal(bc, *p_bi_sm)) ** 2)
    except Exception:
        rss_bi_sm = 1.0

    bic_uni_sm = LIMIT * np.log(rss_uni_sm / len(bc) + 1e-30) + 3 * np.log(LIMIT)
    bic_bi_sm = LIMIT * np.log(rss_bi_sm / len(bc) + 1e-30) + 6 * np.log(LIMIT)
    delta_bic_sm = bic_bi_sm - bic_uni_sm

    still_bimodal_sm = delta_bic_sm < -10
    print(f"  Smoothed ΔBIC = {delta_bic_sm:.1f}")
    print(f"  Still bimodal after smoothing? {'YES' if still_bimodal_sm else 'NO'}")

    # ── Part C: Scale analysis ────────────────────────────────────────

    print("\n  Part C: Scale analysis — bottleneck fraction vs N")
    print("  " + "-" * 50)

    scale_Ns = [100_000, 500_000, 1_000_000, 5_000_000, 10_000_000]
    scale_results = []
    for N_test in scale_Ns:
        ev_test, _ = _compute_entry_values(N_test, 64, 2000)
        mask_chain_test = np.isin(ev_test, chain_27_members)
        pct = mask_chain_test.sum() / N_test * 100
        scale_results.append((N_test, pct))
        print(f"    N={N_test:>10,}: 27-chain = {pct:.2f}%")

    # ── Figure: 2×3 panels ────────────────────────────────────────────

    print("\n  Generating figure ...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Panel 1: Original vs no-chain distributions
    ax = axes[0, 0]
    ax.plot(bc, emp_hist, "k-", lw=1.5, label="Original")
    ax.plot(bc, h_no_chain, "b--", lw=1.5,
            label=f"Without 27-chain\n(ΔBIC={delta_bic_nc:.0f})")
    ax.set_xlim(0, 500)
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("Counterfactual: remove 27-chain")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 2: Original vs smoothed distributions
    ax = axes[0, 1]
    ax.plot(bc, emp_hist, "k-", lw=1.5, label="Original")
    ax.plot(bc, h_smooth, "r--", lw=1.5,
            label=f"Bottleneck smoothed\n(ΔBIC={delta_bic_sm:.0f})")
    ax.set_xlim(0, 500)
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density")
    ax.set_title("Counterfactual: smooth bottleneck")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 3: BIC comparison bar chart
    ax = axes[0, 2]
    scenarios = ["Full\ndataset", "Remove\n27-chain", "Smooth\nbottleneck"]
    dbics = [delta_bic_all, delta_bic_nc, delta_bic_sm]
    colors_bar = ["#CC6677" if d < -10 else "#4477AA" for d in dbics]
    bars = ax.bar(scenarios, dbics, color=colors_bar, alpha=0.8)
    ax.axhline(-10, color="red", ls=":", lw=1, label="ΔBIC = -10 threshold")
    ax.set_ylabel("ΔBIC (bimodal − unimodal)")
    ax.set_title("Bimodality strength across counterfactuals")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel 4: Scale analysis
    ax = axes[1, 0]
    ns_plot = [r[0] for r in scale_results]
    pcts_plot = [r[1] for r in scale_results]
    ax.semilogx(ns_plot, pcts_plot, "go-", lw=2, ms=8)
    ax.set_xlabel("N (dataset size)")
    ax.set_ylabel("27-chain fraction (%)")
    ax.set_title("Bottleneck fraction vs dataset size")
    ax.grid(alpha=0.2)

    # Panel 5: Difference (original - no-chain), showing where the chain contributes
    ax = axes[1, 1]
    diff = emp_hist - h_no_chain
    colors_diff = np.where(diff > 0, "#CC6677", "#4477AA")
    ax.bar(bc, diff, width=3, color=colors_diff, alpha=0.7)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("Stopping time")
    ax.set_ylabel("Density difference")
    ax.set_title("Where the 27-chain adds mass\n(red = chain adds, blue = chain removes)")
    ax.set_xlim(0, 500)
    ax.grid(alpha=0.2)

    # Panel 6: Summary
    ax = axes[1, 2]
    ax.axis("off")
    txt = "Experiment 38 — Bottleneck & Bimodality\n"
    txt += "=" * 42 + "\n\n"
    txt += "Counterfactual analysis:\n\n"
    txt += f"  Full dataset:     ΔBIC = {delta_bic_all:.0f}\n"
    txt += f"  Remove 27-chain:  ΔBIC = {delta_bic_nc:.0f}\n"
    txt += f"  Smooth bottleneck: ΔBIC = {delta_bic_sm:.0f}\n\n"
    txt += f"  Bimodal after removal?  {'YES' if still_bimodal else 'NO'}\n"
    txt += f"  Bimodal after smoothing? {'YES' if still_bimodal_sm else 'NO'}\n\n"
    txt += f"Conclusion:\n"
    if still_bimodal and still_bimodal_sm:
        txt += f"  The 27-chain bottleneck is NOT the\n"
        txt += f"  sole cause of bimodality. The bimodal\n"
        txt += f"  shape persists even without it.\n"
        txt += f"  The bottleneck contributes to but does\n"
        txt += f"  not create the second mode.\n"
    elif still_bimodal:
        txt += f"  Removal doesn't eliminate bimodality,\n"
        txt += f"  but smoothing does. The bottleneck\n"
        txt += f"  amplifies a pre-existing asymmetry.\n"
    else:
        txt += f"  Removing 27-chain eliminates bimodality!\n"
        txt += f"  The bottleneck IS the primary cause.\n"
    txt += f"\nScale stability:\n"
    for N_test, pct in scale_results:
        txt += f"  N={N_test:>10,}: {pct:.2f}%\n"
    ax.text(0.02, 0.5, txt, fontsize=7.5, fontfamily="monospace",
            transform=ax.transAxes, va="center")
    ax.set_title("Summary")

    plt.suptitle("Experiment 38 — Bottleneck contribution to bimodality: "
                 "counterfactual analysis",
                 fontsize=12)
    plt.tight_layout()
    savefig("38_bottleneck_bimodality.png")

    results = {
        "delta_bic_all": delta_bic_all,
        "delta_bic_no_chain": delta_bic_nc,
        "delta_bic_smoothed": delta_bic_sm,
        "still_bimodal_removal": still_bimodal,
        "still_bimodal_smoothed": still_bimodal_sm,
        "scale_results": scale_results,
    }
    print("\n  Exp 38 complete.")
    return results


# ═════════════════════════════════════════════════════════════════════════
# Numba helpers for Experiments 39–42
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
            if prev_val <= start_n and cur_val > start_n:
                upcross += 1
            prev_val = cur_val

        peaks[i] = max_val
        peak_steps[i] = max_step
        n_upcrossings[i] = upcross
        stopping_times[i] = step

    return peaks, peak_steps, n_upcrossings, stopping_times


# ═════════════════════════════════════════════════════════════════════════
# Experiment 39 — Spectral analysis of parity sequences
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

    max_len_for_fft = int(np.median(lengths[lengths > 0]))
    print(f"  FFT length (median seq length): {max_len_for_fft}")

    def mean_power_spectrum(mask, max_len):
        indices = np.where(mask)[0]
        n_freqs = max_len // 2 + 1
        accum = np.zeros(n_freqs)
        count = 0
        for idx in indices:
            L = int(seq_lengths[idx])
            if L < 4:
                continue
            seq = parity[idx, :L].astype(np.float64)
            seq = seq - seq.mean()
            ft = np.fft.rfft(seq, n=L)
            ps = np.abs(ft) ** 2 / L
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

    eps = np.percentile(ps_fast[ps_fast > 0], 1) if (ps_fast > 0).any() else 1e-10
    spectral_ratio = ps_slow / np.maximum(ps_fast, eps)

    diff = np.abs(ps_slow - ps_fast)
    diff[0] = 0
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
        indices = np.where(mask)[0]
        acf_accum = np.zeros(max_lag + 1)
        count = 0
        for idx in indices:
            L = int(seq_lengths[idx])
            if L < max_lag + 2:
                continue
            par = parity[idx, :L].astype(np.float64)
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

    lam2 = 0.56
    lags = np.arange(max_lag + 1)
    acf_markov = lam2 ** lags

    for lag_check in [5, 10, 20]:
        markov_val = lam2 ** lag_check
        print(f"  Lag {lag_check:2d}: fast ACF={acf_fast[lag_check]:.4f}, "
              f"slow ACF={acf_slow[lag_check]:.4f}, Markov={markov_val:.4f}")

    # ── Part C: Phase at f* vs stopping time ──────────────────

    print("\n  Part C: Phase at f* vs stopping time")
    print("  " + "-" * 50)

    phases = np.full(small, np.nan)
    for i in range(small):
        L = int(seq_lengths[i])
        if L < 4:
            continue
        seq = parity[i, :L].astype(np.float64)
        seq = seq - seq.mean()
        ft = np.fft.rfft(seq, n=L)
        freq_resolution = 0.5 / (len(ft) - 1) if len(ft) > 1 else 1.0
        k_star = int(round(f_star / freq_resolution))
        k_star = min(k_star, len(ft) - 1)
        phases[i] = np.angle(ft[k_star])

    valid = ~np.isnan(phases)
    phases_valid = phases[valid]
    lengths_valid = lengths[valid]
    fast_label_valid = fast_mask[valid].astype(float)

    rpb, pval_rpb = pointbiserialr(fast_label_valid, phases_valid)
    print(f"  Point-biserial r(phase, fast/slow) = {rpb:.4f}, p = {pval_rpb:.2e}")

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

    ax = axes[0, 0]
    ax.semilogy(freqs[1:], ps_fast[1:], 'b-', alpha=0.7, lw=0.8, label=f'Fast (n={cnt_fast:,})')
    ax.semilogy(freqs[1:], ps_slow[1:], 'r-', alpha=0.7, lw=0.8, label=f'Slow (n={cnt_slow:,})')
    ax.axvline(f_star, color='green', ls='--', alpha=0.5, label=f'f* = {f_star:.3f}')
    ax.fill_between(freqs[1:], ps_fast[1:], ps_slow[1:], alpha=0.15, color='purple')
    ax.set_xlabel('Normalized frequency')
    ax.set_ylabel('Mean power spectral density')
    ax.set_title('A. Mean power spectra: fast vs slow')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    ax.plot(freqs[1:], spectral_ratio[1:], 'k-', lw=0.8)
    ax.axhline(1.0, color='gray', ls=':', alpha=0.5)
    ax.axvline(f_star, color='green', ls='--', alpha=0.5, label=f'f* = {f_star:.3f}')
    ax.set_xlabel('Normalized frequency')
    ax.set_ylabel('Spectral ratio (slow / fast)')
    ax.set_title('B. Spectral ratio with demon frequency f*')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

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

    ax = axes[1, 1]
    valid_finite = np.isfinite(phases_valid) & np.isfinite(lengths_valid)
    hb = ax.hexbin(phases_valid[valid_finite], lengths_valid[valid_finite],
                   gridsize=40, cmap='inferno', mincnt=1)
    plt.colorbar(hb, ax=ax, label='Count')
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
# Experiment 40 — Local drift rate vs orbit height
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

    h_small = CollatzHistogram(small).compute()
    lengths = h_small.lengths[:small].astype(float)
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

    n_bins = 50
    all_valid = log_vals[np.isfinite(log_vals)]
    log_min, log_max = np.percentile(all_valid, [1, 99])
    bin_edges_d = np.linspace(log_min, log_max, n_bins + 1)
    bin_centers_d = 0.5 * (bin_edges_d[:-1] + bin_edges_d[1:])

    drift_sum_all = np.zeros(n_bins)
    drift_count_all = np.zeros(n_bins)
    drift_sum_fast = np.zeros(n_bins)
    drift_count_fast = np.zeros(n_bins)
    drift_sum_slow = np.zeros(n_bins)
    drift_count_slow = np.zeros(n_bins)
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

    p_odd = np.log(2) / (np.log(2) + np.log(3))
    markov_drift = p_odd * np.log(3) + (1 - p_odd) * (-np.log(2))
    print(f"  Markov constant drift/step = {markov_drift:.4f}")
    print(f"  p_odd (Markov) = {p_odd:.4f}")

    valid_bins = drift_count_all > 100
    max_dev_idx = 0
    drift_dev = np.zeros(n_bins)
    if valid_bins.any():
        drift_dev = drift_mean_all - markov_drift
        max_dev_idx = np.nanargmax(np.where(valid_bins, drift_dev, -np.inf))
        print(f"  Max positive drift deviation at log(n) = {bin_centers_d[max_dev_idx]:.2f}")
        print(f"    drift = {drift_mean_all[max_dev_idx]:.4f} vs Markov = {markov_drift:.4f}")
        print(f"    deviation = {drift_dev[max_dev_idx]:.4f}")

    # ── Part B: Drift by fast/slow ─────────────────────────────

    print("\n  Part B: Drift by fast vs slow")
    print("  " + "-" * 50)

    both_valid = (drift_count_fast > 50) & (drift_count_slow > 50)
    mean_diff = 0.0
    max_diff_local = 0.0
    if both_valid.any():
        diff_fs = drift_mean_slow[both_valid] - drift_mean_fast[both_valid]
        max_diff_local = np.nanmax(np.abs(diff_fs))
        mean_diff = np.nanmean(diff_fs)
        print(f"  Mean drift difference (slow - fast): {mean_diff:.5f}")
        print(f"  Max |drift difference|: {max_diff_local:.5f}")

    # ── Part C: Dwell time per height band ─────────────────────

    print("\n  Part C: Dwell time per height band")
    print("  " + "-" * 50)

    n_fast = fast_mask.sum()
    n_slow = slow_mask.sum()
    dwell_fast_norm = dwell_fast / max(n_fast, 1)
    dwell_slow_norm = dwell_slow / max(n_slow, 1)

    dwell_ratio = dwell_slow_norm / np.maximum(dwell_fast_norm, 1e-10)
    sticky_idx = np.nanargmax(np.where(dwell_fast_norm > 0.1, dwell_ratio, 0))
    print(f"  Stickiest band for slow orbits: log(n) ≈ {bin_centers_d[sticky_idx]:.2f}")
    print(f"    dwell ratio (slow/fast) = {dwell_ratio[sticky_idx]:.2f}")
    print(f"    slow mean steps/orbit in band: {dwell_slow_norm[sticky_idx]:.2f}")
    print(f"    fast mean steps/orbit in band: {dwell_fast_norm[sticky_idx]:.2f}")

    # ── Figure ─────────────────────────────────────────────────

    print("\n  Generating figure...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    ax = axes[0, 0]
    valid_a = drift_count_all > 100
    ax.plot(bin_centers_d[valid_a], drift_mean_all[valid_a], 'k-o', ms=3, lw=1.2,
            label='Empirical drift')
    ax.axhline(markov_drift, color='red', ls='--', lw=1.5,
               label=f'Markov constant = {markov_drift:.4f}')
    ax.axhline(0, color='gray', ls=':', alpha=0.5)
    ax.fill_between(bin_centers_d[valid_a], markov_drift, drift_mean_all[valid_a],
                    alpha=0.2, color='orange')
    ax.set_xlabel('log(n)')
    ax.set_ylabel('Mean Δlog(n) per step')
    ax.set_title('A. Local drift rate vs orbit height')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    vf = drift_count_fast > 50
    vs = drift_count_slow > 50
    ax.plot(bin_centers_d[vf], drift_mean_fast[vf], 'b-o', ms=3, lw=1, label='Fast', alpha=0.8)
    ax.plot(bin_centers_d[vs], drift_mean_slow[vs], 'r-o', ms=3, lw=1, label='Slow', alpha=0.8)
    ax.axhline(markov_drift, color='gray', ls='--', lw=1, alpha=0.5, label='Markov')
    ax.axhline(0, color='gray', ls=':', alpha=0.3)
    ax.set_xlabel('log(n)')
    ax.set_ylabel('Mean Δlog(n) per step')
    ax.set_title('B. Local drift: fast vs slow orbits')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    ax = axes[1, 0]
    width = (bin_edges_d[1] - bin_edges_d[0]) * 0.4
    ax.bar(bin_centers_d - width/2, dwell_fast_norm, width=width, color='blue',
           alpha=0.6, label='Fast')
    ax.bar(bin_centers_d + width/2, dwell_slow_norm, width=width, color='red',
           alpha=0.6, label='Slow')
    ax.set_xlabel('log(n)')
    ax.set_ylabel('Mean steps per orbit in band')
    ax.set_title('C. Dwell time per height band')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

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
            f"Max drift deviation: log(n) ≈ {bin_centers_d[max_dev_idx]:.2f}",
            f"  drift = {drift_mean_all[max_dev_idx]:.4f} (Δ = {drift_dev[max_dev_idx]:+.4f})",
        ]
    if both_valid.any():
        lines += [
            f"Mean drift diff (slow−fast) = {mean_diff:+.5f}",
            f"Max |drift diff| = {max_diff_local:.5f}",
        ]
    lines += [
        "",
        f"Stickiest band: log(n) ≈ {bin_centers_d[sticky_idx]:.2f}",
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
        "sticky_band_log": bin_centers_d[sticky_idx],
        "sticky_dwell_ratio": dwell_ratio[sticky_idx],
    }
    if valid_bins.any():
        results["max_dev_log"] = bin_centers_d[max_dev_idx]
        results["max_dev_value"] = drift_dev[max_dev_idx]
    if both_valid.any():
        results["mean_drift_diff_slow_fast"] = mean_diff
        results["max_abs_drift_diff"] = max_diff_local

    print("\n  Exp 40 complete.")
    return results


# ═════════════════════════════════════════════════════════════════════════
# Experiment 41 — Orbit topology bifurcation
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

    h_small = CollatzHistogram(small).compute()
    lengths = h_small.lengths[:small].astype(float)
    fast_mask = lengths < crossover
    slow_mask = lengths >= crossover
    n_fast = fast_mask.sum()
    n_slow = slow_mask.sum()
    print(f"  Crossover = {crossover}: fast = {n_fast:,}, slow = {n_slow:,}")

    print("  Computing orbit features...")
    t0 = time.time()
    peaks, peak_steps, n_upcrossings, stopping_times = _compute_orbit_features(small, MAX_STEPS)
    print(f"  Done in {time.time() - t0:.1f}s")

    start_vals = np.arange(1, small + 1, dtype=np.float64)
    excursion_ratio = peaks / start_vals
    log_peak = np.log(np.maximum(peaks, 1.0))

    # ── Part A: Peak height vs stopping time ───────────────────

    print("\n  Part A: Peak height vs stopping time")
    print("  " + "-" * 50)

    log_peak_valid = log_peak[log_peak > 0]
    hist_lp, bin_edges_lp = np.histogram(log_peak_valid, bins=80)
    bin_centers_lp = 0.5 * (bin_edges_lp[:-1] + bin_edges_lp[1:])

    hist_smooth = gaussian_filter1d(hist_lp.astype(float), sigma=2)
    local_max_idx = []
    for k in range(1, len(hist_smooth) - 1):
        if hist_smooth[k] > hist_smooth[k-1] and hist_smooth[k] > hist_smooth[k+1]:
            local_max_idx.append(k)
    n_modes = len(local_max_idx)
    print(f"  log(peak) histogram modes found: {n_modes}")
    for idx in local_max_idx:
        print(f"    mode at log(peak) ≈ {bin_centers_lp[idx]:.2f}")

    corr_peak_stop = np.corrcoef(log_peak, lengths)[0, 1]
    print(f"  Pearson r(log_peak, stopping_time) = {corr_peak_stop:.4f}")

    # ── Part B: Excursion ratio as classifier ──────────────────

    print("\n  Part B: Excursion ratio as classifier")
    print("  " + "-" * 50)

    log_excursion = np.log(np.maximum(excursion_ratio, 1e-10))
    exc_fast = log_excursion[fast_mask]
    exc_slow = log_excursion[slow_mask]

    grand_mean = log_excursion.mean()
    ss_between = n_fast * (exc_fast.mean() - grand_mean)**2 + \
                 n_slow * (exc_slow.mean() - grand_mean)**2
    ss_total = np.sum((log_excursion - grand_mean)**2)
    eta_sq = ss_between / ss_total if ss_total > 0 else 0
    print(f"  η² of log(excursion_ratio) on fast/slow = {eta_sq:.4f}")
    print(f"  Mean log(exc) fast = {exc_fast.mean():.3f}, slow = {exc_slow.mean():.3f}")

    pooled_std = np.sqrt(((n_fast - 1) * exc_fast.std()**2 + (n_slow - 1) * exc_slow.std()**2)
                         / (n_fast + n_slow - 2))
    cohens_d = (exc_slow.mean() - exc_fast.mean()) / pooled_std if pooled_std > 0 else 0
    print(f"  Cohen's d = {cohens_d:.3f}")

    # ── Part C: Orbit shape clustering ─────────────────────────

    print("\n  Part C: Orbit shape clustering")
    print("  " + "-" * 50)

    rel_peak_pos = peak_steps.astype(float) / np.maximum(stopping_times.astype(float), 1.0)

    print(f"  Mean relative peak position: fast = {rel_peak_pos[fast_mask].mean():.3f}, "
          f"slow = {rel_peak_pos[slow_mask].mean():.3f}")
    print(f"  Mean n_upcrossings: fast = {n_upcrossings[fast_mask].mean():.2f}, "
          f"slow = {n_upcrossings[slow_mask].mean():.2f}")

    gm_rpp = rel_peak_pos.mean()
    ss_b_rpp = n_fast * (rel_peak_pos[fast_mask].mean() - gm_rpp)**2 + \
               n_slow * (rel_peak_pos[slow_mask].mean() - gm_rpp)**2
    ss_t_rpp = np.sum((rel_peak_pos - gm_rpp)**2)
    eta_sq_rpp = ss_b_rpp / ss_t_rpp if ss_t_rpp > 0 else 0
    print(f"  η² of relative_peak_position on fast/slow = {eta_sq_rpp:.4f}")

    # ── Figure ─────────────────────────────────────────────────

    print("\n  Generating figure...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    ax = axes[0, 0]
    hb = ax.hexbin(log_peak, lengths, gridsize=60, cmap='inferno', mincnt=1)
    plt.colorbar(hb, ax=ax, label='Count')
    ax.set_xlabel('log(peak)')
    ax.set_ylabel('Stopping time')
    ax.set_title(f'A. Peak height vs stopping time (r={corr_peak_stop:.3f})')
    ax.grid(alpha=0.2)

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

    ax = axes[1, 0]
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
# Experiment 42 — Commitment point analysis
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

    h_small = CollatzHistogram(small).compute()
    lengths = h_small.lengths[:small].astype(float)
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

    log3 = np.log(3)
    log2 = np.log(2)
    drift_per_step = parity.astype(np.float64) * (log3 + log2) - log2
    cum_drift = np.cumsum(drift_per_step, axis=1)

    is_slow = slow_mask.astype(np.int32)

    p_slow = n_slow / small
    p_fast = n_fast / small
    H_base = -(p_fast * np.log2(max(p_fast, 1e-15)) + p_slow * np.log2(max(p_slow, 1e-15)))
    print(f"  Base entropy H(fast/slow) = {H_base:.4f} bits")

    max_step = 100

    # ── Part A: Running prediction accuracy ────────────────────

    print("\n  Part A: Running prediction accuracy")
    print("  " + "-" * 50)

    accuracies = np.zeros(max_step)
    for j in range(max_step):
        valid = seq_lengths > j
        if valid.sum() < 100:
            accuracies[j] = np.nan
            continue
        drift_j = cum_drift[valid, j]
        label_j = is_slow[valid]
        thresh = np.median(drift_j)
        pred = (drift_j < thresh).astype(np.int32)
        acc1 = (pred == label_j).mean()
        acc2 = (1 - pred == label_j).mean()
        accuracies[j] = max(acc1, acc2)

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

        percentiles = np.linspace(0, 100, n_drift_bins + 1)
        bin_edges_e = np.percentile(drift_j, percentiles)
        bin_edges_e[-1] += 1e-10
        bin_idx = np.digitize(drift_j, bin_edges_e) - 1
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

    top5_idx = np.argsort(delta_H)[::-1][:5]
    print("  Top 5 most informative steps:")
    for rank, idx in enumerate(top5_idx):
        print(f"    #{rank+1}: step {idx}, ΔH = {delta_H[idx]:.5f} bits")

    print("\n  Typical orbit height at informative steps:")
    for idx in top5_idx[:3]:
        valid = seq_lengths > idx
        if valid.sum() == 0:
            continue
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

    ax = axes[1, 0]
    colors_bar = ['red' if idx in top5_idx else 'steelblue' for idx in range(max_step)]
    ax.bar(steps, delta_H, color=colors_bar, width=1.0, alpha=0.7)
    ax.set_xlabel('Step j')
    ax.set_ylabel('ΔH (bits)')
    ax.set_title('C. Marginal information gain per step')
    ax.grid(alpha=0.2)
    for idx in top5_idx[:3]:
        ax.annotate(f'step {idx}', xy=(idx, delta_H[idx]),
                    xytext=(idx + 5, delta_H[idx]),
                    fontsize=7, arrowprops=dict(arrowstyle='->', color='gray'))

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
# Experiment 43 — Synthetic Walk Feature Ablation
# ═════════════════════════════════════════════════════════════════════════

# ── Numba walk kernels for Exp 43 ──────────────────────────────────────

@njit(parallel=True)
def _walk43_baseline(heights, parities, p01, log2, log3, max_steps):
    n = len(heights)
    fpt = np.zeros(n, dtype=np.int32)
    for i in prange(n):
        h = heights[i]
        state = parities[i]
        steps = 0
        while h > 0 and steps < max_steps:
            if state == 1:
                h += log3
                state = 0
            else:
                h -= log2
                state = 1 if np.random.random() < p01 else 0
            steps += 1
        fpt[i] = steps
    return fpt

@njit(parallel=True)
def _walk43_symmetric(heights, q_up, d_sym, max_steps):
    n = len(heights)
    fpt = np.zeros(n, dtype=np.int32)
    for i in prange(n):
        h = heights[i]
        steps = 0
        while h > 0 and steps < max_steps:
            if np.random.random() < q_up:
                h += d_sym
            else:
                h -= d_sym
            steps += 1
        fpt[i] = steps
    return fpt

@njit(parallel=True)
def _walk43_constant_height(n_walks, h0, p01, log2, log3, max_steps):
    fpt = np.zeros(n_walks, dtype=np.int32)
    for i in prange(n_walks):
        h = h0
        state = 1 if np.random.random() < 0.5 else 0
        steps = 0
        while h > 0 and steps < max_steps:
            if state == 1:
                h += log3
                state = 0
            else:
                h -= log2
                state = 1 if np.random.random() < p01 else 0
            steps += 1
        fpt[i] = steps
    return fpt

@njit(parallel=True)
def _walk43_iid(heights, p_odd, log2, log3, max_steps):
    n = len(heights)
    fpt = np.zeros(n, dtype=np.int32)
    for i in prange(n):
        h = heights[i]
        steps = 0
        while h > 0 and steps < max_steps:
            if np.random.random() < p_odd:
                h += log3
            else:
                h -= log2
            steps += 1
        fpt[i] = steps
    return fpt

@njit(parallel=True)
def _walk43_equal_steps(heights, p01, log2, log32, max_steps):
    n = len(heights)
    fpt = np.zeros(n, dtype=np.int32)
    for i in prange(n):
        h = heights[i]
        moves = 0
        while h > 0 and moves < max_steps:
            if np.random.random() < p01:
                h += log32
            else:
                h -= log2
            moves += 1
        fpt[i] = moves
    return fpt

@njit(parallel=True)
def _walk43_count_moves(heights, parities, p01, log2, log3, max_steps):
    n = len(heights)
    fpt = np.zeros(n, dtype=np.int32)
    for i in prange(n):
        h = heights[i]
        state = parities[i]
        moves = 0
        steps = 0
        while h > 0 and steps < max_steps:
            if state == 1:
                h += log3
                state = 0
            else:
                h -= log2
                state = 1 if np.random.random() < p01 else 0
                moves += 1
            steps += 1
        fpt[i] = moves
    return fpt

@njit(parallel=True)
def _walk43_pure_srw(n_walks, h0, q_up, d_sym, max_steps):
    fpt = np.zeros(n_walks, dtype=np.int32)
    for i in prange(n_walks):
        h = h0
        steps = 0
        while h > 0 and steps < max_steps:
            if np.random.random() < q_up:
                h += d_sym
            else:
                h -= d_sym
            steps += 1
        fpt[i] = steps
    return fpt


def _bic43(y_obs, y_pred, k):
    rss = np.sum((y_obs - y_pred) ** 2)
    n = len(y_obs)
    if rss <= 0:
        return np.inf
    return n * np.log(rss / n) + k * np.log(n)


def _fit_and_bic43(bin_centers, hist_density):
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
            b = _bic43(y, lognormal(x, *p), 3)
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
            b = _bic43(y, double_lognormal(x, *p), 6)
            if b < best_bi:
                best_bi, popt_bi = b, p
        except Exception:
            pass
    bic_bi = best_bi

    delta = bic_bi - bic_uni
    return bic_uni, bic_bi, delta, popt_uni, popt_bi


def exp43_synthetic_walks(n_walks=1_000_000, n_universe=10_000_000):
    """
    Experiment 43 — Synthetic Walk Feature Ablation

    Seven variants of the Exp 32 Markov random-walk model, each toggling one
    Collatz-specific feature on/off.  For each: histogram → fit uni/bi-lognormal
    → ΔBIC → bimodal?
    """
    print("\n" + "=" * 60)
    print("[Exp 43] Synthetic Walk Feature Ablation")
    print("=" * 60)

    # Exp 32 parameters
    p00 = 0.4938;  p01 = 0.5062
    log2 = np.log(2);  log3 = np.log(3);  log32 = np.log(1.5)
    max_steps = 5000

    drift_move = p00 * (-log2) + p01 * log32
    var_move = p00 * log2**2 + p01 * log32**2 - drift_move**2
    steps_per_move = p00 * 1 + p01 * 2
    drift_step = drift_move / steps_per_move
    var_step = var_move / steps_per_move - drift_move**2 * (steps_per_move - 1) / steps_per_move**2
    d_sym = np.sqrt(abs(var_step) + drift_step**2)
    q_up = 0.5 + drift_step / (2 * d_sym)
    p_odd_iid = (drift_step + log2) / (log3 + log2)

    print(f"  {n_walks:,} walks per variant, 7 variants")
    print(f"  p00={p00:.4f}  p01={p01:.4f}  drift/step={drift_step:.6f}")
    print(f"  Symmetric: d={d_sym:.4f}  q_up={q_up:.4f}")
    print(f"  IID: p_odd={p_odd_iid:.4f}")

    rng = np.random.default_rng(43)

    def sample_starts():
        ns = rng.integers(1, n_universe + 1, size=n_walks)
        return np.log(ns.astype(float)), (ns & 1).astype(np.int32)

    h0 = np.log(n_universe / 2.0)

    # Build variant list: (name, fpt_array)
    variant_defs = [
        "Baseline (Exp 32 Markov)",
        "Symmetric steps",
        "Constant height",
        "IID (no memory)",
        "Equal step counts",
        "Count moves",
        "Pure SRW (null)",
    ]

    variant_fpts = []
    for idx, name in enumerate(variant_defs):
        print(f"\n  Variant {idx}: {name} ...")
        if idx == 0:
            heights, parities = sample_starts()
            fpt = _walk43_baseline(heights, parities, p01, log2, log3, max_steps)
        elif idx == 1:
            heights, _ = sample_starts()
            fpt = _walk43_symmetric(heights, q_up, d_sym, max_steps)
        elif idx == 2:
            fpt = _walk43_constant_height(n_walks, h0, p01, log2, log3, max_steps)
        elif idx == 3:
            heights, _ = sample_starts()
            fpt = _walk43_iid(heights, p_odd_iid, log2, log3, max_steps)
        elif idx == 4:
            heights, _ = sample_starts()
            fpt = _walk43_equal_steps(heights, p01, log2, log32, max_steps)
        elif idx == 5:
            heights, parities = sample_starts()
            fpt = _walk43_count_moves(heights, parities, p01, log2, log3, max_steps)
        elif idx == 6:
            fpt = _walk43_pure_srw(n_walks, h0, q_up, d_sym, max_steps)

        fpt_clean = fpt[fpt > 0].astype(float)
        print(f"    N={len(fpt_clean):,}  mean={np.mean(fpt_clean):.1f}  "
              f"median={np.median(fpt_clean):.0f}  std={np.std(fpt_clean):.1f}")
        variant_fpts.append(fpt_clean)

    # Fit and collect results
    results = []
    for idx, (name, fpt) in enumerate(zip(variant_defs, variant_fpts)):
        lo, hi = np.percentile(fpt, [0.5, 99.5])
        n_bins = min(200, max(50, int((hi - lo) / 3)))
        bin_edges = np.linspace(lo, hi, n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        hist, _ = np.histogram(fpt, bins=bin_edges, density=True)

        bic_uni, bic_bi, delta, popt_uni, popt_bi = _fit_and_bic43(bin_centers, hist)
        bimodal = delta < -10
        tag = "BIMODAL" if bimodal else "unimodal"
        print(f"    V{idx} {name:<26s}  BIC_uni={bic_uni:.1f}  BIC_bi={bic_bi:.1f}  "
              f"ΔBIC={delta:.1f}  → {tag}")
        results.append(dict(idx=idx, name=name, fpt=fpt,
                            bin_centers=bin_centers, bin_edges=bin_edges, hist=hist,
                            bic_uni=bic_uni, bic_bi=bic_bi, delta=delta,
                            bimodal=bimodal, popt_uni=popt_uni, popt_bi=popt_bi))

    # ── Figure: 2×4 ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes_flat = axes.flatten()

    for r in results:
        ax = axes_flat[r["idx"]]
        x = r["bin_centers"]
        ax.bar(x, r["hist"], width=x[1] - x[0], alpha=0.5, color="steelblue",
               label="Histogram")
        x_fit = np.linspace(x[0], x[-1], 500)
        if r["popt_uni"] is not None:
            ax.plot(x_fit, lognormal(x_fit, *r["popt_uni"]),
                    "g--", lw=1.5, label="Uni-LN")
        if r["popt_bi"] is not None:
            ax.plot(x_fit, double_lognormal(x_fit, *r["popt_bi"]),
                    "r-", lw=1.5, label="Bi-LN")
        tag = "BIMODAL" if r["bimodal"] else "unimodal"
        ax.set_title(f"V{r['idx']}: {r['name']}", fontsize=9)
        ax.text(0.97, 0.95, f"ΔBIC={r['delta']:.1f}\n{tag}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3",
                          fc="lightsalmon" if r["bimodal"] else "lightyellow",
                          alpha=0.8))
        ax.set_xlabel("FPT", fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        ax.tick_params(labelsize=7)
        if r["idx"] == 0:
            ax.legend(fontsize=7, loc="upper left")

    # Panel 8: summary table
    ax = axes_flat[7]
    ax.axis("off")
    lines = ["Variant  Feature toggled          ΔBIC    Result",
             "───────  ──────────────────────  ──────  ────────"]
    for r in results:
        tag = "BIMODAL" if r["bimodal"] else "unimodal"
        lines.append(f"  {r['idx']}      {r['name']:<24s} {r['delta']:>7.1f}  {tag}")
    lines.append("")
    lines.append(f"Threshold: ΔBIC < -10 = bimodal")
    lines.append(f"N = {n_walks:,} walks per variant")
    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            va="top", ha="left", fontsize=9, family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", fc="lightyellow", alpha=0.9))
    ax.set_title("Summary", fontsize=10)

    plt.suptitle("Experiment 43 — Synthetic Walk Feature Ablation",
                 fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    savefig("43_synthetic_walks.png")

    # Console summary
    print("\n" + "=" * 60)
    print("  Summary: ΔBIC per variant")
    print("=" * 60)
    for r in results:
        tag = "** BIMODAL **" if r["bimodal"] else "   unimodal  "
        print(f"    V{r['idx']}  {r['name']:<26s}  ΔBIC = {r['delta']:>8.1f}  {tag}")
    print("=" * 60)

    return {r["name"]: {"delta_bic": r["delta"], "bimodal": r["bimodal"]} for r in results}


# ═════════════════════════════════════════════════════════════════════════
# Experiment 44 — Coupled HMM Simulation
# ═════════════════════════════════════════════════════════════════════════

_E44_K_VALUES    = [1, 2, 3, 4, 5]
_E44_MAX_STEPS   = 5000
_E44_PARITY_LIM  = 200_000
_E44_PARITY_MAXL = 600
_E44_BURST_WINS  = np.array([10, 20, 50, 100], dtype=np.int32)
_E44_LOG2 = np.log(2.0)
_E44_LOG3 = np.log(3.0)


def _bic44(y_obs, y_pred, k):
    rss = np.sum((y_obs - y_pred) ** 2)
    n = len(y_obs)
    if rss <= 0:
        return np.inf
    return n * np.log(rss / n) + k * np.log(n)


def _fit_and_bic44(bin_centers, hist_density):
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

    delta = best_bi - best_uni
    return best_uni, best_bi, delta, popt_uni, popt_bi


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
            state = ((state << 1) | int(parity[i, j])) & mask
        for j in range(k, L):
            new_state = ((state << 1) | int(parity[i, j])) & mask
            trans[state, new_state] += 1
            state = new_state
    return trans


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
                    p_odd_table, k, log2, log3, max_steps, burst_windows):
    n = len(heights_a)
    n_bw = len(burst_windows)
    mask = (1 << k) - 1
    fpt_a = np.zeros(n, dtype=np.int32)
    fpt_b = np.zeros(n, dtype=np.int32)
    merge_step = np.full(n, -1, dtype=np.int32)
    burst_a = np.zeros((n, n_bw), dtype=np.int16)
    burst_b = np.zeros((n, n_bw), dtype=np.int16)

    for i in range(n):
        ha = heights_a[i]
        hb = heights_b[i]
        sa = states_a[i]
        sb = states_b[i]
        merged = False
        steps = 0
        done_a = ha <= 0.0
        done_b = hb <= 0.0
        odds_a = 0
        odds_b = 0
        bw_idx = 0

        while steps < max_steps and not (done_a and done_b):
            if not merged and sa == sb:
                merged = True
                merge_step[i] = steps

            if merged:
                coin = np.random.random()
                bit = 1 if coin < p_odd_table[sa] else 0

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

            if bw_idx < n_bw and steps == burst_windows[bw_idx]:
                burst_a[i, bw_idx] = odds_a
                burst_b[i, bw_idx] = odds_b
                bw_idx += 1

        if not done_a:
            fpt_a[i] = max_steps
        if not done_b:
            fpt_b[i] = max_steps

        while bw_idx < n_bw:
            burst_a[i, bw_idx] = odds_a
            burst_b[i, bw_idx] = odds_b
            bw_idx += 1

    return fpt_a, fpt_b, merge_step, burst_a, burst_b


def _build_p_odd_table(k, parity, seq_lengths, limit):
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
        p_odd[s] = count_1 / total if total > 0 else 0.5
    return p_odd


def _corr_vs_merge(fpt_a, fpt_b, merge_step, n_bins=8):
    valid = (merge_step >= 0) & (fpt_a > 0) & (fpt_a < _E44_MAX_STEPS) & \
            (fpt_b > 0) & (fpt_b < _E44_MAX_STEPS)
    mt = merge_step[valid].astype(np.float64)
    fa = fpt_a[valid].astype(np.float64)
    fb = fpt_b[valid].astype(np.float64)
    if len(mt) < 100:
        return np.array([]), np.array([]), np.array([])
    edges = np.percentile(mt, np.linspace(0, 100, n_bins + 1))
    edges = np.unique(edges)
    n_actual = len(edges) - 1
    bin_centers = np.zeros(n_actual)
    bin_rs = np.zeros(n_actual)
    bin_counts = np.zeros(n_actual, dtype=int)
    for b in range(n_actual):
        lo, hi = edges[b], edges[b + 1]
        mask = (mt >= lo) & (mt < hi) if b < n_actual - 1 else (mt >= lo) & (mt <= hi)
        cnt = np.sum(mask)
        bin_counts[b] = cnt
        if cnt > 20:
            bin_centers[b] = np.mean(mt[mask])
            bin_rs[b], _ = pearsonr(fa[mask], fb[mask])
        else:
            bin_centers[b] = (lo + hi) / 2
            bin_rs[b] = np.nan
    return bin_centers, bin_rs, bin_counts


def _burst_cov_vs_merge(burst_a, burst_b, merge_step, fpt_a, fpt_b,
                        burst_windows, n_bins=6):
    valid = (merge_step >= 0) & (fpt_a > 0) & (fpt_a < _E44_MAX_STEPS) & \
            (fpt_b > 0) & (fpt_b < _E44_MAX_STEPS)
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
            mask = (mt >= lo) & (mt < hi) if b < n_actual - 1 else (mt >= lo) & (mt <= hi)
            cnt = np.sum(mask)
            if cnt > 20:
                centers[b] = np.mean(mt[mask])
                covs[b] = np.cov(ba[mask], bb[mask])[0, 1]
            else:
                centers[b] = (lo + hi) / 2
                covs[b] = np.nan
        results[J] = (centers, covs)
    return results


def exp44_coupled_hmm():
    print("\n" + "=" * 60)
    print("[Exp 44] Coupled HMM Simulation")
    print("=" * 60)

    N_WALKS   = 1_000_000
    N_PAIRS   = 500_000
    N_UNIVERSE = 10_000_000

    # Build parity sequences
    print(f"\nBuilding parity sequences from {_E44_PARITY_LIM:,} integers...")
    parity44 = np.zeros((_E44_PARITY_LIM, _E44_PARITY_MAXL), dtype=np.uint8)
    seq_len44 = np.zeros(_E44_PARITY_LIM, dtype=np.int32)
    _compute_parity_sequences(_E44_PARITY_LIM, _E44_PARITY_MAXL, parity44, seq_len44)
    print(f"  Done. Median seq length = {np.median(seq_len44):.0f}")

    # Build p_odd tables
    p_odd_tables = {}
    for k in _E44_K_VALUES:
        p_odd = _build_p_odd_table(k, parity44, seq_len44, _E44_PARITY_LIM)
        p_odd_tables[k] = p_odd
        n_states = 1 << k
        print(f"\n  k={k}: {n_states} states")
        for s in range(n_states):
            bits = format(s, f'0{k}b')
            print(f"    state {bits}: p_odd = {p_odd[s]:.4f}")

    # ── Part A: single-walk bimodality sweep ──
    print(f"\n{'─'*60}\nPart A: Single-walk bimodality sweep\n{'─'*60}")
    rng = np.random.default_rng(44)
    sample_ns = rng.integers(1, N_UNIVERSE + 1, size=N_WALKS, dtype=np.int64)
    heights = np.log(sample_ns.astype(np.float64))
    results_a = {}
    for k in _E44_K_VALUES:
        print(f"\n  k={k}: sampling {N_WALKS:,} walks...")
        init_states = _compute_initial_kgrams(sample_ns, k)
        fpt = _walk44_kgram(heights, init_states, p_odd_tables[k],
                            k, _E44_LOG2, _E44_LOG3, _E44_MAX_STEPS)
        valid = fpt[(fpt > 0) & (fpt < _E44_MAX_STEPS)]
        print(f"    Valid FPTs: {len(valid):,} / {N_WALKS:,}")
        print(f"    Mean={np.mean(valid):.1f}, Std={np.std(valid):.1f}")
        bins = np.linspace(1, np.percentile(valid, 99.5), 120)
        hist, edges = np.histogram(valid, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bic_uni, bic_bi, delta, popt_uni, popt_bi = _fit_and_bic44(centers, hist)
        results_a[k] = (delta, popt_uni, popt_bi, valid, centers, hist)
        label = "BIMODAL" if delta < -10 else "unimodal"
        print(f"    ΔBIC = {delta:+.1f} → {label}")

    # ── Part B: coupled pairs ──
    print(f"\n{'─'*60}\nPart B: Coupled pair simulation (merge-time)\n{'─'*60}")
    pair_ns   = rng.integers(2, N_UNIVERSE, size=N_PAIRS, dtype=np.int64)
    pair_ns1  = pair_ns + 1
    heights_n  = np.log(pair_ns.astype(np.float64))
    heights_n1 = np.log(pair_ns1.astype(np.float64))
    results_b = {}
    for k in _E44_K_VALUES:
        print(f"\n  k={k}: running {N_PAIRS:,} coupled pairs...")
        states_n  = _compute_initial_kgrams(pair_ns, k)
        states_n1 = _compute_initial_kgrams(pair_ns1, k)
        fpt_a, fpt_b, merge_step, burst_a, burst_b = _walk44_coupled(
            heights_n, heights_n1, states_n, states_n1,
            p_odd_tables[k], k, _E44_LOG2, _E44_LOG3, _E44_MAX_STEPS, _E44_BURST_WINS)
        valid_mask = (fpt_a > 0) & (fpt_a < _E44_MAX_STEPS) & \
                     (fpt_b > 0) & (fpt_b < _E44_MAX_STEPS)
        fa = fpt_a[valid_mask].astype(np.float64)
        fb = fpt_b[valid_mask].astype(np.float64)
        print(f"    Valid pairs: {len(fa):,}")
        r_all, p_val = pearsonr(fa, fb)
        print(f"    Overall Pearson r = {r_all:.4f} (p = {p_val:.2e})")
        n_merged = np.sum((merge_step >= 0) & valid_mask)
        n_never  = np.sum((merge_step < 0)  & valid_mask)
        print(f"    Merged: {n_merged:,} / Never merged: {n_never:,}")
        if n_merged > 0:
            mt_valid = merge_step[(merge_step >= 0) & valid_mask]
            print(f"    Merge time: median={np.median(mt_valid):.0f}, "
                  f"mean={np.mean(mt_valid):.1f}, max={np.max(mt_valid)}")
        mc, mr, mcnt = _corr_vs_merge(fpt_a, fpt_b, merge_step, n_bins=8)
        print(f"    Corr vs merge-distance ({len(mc)} bins):")
        for i in range(len(mc)):
            if not np.isnan(mr[i]):
                print(f"      merge~{mc[i]:.0f}: r={mr[i]:+.4f} (n={mcnt[i]})")
        burst_res = _burst_cov_vs_merge(burst_a, burst_b, merge_step,
                                        fpt_a, fpt_b, _E44_BURST_WINS, n_bins=6)
        results_b[k] = (r_all, p_val, mc, mr, mcnt, burst_res, fpt_a, fpt_b, merge_step)

    # ── Part C summary ──
    print(f"\n{'─'*60}\nPart C: Burst anti-covariance\n{'─'*60}")
    for k in _E44_K_VALUES:
        burst_res = results_b[k][5]
        if not burst_res:
            print(f"  k={k}: no data")
            continue
        print(f"\n  k={k}:")
        for J in _E44_BURST_WINS:
            if J not in burst_res:
                continue
            centers, covs = burst_res[J]
            valid_covs = covs[~np.isnan(covs)]
            if len(valid_covs) == 0:
                continue
            print(f"    J={J:3d}: Cov range [{np.min(valid_covs):+.4f}, "
                  f"{np.max(valid_covs):+.4f}], "
                  f"early={covs[0]:+.4f}, late={covs[-1]:+.4f}")

    # ── Summary table ──
    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    print("\nPart A — ΔBIC by k:")
    print(f"  {'k':>3}  {'ΔBIC':>8}  {'Verdict':>10}")
    for k in _E44_K_VALUES:
        delta = results_a[k][0]
        print(f"  {k:>3}  {delta:>+8.1f}  {'BIMODAL' if delta < -10 else 'unimodal':>10}")
    print("\nPart B — Pair correlations by k:")
    print(f"  {'k':>3}  {'r_all':>8}  {'r_early':>8}  {'r_late':>8}")
    for k in _E44_K_VALUES:
        r_all = results_b[k][0]
        mr = results_b[k][3]
        r_early = mr[0]  if len(mr) > 0 and not np.isnan(mr[0])  else np.nan
        r_late  = mr[-1] if len(mr) > 0 and not np.isnan(mr[-1]) else np.nan
        print(f"  {k:>3}  {r_all:>+8.4f}  {r_early:>+8.4f}  {r_late:>+8.4f}")

    # ── Figure ──
    fig, axes = plt.subplots(4, 3, figsize=(16, 18))
    fig.suptitle("Exp 44 — Coupled HMM: k-gram Memory Walk", fontsize=14, y=0.98)

    for col, k in enumerate([1, 2, 3]):
        ax = axes[0, col]
        delta, popt_uni, popt_bi, valid, centers, hist = results_a[k]
        ax.bar(centers, hist, width=centers[1]-centers[0], alpha=0.5, color='steelblue')
        xf = np.linspace(centers[0], centers[-1], 300)
        if popt_uni is not None:
            ax.plot(xf, lognormal(xf, *popt_uni), 'r-', lw=1.5, label='Uni-LN')
        if popt_bi is not None:
            ax.plot(xf, double_lognormal(xf, *popt_bi), 'g--', lw=1.5, label='Bi-LN')
        ax.set_title(f"k={k}  ΔBIC={delta:+.1f} ({'BIMODAL' if delta < -10 else 'unimodal'})", fontsize=10)
        ax.set_xlabel("FPT (steps)"); ax.set_ylabel("Density"); ax.legend(fontsize=7)

    for col, k in enumerate([4, 5]):
        ax = axes[1, col]
        delta, popt_uni, popt_bi, valid, centers, hist = results_a[k]
        ax.bar(centers, hist, width=centers[1]-centers[0], alpha=0.5, color='steelblue')
        xf = np.linspace(centers[0], centers[-1], 300)
        if popt_uni is not None:
            ax.plot(xf, lognormal(xf, *popt_uni), 'r-', lw=1.5, label='Uni-LN')
        if popt_bi is not None:
            ax.plot(xf, double_lognormal(xf, *popt_bi), 'g--', lw=1.5, label='Bi-LN')
        ax.set_title(f"k={k}  ΔBIC={delta:+.1f} ({'BIMODAL' if delta < -10 else 'unimodal'})", fontsize=10)
        ax.set_xlabel("FPT (steps)"); ax.set_ylabel("Density"); ax.legend(fontsize=7)

    ax = axes[1, 2]
    deltas = [results_a[k][0] for k in _E44_K_VALUES]
    ax.plot(_E44_K_VALUES, deltas, 'bo-', lw=2, markersize=8)
    ax.axhline(-10, color='red', ls='--', lw=1, label='Bimodal threshold')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("k (memory depth)"); ax.set_ylabel("ΔBIC (bi − uni)")
    ax.set_title("ΔBIC vs k", fontsize=10); ax.legend(fontsize=8); ax.set_xticks(_E44_K_VALUES)

    ax = axes[2, 0]
    rs = [results_b[k][0] for k in _E44_K_VALUES]
    colors = ['steelblue' if r >= 0 else 'salmon' for r in rs]
    ax.bar(_E44_K_VALUES, rs, color=colors, edgecolor='black', width=0.6)
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("k"); ax.set_ylabel("Pearson r"); ax.set_title("Overall pair correlation vs k", fontsize=10)
    ax.set_xticks(_E44_K_VALUES)

    ax = axes[2, 1]
    best_k = max(_E44_K_VALUES, key=lambda k: len(results_b[k][3]))
    mc, mr, mcnt = results_b[best_k][2:5]
    valid_pts = ~np.isnan(mr)
    if np.any(valid_pts):
        ax.plot(mc[valid_pts], mr[valid_pts], 'ko-', lw=2, markersize=6)
        ax.fill_between(mc[valid_pts], mr[valid_pts], 0, where=mr[valid_pts] < 0, alpha=0.2, color='salmon')
        ax.fill_between(mc[valid_pts], mr[valid_pts], 0, where=mr[valid_pts] >= 0, alpha=0.2, color='steelblue')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("Merge distance (steps)"); ax.set_ylabel("Pearson r")
    ax.set_title(f"r vs merge distance (k={best_k})", fontsize=10)

    ax = axes[2, 2]
    cmap44 = plt.cm.viridis(np.linspace(0.1, 0.9, len(_E44_K_VALUES)))
    for idx, k in enumerate(_E44_K_VALUES):
        mc, mr, _ = results_b[k][2:5]
        valid_pts = ~np.isnan(mr)
        if np.any(valid_pts):
            ax.plot(mc[valid_pts], mr[valid_pts], 'o-', color=cmap44[idx],
                    lw=1.5, markersize=4, label=f'k={k}')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("Merge distance (steps)"); ax.set_ylabel("Pearson r")
    ax.set_title("r vs merge distance (all k)", fontsize=10); ax.legend(fontsize=7)

    ax = axes[3, 0]
    burst_res = results_b[best_k][5]
    colors_j = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for j_idx, J in enumerate(_E44_BURST_WINS):
        if J not in burst_res:
            continue
        centers, covs = burst_res[J]
        vp = ~np.isnan(covs)
        if np.any(vp):
            ax.plot(centers[vp], covs[vp], 'o-', color=colors_j[j_idx], lw=1.5, markersize=4, label=f'J={J}')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("Merge distance"); ax.set_ylabel("Cov(odds_a, odds_b)")
    ax.set_title(f"Burst anti-covariance (k={best_k})", fontsize=10); ax.legend(fontsize=7)

    ax = axes[3, 1]
    J_focus = 50
    for idx, k in enumerate(_E44_K_VALUES):
        br = results_b[k][5]
        if J_focus not in br:
            continue
        centers, covs = br[J_focus]
        vp = ~np.isnan(covs)
        if np.any(vp):
            ax.plot(centers[vp], covs[vp], 'o-', color=cmap44[idx], lw=1.5, markersize=4, label=f'k={k}')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("Merge distance"); ax.set_ylabel(f"Cov at J={J_focus}")
    ax.set_title(f"Burst Cov J={J_focus} (all k)", fontsize=10); ax.legend(fontsize=7)

    ax = axes[3, 2]
    ax.axis('off')
    table_data = []
    for k in _E44_K_VALUES:
        delta = results_a[k][0]
        r_all = results_b[k][0]
        mr = results_b[k][3]
        r_early = mr[0]  if len(mr) > 0 and not np.isnan(mr[0])  else np.nan
        r_late  = mr[-1] if len(mr) > 0 and not np.isnan(mr[-1]) else np.nan
        bimodal = "Yes" if delta < -10 else "No"
        table_data.append([str(k), f"{delta:+.1f}", bimodal,
                           f"{r_all:+.4f}", f"{r_early:+.3f}", f"{r_late:+.3f}"])
    t = ax.table(cellText=table_data,
                 colLabels=['k', 'ΔBIC', 'Bimod?', 'r(all)', 'r(early)', 'r(late)'],
                 loc='center', cellLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1.0, 1.6)
    ax.set_title("Summary", fontsize=10, pad=20)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    savefig("44_coupled_hmm.png")
    print("\n  Exp 44 complete.")
    return {"results_a": results_a, "results_b": results_b}


# ═════════════════════════════════════════════════════════════════════════
# Experiment 45 — Quasi-stationary basins on the accelerated odd map
# ═════════════════════════════════════════════════════════════════════════

_E45_K_VALUES       = [2, 3, 4]
_E45_MAX_ODD_STEPS  = 200


@njit
def _v2_numba(x):
    if x == 0:
        return 0
    k = 0
    while (x & 1) == 0:
        x = x >> 1
        k += 1
    return k


@njit
def _syracuse_map(m):
    y = 3 * m + 1
    b = _v2_numba(y)
    return y >> b, b


@njit
def _initial_odd_reduction(n):
    return n >> _v2_numba(n)


@njit
def _build_trajectories45(limit, max_steps, K, k):
    n_states = 1 << (k - 1)
    mask = (1 << k) - 1

    step_count      = np.zeros(limit, dtype=np.int32)
    absorbed        = np.zeros(limit, dtype=np.bool_)
    initial_residues = np.zeros(limit, dtype=np.int32)

    C       = np.zeros((n_states, n_states), dtype=np.int64)
    N_cnt   = np.zeros(n_states, dtype=np.int64)
    hazard  = np.zeros(n_states, dtype=np.int64)

    for i in range(limit):
        n = np.int64(i + 1)
        m = _initial_odd_reduction(n)

        s = int((m & mask) >> 1)
        initial_residues[i] = s

        steps = 0
        absorbed_flag = False
        prev_s = s

        while steps < max_steps and m >= K:
            m, b = _syracuse_map(m)
            steps += 1

            if m < K:
                absorbed_flag = True
                if prev_s < n_states:
                    hazard[prev_s] += 1
                break

            s = int((m & mask) >> 1)
            if prev_s < n_states and s < n_states and s != prev_s:
                C[prev_s, s] += 1
                N_cnt[prev_s] += 1
            prev_s = s

        if not absorbed_flag and prev_s < n_states:
            hazard[prev_s] += 1

        step_count[i] = steps
        absorbed[i] = absorbed_flag

    return step_count, absorbed, initial_residues, C, N_cnt, hazard


def _spectral_clustering45(Q):
    vals, vecs = eig(Q)
    idx = np.argsort(np.abs(vals))[::-1]
    vals = vals[idx]
    vecs = vecs[:, idx]
    v2 = np.real(vecs[:, 1])
    basin = np.where(v2 >= 0, 1, 0)
    return vals, v2, basin


def _absorption_time_stats45(step_count, absorbed, basins, limit):
    tau = step_count.copy()
    tau[~absorbed] = _E45_MAX_ODD_STEPS
    basin_plus  = basins == 1
    basin_minus = basins == 0
    tau_plus  = tau[basin_plus  & absorbed]
    tau_minus = tau[basin_minus & absorbed]
    pi_plus  = np.sum(basin_plus)  / limit
    pi_minus = np.sum(basin_minus) / limit
    return tau, tau_plus, tau_minus, pi_plus, pi_minus


def _hist_and_bic45(data, bins_count):
    if data.size == 0:
        return np.array([]), np.array([]), np.nan
    hi = np.percentile(data, 99)
    if not np.isfinite(hi) or hi <= 1:
        hi = max(float(np.max(data)), 1.0)
    bins = np.linspace(1, hi, bins_count)
    if bins.size < 2:
        return np.array([]), np.array([]), np.nan
    hist, edges = np.histogram(data, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    if centers.size < 3:
        return centers, hist, np.nan
    bic_uni_val, bic_bi_val, delta, _, _ = _fit_and_bic44(centers, hist)
    return centers, hist, delta


def exp45_quasi_stationary_basins():
    print("\n" + "=" * 60)
    print("[Exp 45] Quasi-stationary basins on accelerated odd map")
    print("=" * 60)

    N_WALKS = 100_000
    results = {}

    for k in _E45_K_VALUES:
        print(f"\n{'─'*60}")
        print(f"k = {k} (states = {1 << (k-1)}, K = {1 << k})")
        print(f"{'─'*60}")
        K = 1 << k

        print(f"\n  Building trajectories for {N_WALKS:,} integers...")
        steps, absorbed, init_residues, C, N_cnt, h = \
            _build_trajectories45(N_WALKS, _E45_MAX_ODD_STEPS, K, k)
        n_absorbed = np.sum(absorbed)
        print(f"    Absorbed: {n_absorbed:,} / {N_WALKS:,} ({100*n_absorbed/N_WALKS:.1f}%)")

        n_states = 1 << (k - 1)
        total_visits = N_cnt + h
        Q = np.zeros((n_states, n_states), dtype=np.float64)
        for s in range(n_states):
            if total_visits[s] > 0:
                for sp in range(n_states):
                    Q[s, sp] = C[s, sp] / total_visits[s]
        row_sums = Q.sum(axis=1)
        print(f"    Row sums: min={row_sums.min():.4f}, max={row_sums.max():.4f}")

        vals, v2_vec, basin_labels = _spectral_clustering45(Q)
        lambda1 = np.abs(vals[0])
        lambda2 = np.abs(vals[1])
        gap = lambda1 - lambda2
        print(f"    λ1 = {lambda1:.6f}, λ2 = {lambda2:.6f}, gap = {gap:.6f}")

        basins = np.array([basin_labels[init_residues[i]] if steps[i] > 0 else 0
                           for i in range(N_WALKS)], dtype=np.int8)
        tau, tau_plus, tau_minus, pi_plus, pi_minus = \
            _absorption_time_stats45(steps, absorbed, basins, N_WALKS)

        mean_plus  = np.mean(tau_plus)  if tau_plus.size  > 0 else np.nan
        mean_minus = np.mean(tau_minus) if tau_minus.size > 0 else np.nan
        print(f"    Basin +: {pi_plus*100:.1f}%, τ mean = "
              f"{'n/a' if not np.isfinite(mean_plus) else f'{mean_plus:.1f}'}")
        print(f"    Basin -: {pi_minus*100:.1f}%, τ mean = "
              f"{'n/a' if not np.isfinite(mean_minus) else f'{mean_minus:.1f}'}")

        valid_tau = tau[absorbed]
        centers, hist, delta_bic = _hist_and_bic45(valid_tau, 80)
        if np.isfinite(delta_bic):
            print(f"    Overall ΔBIC = {delta_bic:+.1f} → "
                  f"{'BIMODAL' if delta_bic < -10 else 'unimodal'}")
        else:
            print("    Overall ΔBIC = n/a")

        centers_p, hist_p, delta_bic_p = _hist_and_bic45(tau_plus, 50)
        centers_m, hist_m, delta_bic_m = _hist_and_bic45(tau_minus, 50)
        print(f"    Basin + ΔBIC = "
              f"{'n/a' if not np.isfinite(delta_bic_p) else f'{delta_bic_p:+.1f}'}, "
              f"Basin - ΔBIC = "
              f"{'n/a' if not np.isfinite(delta_bic_m) else f'{delta_bic_m:+.1f}'}")

        # Neighbor coupling
        ns = np.arange(1, N_WALKS + 1)
        same = np.sum(basins[:-1] == basins[1:])
        p_diff = 1.0 - same / (N_WALKS - 1)
        valid_nb = (tau[:-1] < _E45_MAX_ODD_STEPS) & (tau[1:] < _E45_MAX_ODD_STEPS)
        if np.sum(valid_nb) > 100:
            r_nb, p_nb = pearsonr(tau[:-1][valid_nb].astype(float),
                                  tau[1:][valid_nb].astype(float))
        else:
            r_nb, p_nb = 0.0, 1.0
        print(f"    P(diff basin) = {p_diff:.4f}, Corr(τ_n, τ_n+1) = {r_nb:.4f} (p={p_nb:.2e})")

        results[k] = dict(
            lambda1=lambda1, lambda2=lambda2, gap=gap,
            pi_plus=pi_plus, pi_minus=pi_minus,
            tau_plus_mean=mean_plus, tau_minus_mean=mean_minus,
            delta_bic=delta_bic, delta_bic_p=delta_bic_p, delta_bic_m=delta_bic_m,
            p_diff_basin=p_diff, tau_corr=r_nb, tau_pval=p_nb,
            Q=Q, vals=vals, v2=v2_vec, basin_labels=basin_labels,
            tau=tau, basins=basins, absorbed=absorbed,
            centers=centers, hist=hist,
            centers_p=centers_p, hist_p=hist_p,
            centers_m=centers_m, hist_m=hist_m,
        )

    # Summary
    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    print("\n| k | λ1 | λ2 | gap | π+ | π- | ΔBIC | ΔBIC+ | ΔBIC- | P(diff) | r(τ) |")
    print("|" + "-"*71 + "|")
    for k in _E45_K_VALUES:
        r = results[k]
        print(f"| {k} | {r['lambda1']:.4f} | {r['lambda2']:.4f} | {r['gap']:.4f} | "
              f"{r['pi_plus']:.2f} | {r['pi_minus']:.2f} | {r['delta_bic']:+.1f} | "
              f"{r['delta_bic_p']:+.1f} | {r['delta_bic_m']:+.1f} | "
              f"{r['p_diff_basin']:.3f} | {r['tau_corr']:+.3f} |")

    # Figure
    def _plot_hist45(ax, centers, hist, color, label=None):
        if centers.size < 2 or hist.size == 0:
            return False
        ax.bar(centers, hist, width=centers[1]-centers[0], alpha=0.5, color=color, label=label)
        return True

    fig, axes = plt.subplots(4, 3, figsize=(16, 16))
    fig.suptitle("Exp 45 — Quasi-stationary basins on Syracuse map", fontsize=14, y=0.98)

    for col, k in enumerate(_E45_K_VALUES):
        ax = axes[0, col]
        r = results[k]
        if not _plot_hist45(ax, r['centers'], r['hist'], 'steelblue'):
            ax.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax.transAxes)
        bimod = "BIMODAL" if np.isfinite(r['delta_bic']) and r['delta_bic'] < -10 else "unimodal"
        ax.set_title(f"k={k} τ dist, ΔBIC={r['delta_bic']:+.1f} ({bimod})", fontsize=10)
        ax.set_xlabel("Absorption time (odd steps)"); ax.set_ylabel("Density")

    ax = axes[0, 2] if len(_E45_K_VALUES) < 3 else None  # already filled
    # spectral gap bar
    ax = axes[0, 2]
    # override: if K_VALUES has 3 entries cols 0,1,2 are all used — add gap bar in row 1
    gaps = [results[k]['gap'] for k in _E45_K_VALUES]
    axes[1, 2].bar(_E45_K_VALUES, gaps, color='steelblue', edgecolor='black')
    axes[1, 2].set_xlabel("k"); axes[1, 2].set_ylabel("Spectral gap λ1 - |λ2|")
    axes[1, 2].set_title("Spectral gap vs k", fontsize=10); axes[1, 2].set_xticks(_E45_K_VALUES)

    for col, k in enumerate(_E45_K_VALUES):
        ax = axes[1, col]
        r = results[k]
        has_p = _plot_hist45(ax, r['centers_p'], r['hist_p'], 'green', 'Basin +')
        has_m = _plot_hist45(ax, r['centers_m'], r['hist_m'], 'red',   'Basin -')
        if not (has_p or has_m):
            ax.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f"k={k} basin-conditioned τ", fontsize=10)
        ax.set_xlabel("Absorption time"); ax.set_ylabel("Density")
        if has_p or has_m:
            ax.legend(fontsize=7)

    for col, k in enumerate(_E45_K_VALUES):
        ax = axes[2, col]
        r = results[k]
        ev = np.abs(r['vals'][:min(10, len(r['vals']))])
        ax.bar(np.arange(len(ev)), ev, color='steelblue', edgecolor='black')
        ax.axhline(1.0, color='red', ls='--', lw=1)
        ax.set_xlabel("Eigenvalue index"); ax.set_ylabel("|λ|")
        ax.set_title(f"k={k} spectrum", fontsize=10)

    ax = axes[2, 2]
    lambda1s = [results[k]['lambda1'] for k in _E45_K_VALUES]
    ax.plot(_E45_K_VALUES, lambda1s, 'bo-', lw=2, markersize=8)
    ax.axhline(1.0, color='red', ls='--', lw=1)
    ax.set_xlabel("k"); ax.set_ylabel("λ1"); ax.set_title("λ1 vs k", fontsize=10)
    ax.set_xticks(_E45_K_VALUES)

    ax = axes[3, 0]
    p_diffs = [results[k]['p_diff_basin'] for k in _E45_K_VALUES]
    ax.bar(_E45_K_VALUES, p_diffs, color='steelblue', edgecolor='black')
    ax.axhline(0.5, color='red', ls='--', lw=1)
    ax.set_xlabel("k"); ax.set_ylabel("P(diff basin)")
    ax.set_title("Neighbor basin difference", fontsize=10); ax.set_xticks(_E45_K_VALUES)

    ax = axes[3, 1]
    rs_45 = [results[k]['tau_corr'] for k in _E45_K_VALUES]
    colors_45 = ['steelblue' if r >= 0 else 'salmon' for r in rs_45]
    ax.bar(_E45_K_VALUES, rs_45, color=colors_45, edgecolor='black')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("k"); ax.set_ylabel("Corr(τ_n, τ_{n+1})")
    ax.set_title("Neighbor τ correlation", fontsize=10); ax.set_xticks(_E45_K_VALUES)

    ax = axes[3, 2]
    ax.axis('off')
    table_data = []
    for k in _E45_K_VALUES:
        r = results[k]
        bimod = "Yes" if np.isfinite(r['delta_bic']) and r['delta_bic'] < -10 else "No"
        table_data.append([str(k), f"{r['lambda1']:.4f}", f"{r['gap']:.4f}",
                           f"{r['delta_bic']:+.1f}", bimod, f"{r['tau_corr']:+.3f}"])
    t = ax.table(cellText=table_data,
                 colLabels=['k', 'λ1', 'gap', 'ΔBIC', 'Bimod?', 'r(τ)'],
                 loc='center', cellLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1.0, 1.6)
    ax.set_title("Summary", fontsize=10, pad=20)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    savefig("45_quasi_stationary_basins.png")
    print("\n  Exp 45 complete.")
    return results


# ═════════════════════════════════════════════════════════════════════════
# Experiment 46 — Multi-basin spectral partition of the Syracuse map
# ═════════════════════════════════════════════════════════════════════════

def exp46_multi_basin_spectral():
    """Sweep basin count from 2 to n_states using the full eigenvector
    embedding of Q.  For each partition asks:
      (a) Are within-basin τ distributions unimodal?
      (b) Do consecutive integers n, n+1 land in different basins?
      (c) Is the τ correlation negative for different-basin pairs?
    """
    from sklearn.cluster import KMeans

    print("\n" + "=" * 60)
    print("[Exp 46] Multi-basin spectral partition")
    print("=" * 60)

    N_WALKS      = 100_000
    SWEEP_K      = [3, 4]          # k=2 has only 2 states — not interesting to sweep
    SPECTRUM_K   = [2, 3, 4]       # show eigenvalue spectra for all three

    all_results = {}

    # ── Build Q for each k (including k=2 for spectrum plot) ──
    for k in SPECTRUM_K:
        K        = 1 << k
        n_states = 1 << (k - 1)

        print(f"\n{'─'*60}")
        print(f"k={k}: {n_states} states")

        steps, absorbed, init_residues, C, N_cnt, h = \
            _build_trajectories45(N_WALKS, _E45_MAX_ODD_STEPS, K, k)

        total_visits = N_cnt + h
        Q = np.zeros((n_states, n_states), dtype=np.float64)
        for s in range(n_states):
            if total_visits[s] > 0:
                for sp in range(n_states):
                    Q[s, sp] = C[s, sp] / total_visits[s]

        vals_c, vecs_c = eig(Q)
        idx = np.argsort(np.abs(vals_c))[::-1]
        vals_sorted = np.real(vals_c[idx])
        vecs_sorted = np.real(vecs_c[:, idx])
        eig_mags    = np.abs(vals_c[idx])

        print(f"  |λ|: {[f'{v:.4f}' for v in eig_mags]}")

        tau = steps.copy()
        tau[~absorbed] = _E45_MAX_ODD_STEPS

        # ── spectral gaps ──
        gaps = np.diff(eig_mags)          # gaps[i] = |λ_{i+1}| - |λ_i|  (negative = drop)
        best_cut = int(np.argmin(gaps)) + 1   # basin count at the largest drop
        print(f"  Largest spectral gap after index {best_cut} "
              f"(drop = {gaps[best_cut-1]:.4f})")

        sweep = {}
        if k in SWEEP_K:
            max_basins = n_states
            for n_basins in range(2, max_basins + 1):
                X = vecs_sorted[:, :n_basins]   # embed in top-m eigenvectors

                if n_basins >= n_states:
                    basin_labels = np.arange(n_states)
                else:
                    km = KMeans(n_clusters=n_basins, n_init=50,
                                random_state=46, max_iter=500)
                    basin_labels = km.fit_predict(X)

                # assign integers to basins via initial residue
                basins = np.zeros(N_WALKS, dtype=np.int32)
                valid_int = steps > 0
                basins[valid_int] = basin_labels[init_residues[valid_int]]

                # within-basin ΔBIC
                basin_deltas = []
                basin_sizes  = []
                for b in range(n_basins):
                    mask   = (basins == b) & absorbed
                    tau_b  = tau[mask]
                    basin_sizes.append(int(np.sum(mask)))
                    if tau_b.size >= 50:
                        _, _, db = _hist_and_bic45(tau_b, 50)
                        basin_deltas.append(db)
                    else:
                        basin_deltas.append(np.nan)

                arr_d      = np.array(basin_deltas)
                max_delta  = float(np.nanmax(arr_d))
                n_bimodal  = int(np.sum(arr_d < -10))
                all_unimod = (n_bimodal == 0)

                # neighbor basin analysis
                same_mask = basins[:-1] == basins[1:]
                p_diff    = float(1.0 - np.mean(same_mask))

                valid_nb  = ((tau[:-1] < _E45_MAX_ODD_STEPS) &
                             (tau[1:]  < _E45_MAX_ODD_STEPS))
                t0 = tau[:-1][valid_nb].astype(float)
                t1 = tau[1:][valid_nb].astype(float)
                r_all, _  = pearsonr(t0, t1)

                sv = same_mask & valid_nb
                dv = ~same_mask & valid_nb
                r_same = float(pearsonr(tau[:-1][sv].astype(float),
                                        tau[1:][sv].astype(float))[0]) \
                         if np.sum(sv) > 50 else np.nan
                r_diff = float(pearsonr(tau[:-1][dv].astype(float),
                                        tau[1:][dv].astype(float))[0]) \
                         if np.sum(dv) > 50 else np.nan

                sweep[n_basins] = dict(
                    basin_labels=basin_labels,
                    basin_deltas=basin_deltas,
                    basin_sizes=basin_sizes,
                    max_delta=max_delta,
                    n_bimodal=n_bimodal,
                    all_unimod=all_unimod,
                    p_diff=p_diff,
                    r_all=r_all,
                    r_same=r_same,
                    r_diff=r_diff,
                    basins=basins.copy(),
                )
                print(f"  n_basins={n_basins}: max_ΔBIC={max_delta:+.1f} "
                      f"({'all unimodal' if all_unimod else f'{n_bimodal} bimodal'}), "
                      f"P(diff)={p_diff:.3f}, "
                      f"r_all={r_all:+.4f}, r_same={r_same:+.4f}, "
                      f"r_diff={r_diff:+.4f}")

        all_results[k] = dict(
            eig_mags=eig_mags,
            gaps=gaps,
            best_cut=best_cut,
            vecs_sorted=vecs_sorted,
            Q=Q,
            tau=tau,
            absorbed=absorbed,
            init_residues=init_residues,
            steps=steps,
            n_states=n_states,
            sweep=sweep,
        )

    # ── Summary ──
    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    for k in SWEEP_K:
        r = all_results[k]
        print(f"\nk={k}:")
        print(f"  {'m':>3}  {'max_ΔBIC':>10}  {'n_bimodal':>10}  "
              f"{'P(diff)':>8}  {'r_all':>8}  {'r_same':>8}  {'r_diff':>8}")
        for m, s in r['sweep'].items():
            print(f"  {m:>3}  {s['max_delta']:>+10.1f}  {s['n_bimodal']:>10}  "
                  f"{s['p_diff']:>8.3f}  {s['r_all']:>+8.4f}  "
                  f"{s['r_same']:>+8.4f}  {s['r_diff']:>+8.4f}")

    # ── Figure ──
    fig, axes = plt.subplots(4, 3, figsize=(16, 18))
    fig.suptitle("Exp 46 — Multi-basin spectral partition of the Syracuse map",
                 fontsize=14, y=0.98)

    # Row 0: eigenvalue spectra for k=2,3,4
    for col, k in enumerate(SPECTRUM_K):
        ax = axes[0, col]
        r  = all_results[k]
        ev = r['eig_mags']
        ax.bar(np.arange(len(ev)), ev, color='steelblue', edgecolor='black')
        ax.axhline(1.0, color='red', ls='--', lw=1, label='|λ|=1')
        # mark largest gap
        bc = r['best_cut']
        ax.axvline(bc - 0.5, color='orange', ls='--', lw=1.5,
                   label=f'gap cut → {bc} basins')
        ax.set_xlabel("Eigenvalue index"); ax.set_ylabel("|λ|")
        ax.set_title(f"k={k} eigenvalue spectrum", fontsize=10)
        ax.legend(fontsize=7)

    # Row 1: max within-basin ΔBIC vs n_basins (k=3 left, k=4 right, overlay center)
    colors_k = {3: 'steelblue', 4: 'darkorange'}
    for col, k in enumerate(SWEEP_K):
        ax = axes[1, col]
        sw = all_results[k]['sweep']
        ms = sorted(sw.keys())
        deltas = [sw[m]['max_delta'] for m in ms]
        ax.plot(ms, deltas, 'o-', color=colors_k[k], lw=2, markersize=7)
        ax.axhline(-10, color='red', ls='--', lw=1, label='bimodal threshold')
        ax.axhline(0, color='gray', ls=':', lw=0.8)
        ax.set_xlabel("Number of basins"); ax.set_ylabel("max within-basin ΔBIC")
        ax.set_title(f"k={k}: max within-basin ΔBIC vs m", fontsize=10)
        ax.set_xticks(ms); ax.legend(fontsize=8)

    ax = axes[1, 2]
    for k in SWEEP_K:
        sw = all_results[k]['sweep']
        ms = sorted(sw.keys())
        frac_uni = [1 - sw[m]['n_bimodal'] / m for m in ms]
        ax.plot(ms, frac_uni, 'o-', color=colors_k[k], lw=2, markersize=7, label=f'k={k}')
    ax.axhline(1.0, color='red', ls='--', lw=1, label='all unimodal')
    ax.set_xlabel("Number of basins"); ax.set_ylabel("Fraction of basins unimodal")
    ax.set_title("Unimodal fraction vs m", fontsize=10)
    ax.legend(fontsize=8)

    # Row 2: P(diff basin), r_all, r_same vs r_diff
    ax = axes[2, 0]
    for k in SWEEP_K:
        sw = all_results[k]['sweep']
        ms = sorted(sw.keys())
        ax.plot(ms, [sw[m]['p_diff'] for m in ms], 'o-',
                color=colors_k[k], lw=2, markersize=7, label=f'k={k}')
    ax.axhline(0.5, color='red', ls='--', lw=1, label='random (0.5)')
    ax.set_xlabel("Number of basins"); ax.set_ylabel("P(n, n+1 in different basins)")
    ax.set_title("Neighbor basin difference vs m", fontsize=10); ax.legend(fontsize=8)

    ax = axes[2, 1]
    for k in SWEEP_K:
        sw = all_results[k]['sweep']
        ms = sorted(sw.keys())
        ax.plot(ms, [sw[m]['r_all']  for m in ms], 'o-',
                color=colors_k[k], lw=2, markersize=7, label=f'k={k} r_all')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("Number of basins"); ax.set_ylabel("Pearson r(τ_n, τ_{n+1})")
    ax.set_title("Overall neighbor τ correlation vs m", fontsize=10); ax.legend(fontsize=8)

    ax = axes[2, 2]
    for k in SWEEP_K:
        sw = all_results[k]['sweep']
        ms = sorted(sw.keys())
        r_same_vals = [sw[m]['r_same'] for m in ms]
        r_diff_vals = [sw[m]['r_diff'] for m in ms]
        ax.plot(ms, r_same_vals, 's--', color=colors_k[k], lw=1.5, markersize=6,
                label=f'k={k} same-basin')
        ax.plot(ms, r_diff_vals, 'o-',  color=colors_k[k], lw=2, markersize=7,
                label=f'k={k} diff-basin', alpha=0.7)
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("Number of basins")
    ax.set_ylabel("Pearson r conditioned on basin pair")
    ax.set_title("r_same vs r_diff vs m", fontsize=10); ax.legend(fontsize=7)

    # Row 3: best partition for k=4 — τ distributions + neighbor matrix + summary
    best_k  = 4
    sw_best = all_results[best_k]['sweep']
    # "best" = smallest m where all basins are unimodal (or max m if never)
    best_m = max(sw_best.keys())
    for m in sorted(sw_best.keys()):
        if sw_best[m]['all_unimod']:
            best_m = m
            break

    ax = axes[3, 0]
    sr = sw_best[best_m]
    cmap46 = plt.cm.tab10(np.linspace(0, 1, best_m))
    tau46  = all_results[best_k]['tau']
    abs46  = all_results[best_k]['absorbed']
    for b in range(best_m):
        mask  = (sr['basins'] == b) & abs46
        tau_b = tau46[mask]
        if tau_b.size < 10:
            continue
        hi = np.percentile(tau_b, 99)
        bins = np.linspace(1, max(hi, 2), 50)
        hist, edges = np.histogram(tau_b, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax.plot(centers, hist, color=cmap46[b], lw=1.5,
                label=f'B{b} (n={sr["basin_sizes"][b]:,})')
    ax.set_xlabel("Absorption time (odd steps)"); ax.set_ylabel("Density")
    ax.set_title(f"k={best_k}, m={best_m}: basin τ distributions", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[3, 1]
    basins46 = sr['basins']
    mat = np.zeros((best_m, best_m), dtype=int)
    for i in range(N_WALKS - 1):
        mat[basins46[i], basins46[i + 1]] += 1
    mat_norm = mat / mat.sum()
    im = ax.imshow(mat_norm, cmap='Blues', aspect='auto')
    ax.set_xlabel("Basin of n+1"); ax.set_ylabel("Basin of n")
    ax.set_title(f"Neighbor basin transition (k={best_k}, m={best_m})", fontsize=10)
    ax.set_xticks(range(best_m)); ax.set_yticks(range(best_m))
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[3, 2]
    ax.axis('off')
    rows = []
    for k in SWEEP_K:
        sw = all_results[k]['sweep']
        for m in sorted(sw.keys()):
            s = sw[m]
            rows.append([str(k), str(m),
                         f"{s['max_delta']:+.1f}",
                         str(s['n_bimodal']),
                         f"{s['p_diff']:.3f}",
                         f"{s['r_all']:+.4f}",
                         f"{s['r_same']:+.4f}",
                         f"{s['r_diff']:+.4f}"])
    t = ax.table(cellText=rows,
                 colLabels=['k', 'm', 'maxΔBIC', '#bimod',
                            'P(diff)', 'r_all', 'r_same', 'r_diff'],
                 loc='center', cellLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(7); t.scale(1.0, 1.4)
    ax.set_title("Full summary", fontsize=10, pad=20)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    savefig("46_multi_basin_spectral.png")
    print("\n  Exp 46 complete.")
    return all_results


# ═════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)

    LIMIT = 10_000_000
    SMALL = 200_000
    MAX_L = 600
    CROSSOVER = 198

    print("=" * 60)
    print(f"Computing primary dataset (N = {LIMIT:,}) ...")
    print("=" * 60)
    h = CollatzHistogram(LIMIT).compute()

    # Run experiments
    t_total = time.time()

    # ── Experiments 36–38 (full dataset) ──
    exp36_results = exp36_funnel_anatomy(h)
    exp37_results = exp37_threshold_sensitivity(h)
    exp38_results = exp38_bottleneck_bimodality(h, exp36_results)

    # ── Experiments 39–42 (200K subset) ──
    print("\n" + "=" * 60)
    print(f"Computing parity sequences (N = {SMALL:,}) ...")
    print("=" * 60)

    h_small = CollatzHistogram(SMALL).compute()
    parity = np.zeros((SMALL, MAX_L), dtype=np.uint8)
    seq_lengths = np.zeros(SMALL, dtype=np.int32)
    _compute_parity_sequences(SMALL, MAX_L, parity, seq_lengths)

    exp39_results = exp39_spectral_analysis(h_small, parity, seq_lengths, SMALL, CROSSOVER)
    exp40_results = exp40_local_drift(SMALL, CROSSOVER)
    exp41_results = exp41_orbit_topology(SMALL, CROSSOVER)
    exp42_results = exp42_commitment(SMALL, CROSSOVER)

    # ── Experiment 43 (standalone, no dataset dependency) ──
    exp43_results = exp43_synthetic_walks()

    # ── Experiments 44–45 (standalone) ──
    exp44_results = exp44_coupled_hmm()
    exp45_results = exp45_quasi_stationary_basins()
    exp46_results = exp46_multi_basin_spectral()

    elapsed = time.time() - t_total
    print("\n" + "=" * 60)
    print(f"Phase-5 experiments (36–46) complete in {elapsed:.0f}s.")
    print("Figures in ./figures/")
    print("=" * 60)
