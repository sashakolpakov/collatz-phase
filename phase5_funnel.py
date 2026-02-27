#!/usr/bin/env python3
"""
Phase 5 — Funnel Anatomy and Bimodality Origin

Experiments 36–42:
  36  Funnel anatomy — orbit chains, excursion ratios, bottleneck census
  37  Threshold sensitivity — how K choice affects entry-value structure
  38  Bottleneck contribution to bimodality — counterfactual distributions
  39  Spectral analysis of parity sequences
  40  Local drift rate vs orbit height
  41  Orbit topology bifurcation (peak/excursion)
  42  Commitment point analysis
"""

import os, sys, warnings, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit, prange
from scipy.optimize import curve_fit
from scipy.stats import pointbiserialr
from scipy.ndimage import gaussian_filter1d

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

    elapsed = time.time() - t_total
    print("\n" + "=" * 60)
    print(f"Phase-5 experiments (36–42) complete in {elapsed:.0f}s.")
    print("Figures in ./figures/")
    print("=" * 60)
