# -*- coding: utf-8 -*-
"""
Experiment 45 — Quasi-stationary basins on the accelerated odd map

Part A: Build empirical transition kernel Q for Syracuse dynamics
Part B: Eigenvalue analysis and basin partition via second eigenvector
Part C: Basin-conditioned absorption-time laws (bimodality test)
Part D: Neighbor coupling test (basin assignment and absorption-time correlation)
"""

import numpy as np
from numba import njit
from scipy.optimize import curve_fit
from scipy.stats import pearsonr
from scipy.linalg import eig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_WALKS = 100_000
N_PAIRS = 50_000
K_VALUES = [2, 3, 4]
MAX_ODD_STEPS = 200


def v2(x):
    """2-adic valuation: largest k such that 2^k divides x."""
    return (x & -x).bit_length() - 1


@njit
def _v2_numba(x):
    """2-adic valuation for numba - count trailing zeros."""
    if x == 0:
        return 0
    k = 0
    while (x & 1) == 0:
        x = x >> 1
        k += 1
    return k


@njit
def syracuse_map(m):
    """Accelerated odd map: T(m) = (3m+1) / 2^{v2(3m+1)} for odd m."""
    y = 3 * m + 1
    b = _v2_numba(y)
    return y >> b, b


@njit
def initial_odd_reduction(n):
    """m0(n) = n / 2^{v2(n)} (the initial odd integer)."""
    return n >> _v2_numba(n)


@njit
def _build_trajectories(limit, max_steps, K, k):
    """Compute odd trajectories and directly build transition kernel.
    Returns: step_count, absorbed, transition counts, initial residues, basin assignments."""
    n_states = 1 << (k - 1)
    mask = (1 << k) - 1
    
    step_count = np.zeros(limit, dtype=np.int32)
    absorbed = np.zeros(limit, dtype=np.bool_)
    initial_residues = np.zeros(limit, dtype=np.int32)
    
    C = np.zeros((n_states, n_states), dtype=np.int64)
    N = np.zeros(n_states, dtype=np.int64)
    hazard = np.zeros(n_states, dtype=np.int64)
    
    for i in range(limit):
        n = np.int64(i + 1)
        m = initial_odd_reduction(n)
        
        s = int((m & mask) >> 1)
        initial_residues[i] = s
        
        steps = 0
        absorbed_flag = False
        prev_s = s
        
        while steps < max_steps and m >= K:
            m, b = syracuse_map(m)
            steps += 1
            
            if m < K:
                absorbed_flag = True
                if prev_s < n_states:
                    hazard[prev_s] += 1
                break
            
            s = int((m & mask) >> 1)
            
            if prev_s < n_states and s < n_states and s != prev_s:
                C[prev_s, s] += 1
                N[prev_s] += 1
            
            prev_s = s
        
        if not absorbed_flag and prev_s < n_states:
            hazard[prev_s] += 1
        
        step_count[i] = steps
        absorbed[i] = absorbed_flag
    
    return step_count, absorbed, initial_residues, C, N, hazard


@njit
def compute_residue_states(m_history, step_count, k, limit):
    """Compute residue states s = m mod 2^k for each step."""
    n_states = 1 << (k - 1)
    mask = (1 << k) - 1
    residues = np.zeros((limit, MAX_ODD_STEPS), dtype=np.int32)
    
    for i in range(limit):
        L = step_count[i]
        for j in range(L):
            m = m_history[i, j]
            residues[i, j] = int(m & mask) >> 1
    return residues


def build_transition_kernel(residues, step_count, absorbed, k, K, limit):
    """Build empirical transition counts C(s,s') and hazard h(s)."""
    n_states = 1 << (k - 1)
    C = np.zeros((n_states, n_states), dtype=np.int64)
    N = np.zeros(n_states, dtype=np.int64)
    hazard = np.zeros(n_states, dtype=np.float64)
    
    for i in range(limit):
        if not absorbed[i]:
            continue
        L = step_count[i]
        for j in range(L - 1):
            s = residues[i, j]
            sp = residues[i, j + 1]
            if s < n_states and sp < n_states:
                C[s, sp] += 1
                N[s] += 1
        
        if L > 0:
            s = residues[i, L - 1]
            if s < n_states:
                N[s] += 1
                hazard[s] += 1
    
    for s in range(n_states):
        if N[s] > 0:
            hazard[s] = hazard[s] / N[s]
    
    return C, N, hazard


def compute_eigenvalues(Q):
    """Compute eigenvalues of sub-stochastic matrix Q."""
    vals, vecs = eig(Q)
    idx = np.argsort(np.abs(vals))[::-1]
    vals = vals[idx]
    return np.real(vals)


def spectral_clustering(Q, n_clusters=2):
    """Simple spectral clustering based on second eigenvector signs."""
    vals, vecs = eig(Q)
    idx = np.argsort(np.abs(vals))[::-1]
    vals = vals[idx]
    vecs = vecs[:, idx]
    
    v2 = np.real(vecs[:, 1])
    basin = np.where(v2 >= 0, 1, 0)
    return vals, v2, basin


def assign_basin(residues, step_count, basin_labels, limit):
    """Assign basin label to each trajectory based on initial residue (from full history)."""
    basins = np.zeros(limit, dtype=np.int8)
    for i in range(limit):
        if step_count[i] > 0:
            s = residues[i, 0]
            basins[i] = basin_labels[s]
    return basins


def assign_basin_from_residues(init_residues, step_count, basin_labels, limit):
    """Assign basin label to each trajectory based on initial residue (single value)."""
    basins = np.zeros(limit, dtype=np.int8)
    for i in range(limit):
        if step_count[i] > 0:
            s = init_residues[i]
            basins[i] = basin_labels[s]
    return basins


def absorption_time_statistics(step_count, absorbed, basins, limit):
    """Compute absorption-time statistics by basin."""
    tau = step_count.copy()
    tau[~absorbed] = MAX_ODD_STEPS
    
    basin_plus = basins == 1
    basin_minus = basins == 0
    
    tau_plus = tau[basin_plus & absorbed]
    tau_minus = tau[basin_minus & absorbed]
    
    pi_plus = np.sum(basin_plus) / limit
    pi_minus = np.sum(basin_minus) / limit
    
    return tau, tau_plus, tau_minus, pi_plus, pi_minus


def neighbor_coupling_test(ns, basins, tau, limit):
    """Test basin coupling between consecutive integers."""
    same_basin = 0
    diff_basin = 0
    
    for i in range(limit - 1):
        if basins[i] == basins[i + 1]:
            same_basin += 1
        else:
            diff_basin += 1
    
    p_diff = diff_basin / (limit - 1)
    
    valid = (ns[:-1] > 0) & (ns[1:] > 0)
    tau_n = tau[:-1][valid]
    tau_np1 = tau[1:][valid]
    
    if len(tau_n) > 100:
        r, p_val = pearsonr(tau_n, tau_np1)
    else:
        r, p_val = 0.0, 1.0
    
    return p_diff, r, p_val


def lognormal(x, a, mu, s):
    x_safe = np.where(x <= 0, 1e-9, x)
    return (a / (x_safe * s)) * np.exp(-(np.log(x_safe) - mu) ** 2 / (2 * s ** 2))


def double_lognormal(x, a1, mu1, s1, a2, mu2, s2):
    return lognormal(x, a1, mu1, s1) + lognormal(x, a2, mu2, s2)


def _bic44(y_obs, y_pred, k):
    rss = np.sum((y_obs - y_pred) ** 2)
    n = len(y_obs)
    if rss <= 0:
        return np.inf
    return n * np.log(rss / n) + k * np.log(n)


def fit_bic(bin_centers, hist_density):
    """Fit uni- and bi-lognormal, return delta BIC."""
    x, y = bin_centers, hist_density
    med = np.average(x, weights=np.maximum(y, 1e-12))
    log_med = np.log(max(med, 1))
    peak = np.max(y)
    
    best_uni = np.inf
    for p0 in [[peak * med * 0.5, log_med, 0.5], [1.5, 5.0, 0.5]]:
        try:
            p, _ = curve_fit(lognormal, x, y, p0=p0, maxfev=5000,
                           bounds=([0, 0, 0.01], [np.inf, 20, 5]))
            b = _bic44(y, lognormal(x, *p), 3)
            if b < best_uni:
                best_uni = b
                popt_uni = p
        except:
            pass
    bic_uni = best_uni
    
    best_bi = np.inf
    for p0 in [[peak * med * 0.3, log_med - 0.3, 0.3, peak * med * 0.2, log_med + 0.3, 0.4]]:
        try:
            p, _ = curve_fit(double_lognormal, x, y, p0=p0, maxfev=5000,
                           bounds=([0, 0, 0.01, 0, 0, 0.01], [np.inf, 20, 5, np.inf, 20, 5]))
            b = _bic44(y, double_lognormal(x, *p), 6)
            if b < best_bi:
                best_bi = b
                popt_bi = p
        except:
            pass
    bic_bi = best_bi
    
    return bic_bi - bic_uni, popt_uni if best_uni < np.inf else None, popt_bi if best_bi < np.inf else None


def _hist_and_bic(data, bins_count):
    """Compute histogram centers/density and ΔBIC; return empty arrays + nan if no data."""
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
    delta_bic, _, _ = fit_bic(centers, hist)
    return centers, hist, delta_bic

def run_exp45():
    print("\n" + "=" * 60)
    print("[Exp 45] Quasi-stationary basins on accelerated odd map")
    print("=" * 60)
    
    results = {}
    
    for k in K_VALUES:
        print(f"\n{'─'*60}")
        print(f"k = {k} (states = {1 << (k-1)}, K = {1 << k})")
        print(f"{'─'*60}")
        
        K = 1 << k
        
        print(f"\n  Building trajectories for {N_WALKS:,} integers...")
        steps, absorbed, init_residues, C, N, h = _build_trajectories(N_WALKS, MAX_ODD_STEPS, K, k)
        n_absorbed = np.sum(absorbed)
        print(f"    Absorbed: {n_absorbed:,} / {N_WALKS:,} ({100*n_absorbed/N_WALKS:.1f}%)")
        
        print(f"  Building transition kernel...")
        
        n_states = 1 << (k - 1)
        Q = np.zeros((n_states, n_states), dtype=np.float64)
        total_visits = np.zeros(n_states, dtype=np.float64)
        
        for s in range(n_states):
            total_visits[s] = N[s] + h[s]
        
        for s in range(n_states):
            if total_visits[s] > 0:
                for sp in range(n_states):
                    Q[s, sp] = C[s, sp] / total_visits[s]
        
        row_sums = Q.sum(axis=1)
        print(f"    Row sums: min={row_sums.min():.4f}, max={row_sums.max():.4f}")
        print(f"    Total visits per state: {N.sum() + h.sum()}")
        
        hazard_rate = np.zeros(n_states, dtype=np.float64)
        for s in range(n_states):
            if total_visits[s] > 0:
                hazard_rate[s] = h[s] / total_visits[s]
        
        print(f"  Spectral analysis...")
        vals, v2, basin_labels = spectral_clustering(Q)
        
        lambda1 = np.abs(vals[0])
        lambda2 = np.abs(vals[1])
        gap = lambda1 - lambda2
        print(f"    λ1 = {lambda1:.6f}, λ2 = {lambda2:.6f}, gap = {gap:.6f}")
        
        basins = assign_basin_from_residues(init_residues, steps, basin_labels, N_WALKS)
        
        tau, tau_plus, tau_minus, pi_plus, pi_minus = absorption_time_statistics(
            steps, absorbed, basins, N_WALKS)
        
        mean_plus = np.mean(tau_plus) if tau_plus.size > 0 else np.nan
        mean_minus = np.mean(tau_minus) if tau_minus.size > 0 else np.nan
        mean_plus_s = f"{mean_plus:.1f}" if np.isfinite(mean_plus) else "n/a"
        mean_minus_s = f"{mean_minus:.1f}" if np.isfinite(mean_minus) else "n/a"
        print(f"    Basin +: {pi_plus*100:.1f}%, τ mean = {mean_plus_s}")
        print(f"    Basin -: {pi_minus*100:.1f}%, τ mean = {mean_minus_s}")
        
        valid_tau = tau[absorbed]
        centers, hist, delta_bic = _hist_and_bic(valid_tau, 80)
        if np.isfinite(delta_bic):
            label = "BIMODAL" if delta_bic < -10 else "unimodal"
            print(f"    Overall ΔBIC = {delta_bic:+.1f} → {label}")
        else:
            print("    Overall ΔBIC = n/a (insufficient data)")
        
        centers_p, hist_p, delta_bic_p = _hist_and_bic(tau_plus, 50)
        centers_m, hist_m, delta_bic_m = _hist_and_bic(tau_minus, 50)
        
        delta_p_s = f"{delta_bic_p:+.1f}" if np.isfinite(delta_bic_p) else "n/a"
        delta_m_s = f"{delta_bic_m:+.1f}" if np.isfinite(delta_bic_m) else "n/a"
        print(f"    Basin + ΔBIC = {delta_p_s}, Basin - ΔBIC = {delta_m_s}")
        
        print(f"  Neighbor coupling test...")
        ns = np.arange(1, N_WALKS + 1)
        p_diff, r, p_val = neighbor_coupling_test(ns, basins, tau, N_WALKS)
        print(f"    P(diff basin) = {p_diff:.4f}, Corr(τ_n, τ_n+1) = {r:.4f} (p={p_val:.2e})")
        
        results[k] = {
            'lambda1': lambda1,
            'lambda2': lambda2,
            'gap': gap,
            'pi_plus': pi_plus,
            'pi_minus': pi_minus,
            'tau_plus_mean': np.mean(tau_plus),
            'tau_minus_mean': np.mean(tau_minus),
            'delta_bic': delta_bic,
            'delta_bic_p': delta_bic_p,
            'delta_bic_m': delta_bic_m,
            'p_diff_basin': p_diff,
            'tau_corr': r,
            'tau_pval': p_val,
            'Q': Q,
            'vals': vals,
            'v2': v2,
            'basin_labels': basin_labels,
            'tau': tau,
            'basins': basins,
            'absorbed': absorbed,
            'centers': centers,
            'hist': hist,
            'centers_p': centers_p,
            'hist_p': hist_p,
            'centers_m': centers_m,
            'hist_m': hist_m,
        }
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    
    print("\n| k | λ1 | λ2 | gap | π+ | π- | ΔBIC | ΔBIC+ | ΔBIC- | P(diff) | r(τ) |")
    print("|" + "-"*71 + "|")
    for k in K_VALUES:
        r = results[k]
        print(f"| {k} | {r['lambda1']:.4f} | {r['lambda2']:.4f} | {r['gap']:.4f} | "
              f"{r['pi_plus']:.2f} | {r['pi_minus']:.2f} | {r['delta_bic']:+.1f} | "
              f"{r['delta_bic_p']:+.1f} | {r['delta_bic_m']:+.1f} | {r['p_diff_basin']:.3f} | "
              f"{r['tau_corr']:+.3f} |")
    
    def _plot_hist(ax, centers, hist, color, label=None):
        if centers.size < 2 or hist.size == 0:
            return False
        width = centers[1] - centers[0]
        ax.bar(centers, hist, width=width, alpha=0.5, color=color, label=label)
        return True

    fig, axes = plt.subplots(4, 3, figsize=(16, 16))
    fig.suptitle("Exp 45 — Quasi-stationary basins on Syracuse map", fontsize=14, y=0.98)
    
    for col, k in enumerate(K_VALUES[:3]):
        ax = axes[0, col]
        r = results[k]
        has_data = _plot_hist(ax, r['centers'], r['hist'], color='steelblue')
        if not has_data:
            ax.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax.transAxes)
        bimod = "BIMODAL" if np.isfinite(r['delta_bic']) and r['delta_bic'] < -10 else "unimodal"
        ax.set_title(f"k={k} τ dist, ΔBIC={r['delta_bic']:+.1f} ({bimod})", fontsize=10)
        ax.set_xlabel("Absorption time (odd steps)")
        ax.set_ylabel("Density")
    
    ax = axes[0, 2]
    gaps = [results[k]['gap'] for k in K_VALUES]
    ax.bar(K_VALUES, gaps, color='steelblue', edgecolor='black')
    ax.set_xlabel("k")
    ax.set_ylabel("Spectral gap λ1 - |λ2|")
    ax.set_title("Spectral gap vs k", fontsize=10)
    ax.set_xticks(K_VALUES)
    
    for col, k in enumerate(K_VALUES[:3]):
        ax = axes[1, col]
        r = results[k]
        has_p = _plot_hist(ax, r['centers_p'], r['hist_p'], color='green', label='Basin +')
        has_m = _plot_hist(ax, r['centers_m'], r['hist_m'], color='red', label='Basin -')
        if not (has_p or has_m):
            ax.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f"k={k} basin-conditioned τ", fontsize=10)
        ax.set_xlabel("Absorption time")
        ax.set_ylabel("Density")
        if has_p or has_m:
            ax.legend(fontsize=7)
    
    ax = axes[1, 2]
    pi_plus = [results[k]['pi_plus'] for k in K_VALUES]
    ax.bar(K_VALUES, pi_plus, color='steelblue', edgecolor='black')
    ax.axhline(0.5, color='red', ls='--', lw=1)
    ax.set_xlabel("k")
    ax.set_ylabel("π+ (basin + fraction)")
    ax.set_title("Basin balance", fontsize=10)
    ax.set_xticks(K_VALUES)
    
    for col, k in enumerate(K_VALUES[:3]):
        ax = axes[2, col]
        r = results[k]
        vals = r['vals'][:10]
        ax.bar(np.arange(len(vals)), np.abs(vals), color='steelblue', edgecolor='black')
        ax.axhline(1.0, color='red', ls='--', lw=1)
        ax.set_xlabel("Eigenvalue index")
        ax.set_ylabel("|λ|")
        ax.set_title(f"k={k} spectrum", fontsize=10)
    
    ax = axes[2, 2]
    lambda1s = [results[k]['lambda1'] for k in K_VALUES]
    ax.plot(K_VALUES, lambda1s, 'bo-', lw=2, markersize=8)
    ax.axhline(1.0, color='red', ls='--', lw=1)
    ax.set_xlabel("k")
    ax.set_ylabel("λ1 (leading eigenvalue)")
    ax.set_title("λ1 vs k", fontsize=10)
    ax.set_xticks(K_VALUES)
    
    ax = axes[3, 0]
    p_diffs = [results[k]['p_diff_basin'] for k in K_VALUES]
    ax.bar(K_VALUES, p_diffs, color='steelblue', edgecolor='black')
    ax.axhline(0.5, color='red', ls='--', lw=1)
    ax.set_xlabel("k")
    ax.set_ylabel("P(diff basin)")
    ax.set_title("Neighbor basin difference", fontsize=10)
    ax.set_xticks(K_VALUES)
    
    ax = axes[3, 1]
    rs = [results[k]['tau_corr'] for k in K_VALUES]
    colors = ['steelblue' if r >= 0 else 'salmon' for r in rs]
    ax.bar(K_VALUES, rs, color=colors, edgecolor='black')
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel("k")
    ax.set_ylabel("Corr(τ_n, τ_{n+1})")
    ax.set_title("Neighbor τ correlation", fontsize=10)
    ax.set_xticks(K_VALUES)
    
    ax = axes[3, 2]
    ax.axis('off')
    table_data = []
    for k in K_VALUES:
        r = results[k]
        if np.isfinite(r['delta_bic']):
            bimod = "Yes" if r['delta_bic'] < -10 else "No"
        else:
            bimod = "n/a"
        table_data.append([str(k), f"{r['lambda1']:.4f}", f"{r['gap']:.4f}",
                         f"{r['delta_bic']:+.1f}", bimod, f"{r['tau_corr']:+.3f}"])
    table = ax.table(
        cellText=table_data,
        colLabels=['k', 'λ1', 'gap', 'ΔBIC', 'Bimod?', 'r(τ)'],
        loc='center',
        cellLoc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)
    ax.set_title("Summary", fontsize=10, pad=20)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = "figures/45_quasi_stationary_basins.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nFigure saved → {out_path}")


if __name__ == "__main__":
    run_exp45()
