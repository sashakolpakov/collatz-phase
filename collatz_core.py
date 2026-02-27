# -*- coding: utf-8 -*-
"""
Core library for Collatz phase-transition analysis.

Classes:
    CollatzHistogram      – parallel stopping-time computation + parity matrix
    DistributionMixture   – BIC tournament over uni/bimodal Gauss & log-normal
    CollatzClassifier     – Bayesian & threshold classification, complexity approx.
"""

import numpy as np
from numba import njit, prange
from scipy.optimize import curve_fit
from scipy.stats import entropy
from scipy.sparse import csr_matrix


# ── Fitting primitives ──────────────────────────────────────────────────────

def gaussian(x, a, m, s):
    return a * np.exp(-(x - m) ** 2 / (2 * s ** 2))

def lognormal(x, a, mu, s):
    x_safe = np.where(x <= 0, 1e-9, x)
    return (a / (x_safe * s)) * np.exp(-(np.log(x_safe) - mu) ** 2 / (2 * s ** 2))

def double_gaussian(x, a1, m1, s1, a2, m2, s2):
    return gaussian(x, a1, m1, s1) + gaussian(x, a2, m2, s2)

def double_lognormal(x, a1, mu1, s1, a2, mu2, s2):
    return lognormal(x, a1, mu1, s1) + lognormal(x, a2, mu2, s2)


# ── Histogram computation (numba-parallel) ──────────────────────────────────

@njit(parallel=True)
def _compute_collatz(limit, max_time, lengths_out):
    cache_size = 1_000_000
    cache = np.zeros(cache_size, dtype=np.int32)
    hist = np.zeros(max_time, dtype=np.int64)
    for i in prange(1, limit + 1):
        n, steps = i, 0
        while n > 1:
            if n < cache_size and cache[n] != 0:
                steps += cache[n]
                break
            if n & 1:
                n = (3 * n + 1) // 2
                steps += 2
            else:
                n //= 2
                steps += 1
        if i < cache_size:
            cache[i] = steps
        lengths_out[i - 1] = steps
        hist[min(steps, max_time - 1)] += 1
    return hist


class CollatzHistogram:
    """Compute and hold stopping-time histogram + per-integer lengths."""

    def __init__(self, limit, max_time=1000):
        self.limit = limit
        self.max_time = max_time
        self.x = np.arange(max_time)
        self.y = None
        self.lengths = None

    def compute(self):
        print(f"Computing stopping times for N = {self.limit:,} ...")
        self.lengths = np.zeros(self.limit, dtype=np.int32)
        hist = _compute_collatz(self.limit, self.max_time, self.lengths)
        self.y = hist / hist.sum()
        return self

    def build_parity_matrix(self, L=None):
        """Sparse (N × L) binary matrix: 1 where iterate was odd."""
        if self.lengths is None:
            raise ValueError("Call compute() first.")
        if L is None:
            L = int(self.lengths.max())
        rows, cols = [], []
        for i in range(1, self.limit + 1):
            n, step = i, 0
            max_steps = self.lengths[i - 1]
            while step < max_steps and n > 1:
                if n & 1:
                    cols.append(step)
                    rows.append(i - 1)
                    n = 3 * n + 1
                else:
                    n //= 2
                step += 1
        X = csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(self.limit, L),
        )
        return X, L


# ── Distribution tournament ─────────────────────────────────────────────────

class DistributionMixture:
    """BIC tournament: unimodal vs bimodal × Gaussian vs log-normal."""

    MODELS = {
        "Uni-Gauss": (gaussian,          [0.02, 150, 50]),
        "Bi-Gauss":  (double_gaussian,    [0.015, 110, 30, 0.01, 240, 60]),
        "Uni-Log":   (lognormal,          [1.5, 5.0, 0.5]),
        "Bi-Log":    (double_lognormal,   [1.5, 4.7, 0.3, 1.0, 5.5, 0.4]),
    }

    def __init__(self, x, y):
        self.x, self.y = x, y
        self.results = {}
        self.best_name = None
        self.crossover = None
        self.d_prime = None

    def _bic(self, func, params):
        rss = np.sum((self.y - func(self.x, *params)) ** 2)
        n = len(self.x)
        return n * np.log(rss / n) + len(params) * np.log(n)

    def run_tournament(self):
        print("\n--- Model Tournament ---")
        for name, (func, guess) in self.MODELS.items():
            try:
                p, _ = curve_fit(func, self.x, self.y, p0=guess, maxfev=5000)
                if "Bi" in name and p[1] > p[4]:
                    p = p[[3, 4, 5, 0, 1, 2]]
                bic = self._bic(func, p)
                self.results[name] = {"params": p, "bic": bic, "func": func}
                print(f"  {name:10s}  BIC = {bic:.2f}")
            except Exception as e:
                print(f"  {name:10s}  FAILED ({e})")
        self.best_name = min(self.results, key=lambda k: self.results[k]["bic"])
        print(f"  Winner: {self.best_name}")
        self._compute_crossover()
        return self

    def _compute_crossover(self):
        if "Bi" not in self.best_name:
            return
        p = self.results[self.best_name]["params"]
        func = self.results[self.best_name]["func"]
        if "Gauss" in self.best_name:
            m1, m2 = p[1], p[4]
        else:
            m1, m2 = np.exp(p[1]), np.exp(p[4])
        x_scan = np.linspace(min(m1, m2), max(m1, m2), 2000)
        self.crossover = x_scan[np.argmin(func(x_scan, *p))]
        s1, s2 = p[2], p[5]
        self.d_prime = abs(m2 - m1) / np.sqrt((s1 ** 2 + s2 ** 2) / 2)
        print(f"  Crossover = {self.crossover:.1f},  d' = {self.d_prime:.3f}")


# ── Classifier ───────────────────────────────────────────────────────────────

class CollatzClassifier:
    """Bayesian soft-classifier over bimodal mixture + complexity tools."""

    def __init__(self, mixture, model_name=None):
        self.mix = mixture
        self.model_name = model_name or mixture.best_name
        r = mixture.results[self.model_name]
        self.params = r["params"]
        self.func = r["func"]
        self.crossover = mixture.crossover

    # ── posteriors ──

    def posterior(self, t):
        """Return (p_fast, p_slow) posterior probabilities for stopping time t."""
        p = self.params
        if "Bi" not in self.model_name:
            return np.ones_like(t, dtype=float), np.zeros_like(t, dtype=float)
        t = np.asarray(t, dtype=float)
        t = np.maximum(t, 1e-9)
        if "Gauss" in self.model_name:
            a1, m1, s1, a2, m2, s2 = p
            l1 = a1 * np.exp(-(t - m1) ** 2 / (2 * s1 ** 2))
            l2 = a2 * np.exp(-(t - m2) ** 2 / (2 * s2 ** 2))
        else:
            a1, mu1, s1, a2, mu2, s2 = p
            eps = 1e-12
            l1 = (a1 / (t * s1 + eps)) * np.exp(-(np.log(t) - mu1) ** 2 / (2 * s1 ** 2))
            l2 = (a2 / (t * s2 + eps)) * np.exp(-(np.log(t) - mu2) ** 2 / (2 * s2 ** 2))
        total = l1 + l2
        safe = total > 1e-308
        p1 = np.where(safe, l1 / np.where(safe, total, 1), 0.5)
        p2 = 1.0 - p1
        return p1, p2

    def max_posterior(self, t):
        """max(p_fast, p_slow) — 'purity' of assignment. 0.5 = maximally mixed."""
        p1, p2 = self.posterior(t)
        return np.maximum(p1, p2)

    def classify_ternary(self, lengths, confidence=0.9):
        """1 = fast, 2 = slow, 0 = ambiguous (green)."""
        p1, p2 = self.posterior(lengths)
        out = np.zeros(len(lengths), dtype=np.int8)
        out[p1 > confidence] = 1
        out[p2 > confidence] = 2
        return out

    # ── complexity ──

    @staticmethod
    def lz_complexity(seq):
        s = [str(x) for x in (seq.tolist() if isinstance(seq, np.ndarray) else seq)]
        d, cur, c = {}, "", 0
        for ch in s:
            cur += ch
            if cur not in d:
                d[cur] = True
                c += 1
                cur = ""
        return c

    @staticmethod
    def huffman_bits(seq):
        if len(seq) == 0:
            return 0.0
        _, counts = np.unique(seq, return_counts=True)
        h = entropy(counts / len(seq), base=2)
        return h * len(seq)
