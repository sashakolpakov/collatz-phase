# Collatz Stopping-Time Bimodality

An empirical investigation into why the Collatz stopping-time distribution is bimodal — 46 experiments across five phases, from statistical decomposition through symbolic dynamics to orbit-level mechanism analysis.

<p align="center">
  <img src="figures/32_markov_model.png" width="48%" alt="Markov model of stopping times"/>
  <img src="figures/41_orbit_topology.png" width="48%" alt="Orbit topology bifurcation"/>
</p>

## What this is

The [Collatz conjecture](https://en.wikipedia.org/wiki/Collatz_conjecture) asks whether iterating *n → 3n+1* (odd) or *n → n/2* (even) always reaches 1. The **stopping-time distribution** — how many steps each integer takes — has a distinctive bimodal shape: a large "fast" peak and a smaller "slow" shoulder. This project asks *why*.

46 experiments systematically test and eliminate proposed causes:

| Phase | Experiments | Focus |
|:-----:|:-----------:|-------|
| 1 | 1–18 | Statistical structure: is the bimodal decomposition real? |
| 2 | 19–21 | Entanglement: trajectory posteriors, conditional MI, density matrix |
| 3 | 22–26 | Stress-testing: alternative bases, synthetic nulls, generalized maps |
| 4 | 27–35 | Symbolic dynamics: parity sequences, Markov model, tree topology |
| 5 | 36–46 | Funnel anatomy, walk ablation, k-gram HMM, Syracuse basins, multi-basin spectral |

## Key findings

- **Bimodality is robust and real.** Bootstrap LR test gives p < 0.002; it survives removal of the n=27 bottleneck, alternative bases, and scale changes. 7 of 8 starting-height bands individually prefer bimodal fits (Exp 22, 35, 38).
- **A first-order Markov model explains 95% of the distribution** (KL = 0.053 nats), using only the forbidden 1→1 parity transition giving π(odd) ≈ 1/3 (Exp 32).
- **Bimodality is NOT a walk property.** All seven synthetic walk ablations (Exp 43) produce unimodal FPT distributions (ΔBIC = +5.8 to +14.3). k-gram parity-memory HMMs (k=1–5) are equally unimodal (Exp 44).
- **Bimodality originates in residue-class arithmetic.** The quasi-stationary spectral theory of the accelerated odd (Syracuse) map recovers bimodal absorption-time distributions for residue depth k ≥ 3 (ΔBIC ≤ −11, Exp 45) — the first positive mechanistic lead.
- **No hidden mechanism found.** Residue classes, spectral demons, drift shelves, orbit topology bifurcations, commitment points, k-gram HMM memory, and Syracuse basin partitions were all tested and ruled out for anti-correlation (Exp 10, 39–42, 44, 46).
- **Excursion ratio is the best single predictor** of fast/slow (η² = 0.107, Cohen's d = 1.38), but log(peak) is unimodal — no discrete bifurcation (Exp 41).
- **Information accumulates uniformly** across the orbit — no critical window determines the outcome (Exp 42).
- **Entanglement between neighboring integers** is real and structured: early-merging pairs are correlated, late-merging pairs are anti-correlated at r ≈ −0.89 (Exp 26, 29). This anti-correlation is not reproduced by any local parity-memory or residue-state model (Exp 44, 46).

## Running the experiments

```bash
pip install numpy scipy numba matplotlib

# Each phase script runs its experiments and saves figures
python phase1_preliminary.py    # Exp 1–18
python phase2_superposition.py  # Exp 19–21
python phase3_confirmation.py   # Exp 22–26
python phase4_dynamics.py       # Exp 27–35
python phase5_structure.py       # Exp 36–46 (includes standalone exp44/exp45)
```

Phase 5 runs experiments 36–38 on 10M integers, then 39–43 on a 200K subset, then 44–46 (k-gram HMM, Syracuse basins, multi-basin spectral). Exp 44 and 45 also have standalone scripts. Total runtime is ~30 minutes on a modern laptop.

## Project structure

```
collatz_core.py              Core library: CollatzHistogram, fitting, Numba kernels
phase1_preliminary.py        Experiments 1–18
phase2_superposition.py      Experiments 19–21
phase3_confirmation.py       Experiments 22–26
phase4_dynamics.py           Experiments 27–35
phase5_structure.py          Experiments 36–46
exp44_coupled_hmm.py         Exp 44 standalone: k-gram parity-memory HMM
exp45_quasi_stationary_basins.py  Exp 45 standalone: Syracuse quasi-stationary basins
experiments.md               Full writeup with all figures and findings
manuscript.tex               Paper draft
figures/                     All 46 experiment figures
```

## Detailed results

See **[experiments.md](experiments.md)** for the full writeup with figures, methodology, and interpretation for each experiment.

## Authors

Humam al-Jammas, Alexander Kolpakov, Aidan Rocke

## Citation

If you use this work, please cite:

```
al-Jammas, H., Kolpakov, A., & Rocke, A. (2026). Experimental study of the Collatz sequences.
```

Or see [CITATION.cff](CITATION.cff) for machine-readable citation metadata.
