# Collatz Stopping-Time Bimodality

An empirical investigation into why the Collatz stopping-time distribution is bimodal — 42 experiments across five phases, from statistical decomposition through symbolic dynamics to orbit-level mechanism analysis.

<p align="center">
  <img src="figures/32_markov_model.png" width="48%" alt="Markov model of stopping times"/>
  <img src="figures/41_orbit_topology.png" width="48%" alt="Orbit topology bifurcation"/>
</p>

## What this is

The [Collatz conjecture](https://en.wikipedia.org/wiki/Collatz_conjecture) asks whether iterating *n → 3n+1* (odd) or *n → n/2* (even) always reaches 1. The **stopping-time distribution** — how many steps each integer takes — has a distinctive bimodal shape: a large "fast" peak and a smaller "slow" shoulder. This project asks *why*.

42 experiments systematically test and eliminate proposed causes:

| Phase | Experiments | Focus |
|:-----:|:-----------:|-------|
| 1 | 1–18 | Statistical structure: is the bimodal decomposition real? |
| 2 | 19–21 | Entanglement: trajectory posteriors, conditional MI, density matrix |
| 3 | 22–26 | Stress-testing: alternative bases, synthetic nulls, generalized maps |
| 4 | 27–35 | Symbolic dynamics: parity sequences, Markov model, tree topology |
| 5 | 36–42 | Funnel anatomy, spectral analysis, drift, orbit topology, commitment |

## Key findings

- **Bimodality is robust.** It survives removal of the n=27 bottleneck, alternative basis decompositions, and scale changes (Exp 22, 38).
- **A first-order Markov model explains 95% of the distribution** (KL = 0.053 nats), using only the forbidden 1→1 parity transition giving π(odd) ≈ 1/3 (Exp 32).
- **No hidden mechanism found.** Residue classes, spectral demons, drift shelves, orbit topology bifurcations, and commitment points were all tested and ruled out (Exp 10, 39–42).
- **Excursion ratio is the best single predictor** of fast/slow (η² = 0.107, Cohen's d = 1.38), but log(peak) is unimodal — no discrete bifurcation (Exp 41).
- **Information accumulates uniformly** across the orbit — no critical window determines the outcome (Exp 42).
- **Entanglement between neighboring integers** is real and structured: early-merging pairs are correlated, late-merging pairs are anti-correlated at r ≈ −0.89 (Exp 26, 29).

## Running the experiments

```bash
pip install numpy scipy numba matplotlib

# Each phase script runs its experiments and saves figures
python phase1_preliminary.py    # Exp 1–18
python phase2_superposition.py  # Exp 19–21
python phase3_confirmation.py   # Exp 22–26
python phase4_dynamics.py       # Exp 27–35
python phase5_funnel.py         # Exp 36–42
```

Phase 5 runs experiments 36–38 on 10M integers, then 39–42 on a 200K subset. Total runtime is ~20 minutes on a modern laptop. Standalone scripts (`exp39_spectral.py`, `exp40_local_drift.py`, `exp41_orbit_topology.py`, `exp42_commitment.py`) can also be run individually.

## Project structure

```
collatz_core.py           Core library: CollatzHistogram, fitting, Numba kernels
phase1_preliminary.py     Experiments 1–18
phase2_superposition.py   Experiments 19–21
phase3_confirmation.py    Experiments 22–26
phase4_dynamics.py        Experiments 27–35
phase5_funnel.py          Experiments 36–42
experiments.md            Full writeup with all figures and findings
manuscript.tex            Paper draft
figures/                  All 42 experiment figures
```

## Detailed results

See **[experiments.md](experiments.md)** for the full writeup with figures, methodology, and interpretation for each experiment.
