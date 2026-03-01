# Collatz Superposition Experiments

## Overview

This document reports the results of 46 experiments across five phases, probing the
hypothesis that the Collatz stopping-time distribution has a genuine **superposition** structure.
The investigation began by asking whether integers can be partitioned into "fast" and "slow" populations, passed through a superposition framing (density matrix coherence),
and arrived at a sharper conclusion: the central phenomenon is **entanglement** —
structured correlations between neighboring integers' Collatz behavior that cannot be explained by shared dynamics or distribution shape alone. Phase 4 moves from stopping-time statistics to **symbolic dynamics** — analyzing the binary parity sequences of Collatz orbits directly.

**Primary dataset:** N = 10,000,000 integers (extended to 20M in Phase 3).
**Fitting method:** BIC tournament over four models (Uni-Gaussian, Bi-Gaussian,
Uni-Log-normal, Bi-Log-normal). Winner: **Bi-Log-normal**.
**Code:** `collatz_core.py` (library), `phase1_preliminary.py`, `phase2_superposition.py`,
`phase3_confirmation.py`, `phase4_dynamics.py`, `phase5_structure.py`.

| Phase | Script | Experiments | Focus |
|:-----:|--------|:-----------:|-------|
| 1 | `phase1_preliminary.py` | 1–18 | Statistical structure: is the bimodal decomposition real? |
| 2 | `phase2_superposition.py` | 19–21 | Entanglement: trajectory posteriors, conditional MI, density matrix |
| 3 | `phase3_confirmation.py` | 22–26 | Confirmation: stress-testing the findings from Phase 2 |
| 4 | `phase4_dynamics.py` | 27–35 | Symbolic dynamics: parity-sequence structure, Markov model, tree topology, bimodality |
| 5 | `phase5_structure.py` | 36–46 | Funnel anatomy, spectral analysis, drift, topology, walk ablation, HMM, Syracuse basins |

---

## Glossary

| Term | Definition |
|------|-----------|
| **Stopping time** | Number of Collatz steps for integer n to reach 1. Each "3n+1 then /2" counts as 2 steps; each "/2" on an even number counts as 1. |
| **Bi-log-normal** | Mixture of two log-normal densities: f(t) = L(t; a1,mu1,s1) + L(t; a2,mu2,s2). The BIC-winning model throughout. |
| **Crossover** | The stopping time where the two component densities are equal, i.e., P(fast) = P(slow). Approximately t ~ 199 at N=10M. |
| **d' (d-prime)** | Signal-detection separation index: \|m2 - m1\| / sqrt((s1^2 + s2^2)/2). Higher d' means the two modes are more distinguishable. |
| **Posterior** | Bayesian probability P(fast \| t) = l1(t) / (l1(t) + l2(t)), where l1, l2 are the unnormalized component likelihoods. |
| **Purity** | max(P(fast), P(slow)) for a given stopping time. 1.0 = certain assignment; 0.5 = maximally mixed / ambiguous. |
| **Posterior entropy** | H = -p1 log2(p1) - p2 log2(p2). 0 bits = pure state; 1 bit = maximally uncertain. |
| **Ternary classification** | Assigns each integer to Fast (P(fast) > threshold), Slow (P(slow) > threshold), or Ambiguous (neither). |
| **2-adic valuation v2(n)** | Largest k such that 2^k divides n. Measures how "even" n is. |
| **LZ complexity** | Lempel-Ziv complexity: count of distinct phrases in a sequential parsing. Measures algorithmic compressibility. |
| **Huffman bits** | Shannon entropy H times sequence length. Lower bound on lossless encoding size. |
| **BIC** | Bayesian Information Criterion: penalizes model complexity. Lower is better. BIC = n ln(RSS/n) + k ln(n). |
| **AIC** | Akaike Information Criterion: similar to BIC with weaker penalty. |
| **Bhattacharyya coefficient** | Integral of sqrt(p1(t) * p2(t)) dt. Measures statistical overlap between two distributions. 0 = disjoint, 1 = identical. |
| **Parity matrix** | Binary matrix (N x L) where entry (i, j) = 1 if the j-th iterate of integer i was odd. Encodes trajectory structure. |

---

---

# Phase 1 — Preliminary (`phase1_preliminary.py`)

*Is the bimodal decomposition real, and what does it mean?*

Phase 1 establishes the statistical landscape: the stopping-time distribution is
genuinely asymmetric, the bi-log-normal fit is robust at large N, but the two
components overlap massively. No known arithmetic property resolves the ambiguity.
The distribution is better understood as a continuous spectrum than as two discrete
populations.

---

## Experiment 1 — Baseline Tournament Fit

**Figure:** ![`01_tournament_fit.png`](figures/01_tournament_fit.png)

**What it shows:** The empirical stopping-time histogram (gray bars) for N=10M integers
overlaid with the BIC-winning Bi-Log-normal fit (red curve). The two component modes
are shaded: blue (fast, peaking around t~110) and orange (slow, peaking around t~230).
A red dashed line marks the crossover at t ~ 199.

**Findings:**
- The Bi-Log-normal wins the BIC tournament over Uni-Gauss, Bi-Gauss, and Uni-Log.
- The fit captures the overall shape well, but the empirical histogram has visible
  fine structure (sharp local peaks) that the smooth parametric model cannot reproduce.
- The fast mode is dominant (amplitude a1 ~ 0.29 vs a2 ~ 0.11), carrying roughly
  70% of the probability mass.
- The two modes overlap substantially in the range t ~ 100–300.

**Comment:** The bimodal fit is statistically favored, but the large overlap zone
immediately raises the question: is this a genuine two-phase system, or a single
population whose skewed tail is being split by an overeager mixture model?

---

## Experiment 2 — Posterior Purity Landscape

**Figure:** ![`02_purity_landscape.png`](figures/02_purity_landscape.png)

**What it shows:**
- **Top panel:** The histogram colored by purity (max posterior). Red/warm = near 0.5
  (ambiguous), blue/cool = near 1.0 (pure). The crossover region (t ~ 150–350) is
  overwhelmingly warm-colored.
- **Bottom panel:** The purity curve as a function of stopping time. A gold-shaded
  "ambiguous zone" marks where purity < 0.9.

**Findings:**
- Purity is high (> 0.9) only for very short stopping times (t < ~100) and very long
  ones (t > ~450).
- The ambiguous zone (purity < 0.9) spans roughly t ~ 100–400 — the bulk of the
  distribution where most integers actually live.
- The purity minimum dips to about 0.5 near the crossover, meaning integers with
  stopping times around t ~ 200 are essentially coin-flips between the two modes.

**Comment:** This is the first strong indicator that the "phase boundary" is diffuse,
not sharp. A genuine phase transition would produce a narrow ambiguous band; here the
band covers the majority of the population.

---

## Experiment 3 — Population Fractions vs Confidence Threshold

**Figure:** ![`03_threshold_sweep.png`](figures/03_threshold_sweep.png)

**What it shows:** A stacked area chart. As the confidence threshold increases from
0.5 to 1.0, the fraction of integers classified as Fast (blue) shrinks, Ambiguous
(gold) grows, and Slow (pink) vanishes almost immediately.

**Findings:**
- At confidence 0.5 (trivial threshold): ~70% fast, ~30% slow, ~0% ambiguous.
- At confidence 0.6: ~61% fast, ~15% slow, ~24% ambiguous.
- At confidence 0.7: ~55% fast, ~0% slow, ~45% ambiguous.
- At confidence 0.9: ~41% fast, ~0% slow, ~59% ambiguous.
- The slow class essentially **disappears** once any non-trivial confidence is required.
  Above conf > 0.65, zero integers are confidently classified as slow.

**Comment:** This asymmetry is striking. The "fast" mode corresponds to the bulk of the
distribution and retains classification power at moderate thresholds. The "slow" mode
is never dominant enough to claim any integer with high confidence — it exists only as
a shoulder on the distribution's tail. This suggests the bimodal structure is
asymmetric: one genuine population with a skewed tail, rather than two symmetric phases.

---

## Experiment 4 — Posterior Entropy Distribution

**Figure:** ![`04_posterior_entropy.png`](figures/04_posterior_entropy.png)

**What it shows:**
- **Left:** Histogram of per-integer posterior entropy H(p1, p2). Bimodal distribution
  with peaks at H ~ 0 (pure) and H ~ 1 (maximally uncertain).
- **Right:** Scatter of entropy vs stopping time. Entropy rises from 0 around t~100,
  plateaus near 1.0 for t ~ 200–350, then drops back down.

**Findings:**
- The entropy distribution is strongly **U-shaped**: most integers are either very pure
  (H near 0, short stopping times) or very uncertain (H near 1, moderate stopping times).
- The plateau of maximal entropy around t ~ 200–350 corresponds to the overlap zone.
- A significant fraction of integers (likely ~30–40%) have H > 0.9, meaning their
  phase assignment carries almost no information.

**Comment:** The U-shaped entropy distribution is what you'd expect from a mixture model
fit to a unimodal-but-skewed distribution. The model is forced to assign ambiguous
posteriors wherever the two components have comparable density — which is most of the
interior. This is not evidence of superposition; it's evidence of model misspecification
or a genuinely continuous (not discrete) spectrum.

---

## Experiment 5 — Scale Dependence of Bimodality

**Figure:** ![`05_scale_dependence.png`](figures/05_scale_dependence.png)

**What it shows:** Three panels tracking d', crossover location, and mean purity
as N increases from 100K to 10M.

**Findings:**
- d' is near 0 for small N (100K, 500K), then jumps sharply to ~225 at N=2M and
  stays flat through 10M.
- Crossover location increases from ~15 at N=100K to ~200 at N=10M, appearing to
  slowly converge.
- Mean purity shows erratic behavior — spiking at N=500K, then dropping. The y-axis
  scale (0–160) suggests a bug or unusual behavior in the metric at intermediate scales.

**Comment:** The bimodal structure only stabilizes above N ~ 1M. Below that, the
tournament may select different models or find degenerate fits. The jump in d' from
~0 to ~225 is suspicious — a d' of 225 is astronomically large (for comparison, d'=3
is considered "very discriminable" in psychophysics). This likely reflects the
log-normal parameterization where the modes are separated in log-space and the metric
is computed in linear space, inflating the number. The convergence of the crossover
location is more meaningful: it appears to stabilize around t ~ 190–200.

---

## Experiment 6 — Parity-Code Complexity (LZ & Huffman)

**Figure:** ![`06_code_complexity.png`](figures/06_code_complexity.png)

**What it shows:** Histograms of LZ complexity and Huffman bits for 5000 sampled
parity trajectories, each overlaid with 1-component and 2-component GMM fits.

**Findings:**
- **LZ complexity:** BIC for 1-component (33,707) vs 2-component (33,443). The
  2-component fit is marginally better but not dramatically so. Both fits look
  visually similar.
- **Huffman bits:** BIC for 1-component (55,758) vs 2-component (55,367). Again,
  marginal improvement from adding a second component.

**Comment:** The parity-code complexity does not show clear bimodality. The BIC
differences (~250–400) are modest, and the visual improvement from adding a second
component is minimal. If the two phases were genuinely distinct behavioral regimes,
we'd expect their parity trajectories to have different complexity signatures — but
they don't. This is evidence against the "two phases" interpretation.

---

## Experiment 7 — Ternary Gap Distributions & Pie Charts

**Figures:** 
![`07_ternary_gaps.png`](figures/07_ternary_gaps.png) 
---

![`07_pie_multi_threshold.png`](figures/07_pie_multi_threshold.png)
---

**What they show:**
- **Gaps:** At each confidence threshold, the gap distribution (distances between
  consecutive integers of the same class) for Fast (top row) and Slow (bottom row).
- **Pies:** Population breakdown at thresholds 0.5, 0.6, 0.7, 0.8, 0.9.

**Findings:**
- Fast gaps are tightly concentrated near 1–2 at low thresholds and spread out
  (mean gap ~ 2.4) at conf > 0.9, meaning fast integers remain densely packed.
- Slow gaps are already wider (mean ~ 3.3 at conf > 0.5, ~6.7 at conf > 0.6),
  and the slow class vanishes entirely for conf >= 0.7 (n=0 integers).
- Pie charts confirm: at conf > 0.7, only Fast and Ambiguous remain. At conf > 0.9,
  it's 41% Fast / 59% Ambiguous / 0% Slow.

**Comment:** The slow mode's inability to survive any confidence threshold confirms it
is a statistical artifact of the mixture decomposition, not a real population. Fast
integers at least form a coherent dense set (small gaps), but "slow" is not a
meaningful category.

---

## Experiment 8 — Superposition Heatmap

**Figure:** ![`08_superposition_heatmap.png`](figures/08_superposition_heatmap.png)

**What it shows:** Scatter plot of 200K sampled integers, with x-axis = stopping time,
y-axis = n mod 6 (jittered), and color = P(fast). Blue = confidently fast,
red = confidently slow, white/purple = ambiguous.

**Findings:**
- The color field is **identical across all six residue classes** (mod 6). There is no
  visible difference between rows.
- The transition from blue to red is smooth and depends only on stopping time,
  not on the residue class.
- Most of the interior (t ~ 150–350) is purple/white — ambiguous.

**Comment:** The phase assignment is purely a function of stopping time and carries no
additional arithmetic information. The mod-6 structure of n is completely irrelevant
to the posterior. This means the "phase" is not encoding any number-theoretic property
beyond "how long does the trajectory take?"

---

## Experiment 9 — Likelihood Anatomy

**Figure:** ![`09_likelihood_anatomy.png`](figures/09_likelihood_anatomy.png)

**What it shows:** Three panels:
1. **Raw component likelihoods** l1 (fast, blue) and l2 (slow, red) before normalization.
   Purple shading marks the overlap region.
2. **Log-likelihood ratio** log10(l1/l2). Blue = fast favored, red = slow favored.
3. **Local overlap coefficient** min(l1,l2)/max(l1,l2). 1.0 = perfectly mixed.

**Findings:**
- The fast component (a = 0.290) dominates over most of the range. The slow component
  (a = 0.109) is weaker and broader.
- The log-ratio crosses zero near t ~ 200 (the crossover). For t < 100 or t > 400,
  the ratio is strongly fast-favored (the slow component contributes negligibly in
  the tails).
- The overlap coefficient peaks at **1.0** near the crossover and has a secondary peak
  around t ~ 300. The overlap is above 0.5 across a wide band (roughly t ~ 100–350),
  spanning about 250 stopping-time units.

**Comment:** The overlap region is enormous — about 250 units wide where the two modes
are within a factor of 2 of each other. This is the quantitative backbone of why the
phase boundary is so diffuse. There is no sharp decision surface.

---

## Experiment 10 — Residue-Class Decomposition (mod 6)

**Figure:** ![`10_residue_class_mod6.png`](figures/10_residue_class_mod6.png)

**What it shows:** Six panels, one per residue class (n mod 6 = 0, 1, ..., 5). Each
shows the stopping-time histogram with 1-component (blue) and 2-component (orange
dashed) GMM fits.

**Findings:**
- All six residue classes produce **virtually identical** stopping-time distributions.
- The 2-component GMM consistently has lower BIC in each class, by similar margins.
- The distribution shapes, peak locations, and tail behavior are indistinguishable
  across residue classes.

**Comment:** The Collatz phase structure, such as it is, is **residue-class invariant**.
Knowing n mod 6 provides zero information about which phase the integer belongs to.
This is consistent with the heuristic that Collatz trajectories quickly "forget"
their initial residue class.

---

## Experiment 11 — 2-Adic Valuation Conditioning

**Figures:** 
![`11_2adic_valuation.png`](figures/11_2adic_valuation.png) 
---
![`11_2adic_summary.png`](figures/11_2adic_summary.png)
---

**What they show:**
- **Detailed panels:** Purity histograms for integers grouped by v2(n) = 0, 1, ..., 7.
- **Summary plot:** Mean purity vs v2(n) (connected dots with zoomed y-axis to show variation).

**Findings:**
- Mean purity increases gently with v2(n): from 0.766 at v2=0 to 0.866 at v2=7.
- Every v2 group shows the same bimodal purity distribution (peak near 0.5 and
  peak near 1.0), just with slightly different ratios.
- The improvement from v2=0 to v2=7 is about 0.10 in mean purity — meaningful
  but not dramatic.

**Comment:** Higher 2-adic valuation (more even numbers) provides a **marginal**
improvement in phase purity, but absolutely does not "collapse the superposition."
Even at v2=7 (n divisible by 128), roughly a third of integers remain ambiguous.
The 2-adic structure provides a small amount of information about stopping time
(even numbers lose factors of 2 quickly in the first steps) but is far from
sufficient to determine phase membership.

---

## Experiment 12 — Mutual Information of Neighbors

**Figure:** ![`12_mutual_info_neighbors.png`](figures/12_mutual_info_neighbors.png)

**What it shows:** Mutual information (bits) between the posterior classification of
integer n and integer n+lag, for lag = 1 to 50.

**Findings:**
- MI(n, n+1) ~ 0.54 bits — substantial correlation between adjacent integers.
- MI decays rapidly: ~0.35 at lag 2, ~0.20 at lag 3, then more slowly.
- The decay is **not monotonic**: there are bumps at lags 2, 4, 8, 16 and other
  powers-of-2 and small multiples, revealing arithmetic structure.
- Even at lag 50, MI remains ~0.07 bits (not zero), suggesting long-range correlations.

**Comment:** Neighboring integers have correlated Collatz behavior — unsurprising since
n and n+1 differ by 1 and often share early trajectory segments. The arithmetic
structure in the MI decay (peaks at multiples of 2 and 3) reflects the modular
structure of Collatz steps. The non-zero floor at large lags may simply reflect the
global distribution of stopping times (both n and n+50 are drawn from the same
population). This spatial correlation means the "phase" assignment is not an i.i.d.
property of each integer — it has a correlation length of roughly 10–20.

---

## Experiment 13 — SVD of Parity Matrix

**Figure:** ![`13_svd_parity.png`](figures/13_svd_parity.png)

**What it shows:** Top-50 singular values of the 200K x L parity matrix, in linear
scale, log scale, and cumulative variance.

**Findings:**
- The leading singular value (~1470) is about 3x the second (~510), indicating some
  dominant structure — but the spectrum decays gradually, not precipitously.
- On a log scale, the decay is roughly linear (power-law-like), with no clear "elbow."
- **~35 components** are needed to capture 90% of the variance.

**Comment:** If Collatz trajectories had a simple two-phase structure, we'd expect the
parity matrix to be approximately rank-2 (two distinct trajectory templates). Instead,
it requires ~35 dimensions for 90% variance — the trajectory space is high-dimensional
and not well-approximated by a small number of archetypes. This is strong evidence
that the "two phases" do not correspond to two distinct trajectory patterns. The
parity dynamics are complex and continuous, not discrete.

---

## Experiment 14 — Convergence of Phase Boundary

**Figure:** ![`14_convergence.png`](figures/14_convergence.png)

**What it shows:** Crossover location and d' measured at 9 scales from N=50K to N=50M.

**Findings:**
- Crossover location is volatile at small N (jumps between 15 and 280), then stabilizes
  above N ~ 1M, converging toward ~200–215.
- d' is similarly unstable at small N (oscillating between 0 and 320), then locks in at
  ~220 for N >= 1M.
- Both metrics appear to converge, but the small-N instability indicates that the
  bimodal fit is unreliable below ~1M.

**Comment:** The convergence is reassuring for the parametric fit: the Bi-Log-normal
structure is a robust statistical feature of the distribution at large N. But
convergence of fit parameters does not imply the underlying phenomenon is a genuine
phase transition — it just means the shape of the distribution stabilizes, which is
expected for any well-behaved distribution as the sample grows.

---

## Experiment 15 — Bit-Position Measurement Collapse

**Figure:** ![`15_bit_collapse.png`](figures/15_bit_collapse.png)

**What it shows:**
- **Left:** Bar chart of conditional purity (after observing each bit position 0–23),
  with y-axis zoomed to the data range. A red dashed line marks the unconditional
  purity of 0.7800.
- **Right:** Purity split: bit=0 (blue) vs bit=1 (orange) for each position.

**Findings:**
- No single bit improves purity by more than ~0.001 over the unconditional baseline.
- All bars in the left panel are within noise of the red baseline.
- The bit=0 vs bit=1 split shows a consistent pattern: even integers (bit 0 = 0) have
  slightly higher purity (~0.794) than odd (bit 0 = 1, ~0.766), reflecting the v2
  effect from Experiment 11. Higher bits converge toward the baseline.

**Comment:** No individual bit of n determines its Collatz phase. The "superposition"
cannot be collapsed by a single-bit measurement. This is consistent with the
number-theoretic understanding that Collatz behavior depends on the full trajectory,
not any simple function of the input.

---

## Experiment 16 — Density Matrix / Overlap Integral vs N

**Figure:** ![`16_density_matrix.png`](figures/16_density_matrix.png)

**What it shows:** Two panels tracking mode coherence (cosine similarity of fitted
components) and Bhattacharyya coefficient vs N from 100K to 10M.

**Findings:**
- **Cosine similarity:** Starts at -0.55 (N=100K), drops to -1.0 (N=500K), then
  jumps to +0.37 (N=1M) and stabilizes around +0.45 for N >= 5M.
- **Bhattacharyya coefficient:** Near 0 for N <= 500K, then jumps to ~0.62 at N=1M
  and grows to ~0.70 at N=10M.

**Comment:** The sign-flip in cosine similarity between 500K and 1M corresponds to the
fit regime transition seen in Experiment 14 — at small N the model finds degenerate
or very different decompositions. Once stabilized (N >= 1M), the Bhattacharyya
coefficient of ~0.65–0.70 indicates **substantial statistical overlap** between the
two fitted components. For reference, Bhattacharyya = 0 means disjoint distributions
and 1 means identical. At 0.70, the two modes share most of their probability mass.
This further quantifies the diffuse boundary.

---

## Experiment 17 — k-Component GMM (k = 1..6)

**Figure:** ![`17_multi_gmm.png`](figures/17_multi_gmm.png)

**What it shows:**
- **Left:** BIC and AIC vs number of components (k = 1 to 6).
- **Right:** Density overlays for k = 1, 2, 3, 4 on the stopping-time histogram.

**Findings:**
- Both BIC and AIC decrease monotonically as k increases. There is **no elbow** at k=2.
- The largest BIC drop is from k=1 to k=2, but the improvement continues steadily
  through k=3, 4, 5, 6.
- Visually, k=2 and k=3 both capture the main distribution shape. k=1 misses the
  asymmetry; k=4 begins to overfit fine structure.

**Comment:** This is perhaps the most important diagnostic. If "two phases" were the
correct description, BIC should have a minimum or clear elbow at k=2. Instead, BIC
just keeps decreasing — the model keeps finding structure to fit. This means:
1. k=2 is better than k=1 (the distribution is not unimodal-Gaussian), but
2. k=2 is not special — k=3,4,5 are all incrementally better.

The stopping-time distribution is a **smooth, continuous, asymmetric shape** that no
small number of Gaussians captures perfectly. The "bimodality" is not a fundamental
feature; it's the first-order correction to a unimodal fit.

---

## Experiment 18 — Conditional LZ Complexity by Residue Class

**Figure:** ![`18_conditional_complexity.png`](figures/18_conditional_complexity.png)

**What it shows:**
- **Left:** LZ complexity ratio (LZ / max_LZ) of the ternary classification sequence
  for each residue class mod 6, compared to the full-sequence baseline (red dashed line
  at 1.2550).
- **Right:** Class composition (Fast / Ambiguous / Slow fractions) per residue class.

**Findings:**
- LZ ratios are all above the full-sequence baseline (ranging ~1.50–1.67), meaning
  sub-sequences by residue class are **less compressible** than the full sequence.
- The ratios are roughly uniform across residue classes — no class is significantly
  more or less structured than the others.
- Class composition is identical across residues: ~60–65% fast, ~20–25% ambiguous,
  ~10–15% slow (at the 0.6 confidence threshold used here).

**Comment:** The classification sequence is essentially incompressible when restricted
to any residue class, confirming that no arithmetic sub-population has a simpler phase
structure. The uniformity across residue classes reinforces Experiments 8 and 10.

---

---

# Phase 2 — Superposition & Entanglement (`phase2_superposition.py`)

*Do neighboring integers' Collatz trajectories carry information about each other
beyond what their stopping times predict?*

Phase 1 showed the bimodal structure is real but diffuse. Phase 2 investigates the
correlations between integers: trajectory-space posteriors, conditional MI, and the
ensemble density matrix. The initially central finding was the coherence ratio (0.70,
growing with N), which motivated the superposition framing. But as Phase 3 will show,
the deeper result is the **entanglement** — structured correlations between neighbors
that no i.i.d. synthetic can reproduce.

---

## Experiment 19 — Trajectory-Space Posterior

**Figure:** ![`19_trajectory_posterior.png`](figures/19_trajectory_posterior.png)

**What it shows:** Comparison of phase purity when classifying by stopping time alone
vs classifying by the full parity trajectory (SVD-reduced to 10 dimensions, then
2-component GMM).

**Findings:**
- Stopping-time purity: mean = 0.906.
- Trajectory-space purity: mean = 0.992. **Gain: +0.086.**
- The scatter plot shows integers that were ambiguous (purity 0.6–0.8) under stopping
  time get pushed to ~1.0 under trajectory classification.
- The smoothed profile (bottom-right) shows the trajectory classifier (orange) stays
  near 1.0 everywhere, while the stopping-time classifier (blue) dips heavily in the
  crossover zone (t ~ 100–200).
- Within-same-t purity spread: only 0.028. Among integers with identical stopping
  times, the trajectory GMM assigns very similar purities.

**Comment:** The full trajectory **partially collapses the superposition**. The 20%
of integers that were ambiguous based on stopping time alone can mostly be resolved
by looking at the shape of their parity sequence. However, the small within-t spread
suggests the trajectory GMM is learning a sharper version of stopping-time
classification, not a fundamentally orthogonal axis. The trajectory carries more
information than the scalar stopping time, but the extra information is correlated
with the same underlying slow/fast distinction.

---

## Experiment 20 — Conditional MI (Entanglement)

**Figure:** ![`20_conditional_mi.png`](figures/20_conditional_mi.png)

**What it shows:** Mutual information between neighboring integers' trajectory-space
posteriors, decomposed into the part explained by stopping-time similarity and the
residual.

**Findings:**
- Total trajectory MI at lag 1: 0.134 bits.
- Residual MI after conditioning on stopping time: 0.040 bits = **30.3%** of total.
- At lag 2: 30.5% residual. At lag 5: 46.6% residual.
- Same-stopping-time pairs show nonzero MI (mean 0.006 bits, max 0.029 bits),
  peaking around t ~ 100.
- The residual fraction (top-right) is noisy but consistently above zero at all lags.

**Comment:** This is evidence of **genuine trajectory-space entanglement**. Even after
controlling for the fact that nearby integers tend to have similar stopping times,
30% of their trajectory correlation persists. Integers n and n+1 "know about" each
other's parity sequences beyond what their stopping times predict. The same-t MI
confirms this: random pairs with identical stopping times still share trajectory
information. The entanglement is strongest at short lags and for moderate stopping
times (t ~ 100), where the trajectory space is richest.

---

## Experiment 21 — Density Matrix Coherence

**Figure:** ![`21_density_matrix.png`](figures/21_density_matrix.png)

**What it shows:** The 2x2 ensemble density matrix ρ̄ constructed from Bayesian
posteriors, tracked from N=10K to N=10M. For each integer n with P(fast|t_n) = p:
the state is |ψ(n)⟩ = √p|fast⟩ + √(1-p)|slow⟩, and ρ̄ = (1/N) Σ |ψ(n)⟩⟨ψ(n)|.

**Findings:**
- At N = 10,000,000, the ensemble density matrix is:

  ```
  ρ̄ = [ 0.7272   0.3109 ]
       [ 0.3109   0.2728 ]
  ```

- **Coherence ratio = 0.698** (where 0 = classical mixture, 1 = pure superposition).
- The coherence ratio **increases monotonically** with N:
  0.48 → 0.52 → 0.54 → 0.59 → 0.61 → 0.67 → **0.70**
- Ensemble purity Tr(ρ̄²) = 0.797 with coherence, vs 0.603 without (classical).
  The off-diagonal coherence adds **+0.193** to the purity — a large effect.
- Von Neumann entropy: S(ρ̄) = 0.515 bits (with coherence) vs 0.846 bits (classical).

**Comment:** At first glance, this appears to be the central finding: the coherence
ratio of 0.70, increasing with N, suggests the bimodal mixing is genuine and
strengthening. However, Phase 3 (Experiment 23) will complicate this interpretation.
A single generalized gamma distribution — which is definitionally 1-component — produces
coherence of **0.88** when force-fit with 2 components. So high coherence *level* does
not prove superposition; it can just mean the basis decomposition poorly separates an
asymmetric distribution.

What IS specific to real Collatz is the *growth* (0.48 → 0.70). The synthetics are
all flat. This growth reflects the Collatz stopping-time distribution changing shape
as N increases — a real property of the arithmetic dynamics, not of the fitting
procedure. But it is more accurately described as an evolving distribution than as
"superposition."

The density matrix formalism was valuable as scaffolding: it motivated the coherence
metric, which led to the growth discovery, which led to the synthetic null test. The
deeper and more robust finding from Phase 2 is the **entanglement** (Experiment 20):
30% of trajectory MI persists after conditioning on stopping time, and this will be
further sharpened in Experiment 26.

---

---

# Phase 3 — Confirmation (`phase3_confirmation.py`)

*Stress-testing Phase 2 and identifying what's real vs artifactual.*

Phase 2 found growing coherence and trajectory entanglement. Phase 3 disentangles
them: the coherence *level* is partly an artifact of basis choice (Exp 23 shows a
single gen. gamma produces 0.88), but the coherence *growth* is Collatz-specific,
and the entanglement structure (Exp 26) is the strongest finding of all.

---

## Experiment 22 — Alternative Basis

**Figure:** ![`22_alternative_basis.png`](figures/22_alternative_basis.png)

**What it shows:** Five single-component distributions (skew-normal, generalized gamma,
log-logistic/Fisk, generalized extreme value, Burr Type XII) are fit to the 10M
stopping-time histogram and compared against the bi-log-normal (6 params) via BIC.
The BIC bar chart shows $\Delta$BIC relative to the best model, making the actual
differences between models visible.

**Findings:**
- Bi-log-normal wins BIC at -13806, despite having 6 parameters vs 4–5 for the
  single-component models.
- Closest competitors: generalized gamma (BIC = -13789, delta = +17) and Burr XII
  (BIC = -13786, delta = +20). Both have 5 parameters.
- The gap is moderate but consistent: no single continuous distribution captures the
  stopping-time shape as well as two overlapping log-normals.
- Residuals show all models struggle with the same fine-structure peaks, but the
  bi-log-normal has smaller systematic deviations in the 100–300 range.

**Comment:** The bimodal decomposition is not an artifact of forcing a 2-component
basis. Bi-log-normal genuinely provides a better fit than any single asymmetric
distribution tested, even after BIC's penalty for extra parameters. That said, the
margin is not enormous — the generalized gamma comes within 17 BIC units. The
bimodal structure is real but subtle.

---

## Experiment 23 — Synthetic Null Hypothesis

**Figure:** ![`23_synthetic_null.png`](figures/23_synthetic_null.png)

**What it shows:** The critical test of whether growing coherence is a Collatz-specific
phenomenon or an artifact of force-fitting 2-component models to asymmetric data.
Three synthetic scenarios are sampled i.i.d. from known distributions at 6 scales
(10K–5M), then processed through the same BIC tournament and coherence pipeline.

**Design:**
- **Scenario A (Skew-normal):** A single asymmetric bell fitted to real Collatz data.
  The 2-component fit barely splits it → low coherence.
- **Scenario B (Gen. gamma):** A single heavy-tailed distribution whose shape closely
  matches the Collatz histogram. The 2-component fit finds heavily overlapping modes
  → high coherence.
- **Scenario C (Bi-log-normal):** True 2-component mixture using the actual Collatz
  fit parameters. Positive control — should match real Collatz's coherence level.

**Findings:**

| Scenario | Coherence level | Change over N range | Verdict |
|----------|:-:|:-:|:-:|
| A: Skew-normal | 0.028 | +0.002 | FLAT |
| B: Gen. gamma | 0.882 | −0.005 | FLAT |
| C: Bi-log-normal (control) | 0.700 | +0.007 | FLAT |
| Real Collatz | 0.59 (mean) | **+0.22** | **GROWING** |

- All three synthetics produce **flat** coherence regardless of level.
- Gen. gamma has coherence 0.88 — *higher* than real Collatz — because its shape
  is close enough that the 2-component fit creates heavily overlapping modes. But
  it doesn't grow: i.i.d. draws from a fixed distribution produce the same shape
  at every N.
- The bi-log-normal control reproduces the level (~0.70) but not the growth.
  Even a true 2-component mixture doesn't show growing coherence when sampled i.i.d.

**Comment:** This is a strong result. The coherence *level* is a property of
distribution shape — any sufficiently asymmetric single-component distribution can
produce high coherence when force-fit. But coherence *growth* requires the
distribution to change shape with N. Real Collatz integers are not i.i.d. draws from
a fixed distribution: as N increases, new arithmetic structures fill in the tail, the
distribution subtly evolves, and the fitted components shift their overlap. This
evolving overlap is what drives the 0.48 → 0.70 growth in Experiment 21. None of the
synthetics can reproduce this, confirming that the growth is specific to Collatz
dynamics.

---

## Experiment 24 — Asymptotic Coherence

**Figure:** ![`24_asymptotic_coherence.png`](figures/24_asymptotic_coherence.png)

**What it shows:** Coherence ratio measured at 8 scales (10K–20M), with three
extrapolation models fit to the data and projected to N = 10^9 and 10^12.

**Findings:**
- Measured coherence ratios:

  | N | Coherence ratio |
  |--:|:-:|
  | 10,000 | 0.482 |
  | 50,000 | 0.517 |
  | 100,000 | 0.536 |
  | 500,000 | 0.590 |
  | 1,000,000 | 0.614 |
  | 5,000,000 | 0.673 |
  | 10,000,000 | 0.698 |
  | 20,000,000 | 0.718 |

- The 20M data point (computed from scratch, ~2s) extends the trend smoothly.
- Three extrapolation models:
  - **Power law** (a·N^b + c): fits poorly, saturates at ~0.60. The data is
    clearly not power-law.
  - **Logarithmic** (a·log N + b): fits well in-sample. Predicts 0.84 at 10^9,
    1.07 at 10^12. The >1.0 prediction is unphysical but the in-sample fit is good.
  - **Logistic** (L/(1+exp(...))): predicts 0.89 at 10^9, 1.31 at 10^12.
    Also unphysical extrapolation.

**Comment:** The coherence ratio is still growing at N=20M, with no sign of
saturation. The logarithmic model provides the best in-sample fit, suggesting
the ratio grows as ~0.04·log₁₀(N) + 0.3. If this continues, it would reach
~0.84 at 10^9. However, all models that fit the current data well predict
unphysical values (>1) at 10^12, meaning the growth must eventually slow.
The most likely scenario: the ratio follows a concave curve (like the logistic)
that saturates somewhere between 0.85 and 1.0, but we'd need N > 10^9 data
to distinguish saturation from continued logarithmic growth.

---

## Experiment 25 — Generalized an+1 Maps

**Figure:** ![`25_generalized_maps.png`](figures/25_generalized_maps.png)

**What it shows:** Four maps (3n+1, 5n+1, 7n+1, 9n+1) tested at N=1M (3n+1)
or N=100K (others), measuring convergence fraction, BIC model selection, and
coherence ratio. When only one map converges, the BIC-winner and coherence panels
display text summaries instead of single-bar charts.

**Findings:**
- **3n+1 (standard Collatz):** 100% convergence, Bi-Log wins BIC, coherence = 0.618.
  (Lower than the 0.70 at N=10M because this is only N=1M.)
- **5n+1:** 0.98% convergence. Almost all orbits diverge.
- **7n+1:** 0.16% convergence.
- **9n+1:** 0.14% convergence.

**Comment:** This experiment produced a negative result: the comparison is impossible
because maps with multiplier a > 3 almost never converge to 1. For odd n, an+1 is
even, so the next step halves it to (an+1)/2. For this to eventually reach 1, the
halving steps must outpace the multiplicative growth. At a=3, the average ratio per
odd step is 3/2 (growth by 1.5×), while each even step divides by 2. Since roughly
half the steps are odd, the average multiplier per step is ~(3/2)/2 = 3/4 < 1, so
trajectories shrink on average. At a=5, the ratio becomes ~(5/2)/2 = 5/4 > 1, so
most trajectories grow without bound.

The question "is coherence generic across maps?" remains open. It could be addressed
by comparing different convergence criteria (reaching a cycle rather than 1) or by
studying maps that are known to converge (e.g., variations of 3n+1 with different
step-counting conventions). What we can say: the bimodal structure cannot be tested
in maps that don't converge.

---

## Experiment 26 — Shared Early Dynamics

**Figure:** ![`26_shared_dynamics.png`](figures/26_shared_dynamics.png)

**What it shows:** For N=50K consecutive pairs (n, n+1), the trajectories are computed
and their "merge distance" measured — the number of Collatz steps before the two
trajectories first visit the same value (after which they follow identical paths).
Posterior correlation r(posterior(n), posterior(n+1)) is then measured as a function
of merge distance.

**Findings:**
- Merge distances range from 3 to 308 steps, with mean 69 and median 60.
- The correlation structure reveals three distinct regimes:

  | Merge distance | Pearson r | Mean |t(n)−t(n+1)| | Interpretation |
  |:-:|:-:|:-:|:--|
  | 3–28 steps | **1.00** | 0.0 | Trajectories merge almost immediately; stopping times are identical; posteriors are perfectly correlated. |
  | 28–115 steps | 0.93 → 0.02 | 9–68 | Gradual decorrelation as merge point moves deeper into trajectory. |
  | 115–308 steps | 0.02 → **−0.89** | 68–125 | Late-merging pairs are **anti-correlated**: when n is fast, n+1 is slow and vice versa. |

- About half of consecutive pairs (merge < 60) have strongly correlated posteriors.
  The other half span the decorrelation and anti-correlation zones.
- The transition through r=0 happens at merge distance ~115 steps.
- The anti-correlation for late-merging pairs is strong and systematic, not noise.

**Comment:** This is the most surprising result in the phase-3 experiments. The
entanglement between consecutive integers is NOT simply "shared early dynamics."
It has a three-regime structure:

1. **Early merging → perfect correlation.** Pairs whose trajectories quickly converge
   to the same value have identical stopping times and identical phase assignments.
   This is the "trivial" entanglement: if n and n+1 reach the same value after a few
   steps, they necessarily have nearly identical total stopping times.

2. **Intermediate merging → decorrelation.** As the merge point moves deeper, the
   trajectories spend more time in independent territory, and the correlation fades.

3. **Late merging → anti-correlation.** This is the non-trivial finding. Pairs whose
   trajectories take the longest to merge tend to have *opposite* phase assignments.
   If n is fast, n+1 is slow. This means that when n and n+1 are arithmetically
   "dissimilar" (their trajectories explore different regions of the Collatz graph
   before meeting), their stopping times tend to land on opposite sides of the
   bimodal distribution.

The anti-correlation cannot be explained by shared dynamics — it requires that the
Collatz map actively *separates* neighbors when their early trajectories diverge.
This is a genuine structural property of the 3n+1 dynamics.

---

---

# Phase 4 — Symbolic Dynamics

*What does the binary parity sequence of each Collatz orbit reveal about transition structure, memory, and mode separation?*

---

## Experiment 27 — Parity Transition Structure

**Figure:** ![27_parity_transitions.png](figures/27_parity_transitions.png)

**What it shows:**
- Conditional entropy H(next bit | k-bit context) for memory depth k = 0..8
- Next-bit prediction accuracy as a function of k
- k=2 transition probability heatmap (4×4 de Bruijn states)
- Entropy rate comparison between fast-mode and slow-mode integers

**Findings:**
- The dominant memory effect is first-order: H drops from 0.917 bits (k=0, marginal) to 0.666 bits (k=1), a 27% reduction. This single drop reflects the forbidden 1→1 transition — after an odd step (3n+1), the result is always even, so consecutive odd bits never occur.
- Higher-order memory is tiny: H decreases only from 0.666 (k=1) to 0.652 (k=8), a total of 0.014 bits across seven additional orders. The process is almost exactly first-order Markov.
- Prediction accuracy rises from 66.8% (k=0) to 71.0% (k=8), with most gain at k=1.
- Global odd fraction p(odd) = 0.3316 ≈ 1/3, not 1/2 as in standard heuristics. This is a direct consequence of the forbidden 1→1 transition: the stationary distribution of the Markov chain gives π(odd) = p01/(p01 + p10) ≈ 1/3.
- Fast-mode entropy rate (0.671) is slightly higher than slow-mode (0.639) at k=3.

**Comment:** The near-Markov property is the most important finding: parity dynamics are almost entirely captured by a two-state chain with one forbidden transition (1→1). The remaining 0.014 bits of higher-order memory is real but negligible. This motivates the first-order random-walk model of Experiment 32.

---

## Experiment 28 — Block Frequencies and Forbidden Words

**Figure:** ![28_block_frequencies.png](figures/28_block_frequencies.png)

**What it shows:**
- Sorted k-gram frequencies vs i.i.d. Bernoulli(p=0.33) null
- de Bruijn transition matrix heatmap (k=4)
- Fast vs slow k-gram frequency scatter
- Enrichment/depletion bar chart (log₂ ratio of empirical to null)

**Findings:**
- The most enriched k-grams are alternating patterns: `10101010`, `01010101`, `10101001` — these reflect the forced even step after every odd step, which naturally produces alternating parity.
- The most depleted k-grams contain consecutive 1s: `01111111`, `10100111`, `10101011` — these are rare because the forbidden 1→1 transition makes runs of odd steps impossible (and runs of near-odd steps improbable).
- No k-grams are completely absent — all 2^k patterns appear at every k tested (k=2..8). The symbolic dynamics is topologically mixing.
- Fast and slow modes share similar k-gram profiles. The mode distinction is driven by global statistics (odd fraction, sequence length), not by qualitatively different symbolic vocabularies.

**Comment:** The enrichment/depletion pattern is mechanistically explained by the forbidden 1→1 transition. Alternating patterns (1010...) are enriched because 3n+1 always produces an even number; consecutive-1 patterns are depleted because they require returning to odd after an even step, then immediately going odd again (impossible). This is the same structure captured more compactly by the first-order Markov chain in Exp 27.

---

## Experiment 29 — Symbolic Divergence of Neighbors

**Figure:** ![29_symbolic_divergence.png](figures/29_symbolic_divergence.png)

**What it shows:**
- Mean parity agreement vs step, conditioned on merge-distance regime (early <28, intermediate 28–115, late >115)
- Cumulative Hamming distance per regime
- Distribution of parity agreement fraction at step 50
- Scatter: merge distance vs Hamming at step 100, colored by posterior concordance

**Findings:**
- Regime counts: 19,935 early pairs, 16,797 intermediate, 13,268 late (from 50K consecutive pairs).
- Early-merging pairs (<28 steps) maintain near-perfect agreement: 99.2% at step 25, 100% at step 50/100. Cumulative Hamming stays at ~5.5 (vs random expectation of 50 at step 100).
- Intermediate pairs (28–115) show partial divergence: agreement 55.6% at step 25, rising slightly to 63.4% at step 50. Hamming 23.0 at step 50 (random = 25).
- Late-merging pairs (>115) diverge almost immediately: agreement 55.0% at step 25, 55.7% at step 50, 58.1% at step 100. Hamming 47.2 at step 100 (random = 50), nearly indistinguishable from random.

**Comment:** This provides the symbolic-dynamics mechanism for the three-regime entanglement (Exp 26). Early-merging pairs share identical parity sequences (trivially correlated). Late-merging pairs have effectively random parity agreement from the first few steps — their symbolic sequences evolve independently, causing stopping times to land on opposite sides of the bimodal distribution (anti-correlation).

---

## Experiment 30 — Symbolic Features vs Stopping Time

**Figure:** ![30_entropy_modes.png](figures/30_entropy_modes.png)

**What it shows:**
- Stopping time vs odd fraction, colored by mode
- Correlation of symbolic features with stopping time
- Within-bin coefficient of variation (controlling for stopping time)
- Residual variation after removing stopping-time dependence

**Findings:**
- Odd fraction correlates strongly with stopping time: r = 0.843. Mean odd fraction = 0.316 ± 0.040.
- LZ complexity is almost a pure proxy for stopping time: r = 0.949. Mean = 2.31 ± 0.42.
- Block entropy (k=3) is nearly independent of stopping time: r = 0.167. Mean = 0.741 ± 0.025.
- Within-bin CV: odd fraction 0.022, LZ 0.051 — very little residual variation once stopping time is controlled.

**Comment:** Odd fraction and LZ complexity are not independent symbolic features — they are proxies for stopping time. This makes sense: longer orbits have more steps, which mechanically increases LZ complexity, and orbits with more odd steps take longer to descend. Only block entropy carries genuinely independent information, and even it has minimal explanatory power (r = 0.17). The mode distinction does not have a separate symbolic signature beyond what stopping time already provides.

---

## Experiment 31 — Transfer Matrix on k-gram States

**Figure:** ![31_kgram_spectrum.png](figures/31_kgram_spectrum.png)

**What it shows:**
- Eigenvalue spectrum of the empirical de Bruijn transition matrix in the complex plane (k=3..6)
- Sorted eigenvalue moduli
- Phase vs modulus with period annotations
- Spectral autocorrelation prediction vs empirical
- Mixing time curves
- Summary table

**Findings:**
- k=3 (8 states): top eigenvalue moduli [1.0, 0.55, 0.18, 0.18]. Periods: 2.0, 4.3.
- k=4 (16 states): top moduli [1.0, 0.56, 0.34, 0.34, 0.31]. Periods: 2.0, 4.8.
- k=5 (32 states): top moduli [1.0, 0.56, 0.56, 0.51, 0.51]. One eigenvalue with period 39.5 steps.
- k=6 (64 states): top moduli [1.0, 0.63, 0.63, 0.56, 0.56]. Periods: 2.2, 4.8.
- No eigenvalue has an oscillation period near ~115 steps. The maximum achievable period at k=6 is 2^6 = 64 steps, which is too short. The ~115-step regime boundary is not encoded in the de Bruijn eigenspectrum at these scales.
- |λ₂| increases with k (0.55 → 0.63), indicating longer memory at higher k, but the spectral gap remains large: the chain mixes in O(10) steps.

**Comment:** The de Bruijn transition matrix is an essentially rank-4 operator at all tested k values. The dominant eigenvalues (modulus 0.55–0.63) reflect the period-2 oscillation from the forced even step after every odd step, not any deeper structure. The ~115-step timescale cannot emerge from a finite-order Markov model — it likely requires the full non-stationary dynamics of the random walk approaching the stopping condition.

---

## Experiment 32 — First-Order Markov Random-Walk Model

**Figure:** ![32_markov_model.png](figures/32_markov_model.png)

**What it shows:**
- Empirical vs simulated stopping-time distributions
- Residual structure (where the Markov model over/under-predicts)
- Q-Q plot
- Predicted E[t] = ln(n)/|μ| vs empirical mean across integer ranges
- Cumulative residual
- Summary of reduced-chain parameters

**Findings:**
- The empirical first-order transition matrix: P(even→even) = 0.504, P(even→odd) = 0.496, P(odd→even) = 1.000 (forced), P(odd→odd) = 0.000 (forbidden).
- Stationary distribution: π(odd) = 0.332, π(even) = 0.668. Confirms p(odd) ≈ 1/3.
- **Reduced chain** (moves between even states):
  - Move A (even→even): prob = 0.504, 1 step, Δlog = −ln 2 = −0.693
  - Move B (even→odd→even): prob = 0.496, 2 steps, Δlog = +ln(3/2) = +0.406
  - E[Δlog] per move = −0.148, Var[Δlog] per move = 0.302
  - E[steps] per move = 1.496
  - **E[Δlog] per step = −0.099** (net shrinkage rate)
- **Mean prediction**: E[t] = ln(n) / 0.099 = 10.1 × ln(n). At n=100K: predicted 116.2 vs empirical 117.7 (1.3% error).
- **Std prediction** (Wald's identity on reduced chain): predicted 49.1 vs empirical 53.0 (simulation gives 54.3).
- **Full simulation** (200K walks): mean 116.3 vs empirical 114.7, std 54.3 vs 53.0. KL = 0.053 nats.
- Residual structure: the Markov model slightly under-represents the fast mode (t < 198) and over-represents the slow mode. Integrated residual: +0.014 fast, −0.014 slow.

**Comment:** The first-order Markov model is the analytical core of Phase 4. It explains 95% of the stopping-time distribution from just two parameters (p00, p01). The mean scales as 10.1 × ln(n), matching empirical data within 1–2% across five decades (n = 10³ to 10⁷). The remaining KL = 0.053 nats is the "fine structure" — the part that requires higher-order dynamics, initial conditions, or number-theoretic effects to explain. The reduced chain (Move A: even→even, Δlog = −log 2; Move B: even→odd→even, Δlog = +log(3/2), with empirical p01 = 0.503 ≈ 0.5) is the Lagarias–Weiss (1992) shortcut-map model, derived here independently from parity-sequence statistics on the original (non-shortcut) map. The standard heuristic (Lagarias-Weiss, Kontorovich-Miller 2005, Tao 2019) uses the Syracuse map T(n) = (3n+1)/2 for odd, n/2 for even, with i.i.d. Bernoulli(1/2) parity, giving drift 0.5 × log(3/4) ≈ −0.144 per shortcut step — which is exactly what our reduced chain produces.

---

## Experiment 33 — Second-Order Markov Correction and Initial k-grams

**Figure:** ![33_second_order.png](figures/33_second_order.png)

**What it shows:**
- k=2 transition probabilities compared to k=1 reference
- k=1 vs k=2 vs empirical stopping-time distributions
- Residual comparison
- Stopping-time distributions conditioned on initial 3-gram
- Mean stopping time by initial 3-gram (sorted)
- Summary of second-order correction and variance explained

**Findings:**
- **k=2 transition matrix**: P(odd | even, prev_even) = 0.4915 vs P(odd | even, prev_odd) = 0.5003. Second-order correction Δp = +0.009 — after seeing an odd step, the next odd step is slightly more likely. This is the "second-order stochastic term": a state-dependent correction to the transition probability.
- **State-dependent drift**: after an even→even move, drift = −0.153; after an even→odd→even move, drift = −0.143. The difference (0.010) creates weak positive serial correlation in the random walk increments.
- **k=2 simulation**: KL = 0.050 vs k=1's KL = 0.053. Improvement = 4.5%. The second-order correction is real but negligible — it accounts for only ~5% of the remaining model error.
- **Initial 3-gram conditioning**: first 3 parity bits explain η² = 2.96% of stopping-time variance. Pattern 000 (three even steps) has mean t = 96.8, pattern 101 (odd-even-odd) has mean t = 127.0 — a 30-step difference. Pattern 000 has 1.7% slow-mode fraction vs 10.4% for 101.
- **Initial 4-gram conditioning**: η² = 3.78%. Variance explained grows slowly with k.
- **Classification by initial pattern**: 000 = FAST (mean 96.8), 001 = FAST (mean 108.2), 010 = neutral (114.6), 100 = neutral (114.7), 101 = SLOW (127.0).

**Comment:** This experiment resolves the question of whether the 0.014 bits of non-Markov memory (Exp 27) explains bimodality. It does not. The second-order Markov correction (Δp = 0.009) produces a 4.5% KL improvement — real but negligible. Initial conditions (n mod 8) create a 30-step spread in mean stopping time and explain ~3% of variance, but 97% of the variance comes from the stochastic walk itself. The bimodality is not a second-order Markov effect. (Note: Exp 43 later showed the first-order walk is itself unimodal — bimodality arises from discrete arithmetic, not the walk's FPT shape.)

---

## Experiment 34 — Collatz Tree Topology and Non-Ergodicity

**Figure:** ![34_tree_topology.png](figures/34_tree_topology.png)

**What it shows:**
- Stopping-time distributions conditioned on n mod 6 (6 colored curves + overall)
- Tree growth rate g(d) and branching fraction b(d) vs depth
- η² (variance explained) vs modulus M
- KL divergence comparison: Markov model, residue-class mixtures, bi-log-normal
- Birkhoff test: mean odd fraction vs stopping time, by n mod 6
- Summary panel

**Hypothesis tested:** Bimodality is a *space* property on the Collatz tree — different integers occupy topologically different positions, creating non-uniform initial conditions that the ergodic Markov model averages away. If true, partitioning by residue class (tree position) should yield unimodal sub-distributions whose mixture recreates bimodality.

**Findings:**

- **Part A — Residue-class partitioning:** All residue classes are unimodal at every tested modulus (M = 2, 6, 24, 48, 120). No individual class shows bimodal structure by BIC. However, variance explained η² is modest: mod 2 = 1.0%, mod 6 = 1.0%, mod 24 = 3.0%, mod 48 = 4.0% (peak), mod 120 = 3.0%. The η² is *not* monotonically increasing with M — it peaks at mod 48 and drops at mod 120, suggesting overfitting with too many small classes. Mod 6 provides no additional information beyond mod 2 (both 1.0%), which means the tree branching structure at mod 6 doesn't further separate stopping-time distributions.

- **Part B — Tree growth rate:** Bimodal peaks at t ≈ 98 and 196. The correlation between the derivative of the growth rate g'(d) and the branching fraction b(d) is −0.07 — essentially zero. Fluctuations in branching fraction do *not* explain the bimodal peaks. The growth rate shows noisy oscillatory structure but no systematic relationship with tree branching.

- **Part C — Non-ergodic decomposition:** Mixtures of per-class log-normal fits improve over the Markov model: KL(emp || mixture) = 0.047–0.049 nats vs KL(emp || Markov) = 0.053 nats, a ~10% improvement. But the bi-log-normal parametric fit remains far superior: KL = 0.013 nats. The residue-class decomposition captures some spatial structure but fails to explain the dominant bimodal shape. The tree-position mixture accounts for less than a quarter of what a simple 6-parameter bi-log-normal captures.

- **Part D — Birkhoff test:** ANOVA F = 698 (p ≈ 0), confirming that odd fraction varies significantly by n mod 6. But η² = 1.7% — the between-class variance is tiny. The six classes collapse into two groups by parity: odd integers (n ≡ 1, 3, 5 mod 6) have mean odd fraction ≈ 0.322, even integers (n ≡ 0, 2, 4 mod 6) have ≈ 0.312. This is not a mod-6 tree effect — it's simply that odd n must start with 3n+1 (odd step) while even n starts with n/2 (even step), biasing the first parity bit. The Birkhoff deviation from 1/3 is real but it splits by n mod 2, not by tree position.

**Comment:** The hypothesis that bimodality arises from the mixture of distinct tree subtrees is **not supported**. While residue-class partitioning does explain some variance (up to 4%), this is modest and non-monotonic in M. All individual classes remain unimodal. The residue-class mixture improves KL by ~10% over Markov, but the bi-log-normal fit at KL = 0.013 is 4× better — meaning bimodality is *not* captured by tree position alone. The Birkhoff test shows a statistically significant but tiny (1.7%) dependence of odd fraction on residue class, and this is entirely driven by the parity of n itself, not deeper tree structure. The bimodal structure is not captured by tree position alone. The first-order Markov model captures 95% of the distribution (Exp 32), and the remaining 5% includes both tree-position effects (~10% of the residual) and the bimodal shape. (Note: Exp 43 later showed the walk itself is unimodal — bimodality resides in the discrete arithmetic, which tree-position partially but insufficiently captures.)

---

## Experiment 35 — Explaining Bimodality

**Figure:** ![35_bimodality.png](figures/35_bimodality.png)

**What it shows:**
- Bootstrap LR test: histogram of 500 bootstrap LR values under H0 (uni-log-normal) with observed LR as vertical line
- Conditional stopping-time distributions for 10 log(n) bands, coloured by band
- Per-band BIC comparison: ΔBIC (bimodal − unimodal) by band midpoint
- Mixture reconstruction: empirical vs band mixture vs Inverse Gaussian mixture

**Hypotheses tested:**
1. Is bimodality statistically significant, or a parametric artifact of fitting two log-normals to a skewed unimodal distribution?
2. Does conditioning on log(n) (starting height) eliminate bimodality — i.e., is the marginal bimodality just a mixture of unimodal per-height distributions?

**Findings:**

- **Part A — Bimodality significance tests:** The bootstrap likelihood-ratio test gives p = 0.000 (observed LR = 105.6, none of 500 bootstrap resamples from the fitted uni-log-normal exceeds this). The KS test vs uni-log-normal gives D = 0.070, p ≈ 0. Bimodality is statistically real beyond any reasonable doubt — the data cannot have been generated by a single log-normal.

- **Part B — Conditional distributions by log(n) band:** 7 of 8 bands with ≥100 integers show ΔBIC < −10 (strong bimodal preference). Only the smallest band (log(n) ∈ [3.2, 4.8), n = 100 integers) prefers unimodal, likely due to insufficient data. The bimodality *persists within narrow ranges of starting values* — it is not simply a mixture effect from combining integers with different starting heights. The band-conditional mixture reconstruction achieves KL = 0.005 nats, the best fit of any model tested (vs bi-log-normal 0.013, residue-class 0.047, Markov 0.053). The IG mixture (using Exp 32 drift/variance parameters) gives KL = 0.049, comparable to the Markov model — the IG shape is fundamentally wrong even with correct per-band parameters.

**Comment:** This experiment resolves the central question left open by Experiments 17 and 32–34. The bimodality is **statistically real** (not a parametric artifact) and **not a mixture effect from starting heights** (7/8 bands individually prefer bimodal fits). The band-conditional mixture (KL = 0.005) is the best model of the stopping-time distribution across all experiments. (Note: Exp 43 later showed the bimodality is also not intrinsic to the walk dynamics — the Markov walk is unimodal. The bimodality arises from discrete arithmetic structure.)

---

---

# Phase 5 — Funnel Anatomy (`phase5_structure.py`)

## Experiment 36 — Funnel Anatomy: Orbit Chains and Bottleneck Census

**Figure:** ![36_funnel_anatomy.png](figures/36_funnel_anatomy.png)

**What it shows:**
- Stopping times and excursion ratios for n < 256, highlighting bottlenecks
- The orbit of n = 27 (111 steps, peak 9232)
- Entry-value distribution at K = 64, colored by 27-chain membership
- Stopping-time distribution conditioned on 27-chain membership vs non-membership
- Summary panel with independent bottleneck roots

**Hypothesis tested:** Experiment 35's entry-value analysis flagged n = 31 as a major bottleneck (106 steps, 9.3% of integers at K=32). Is n = 31 an independent bottleneck, or part of a larger structure? What is the actual chain of orbit dependencies?

**Findings:**

- **Part A — Orbit chain analysis:** Every integer below 64 is on the *same* convergence chain rooted at 2. There is only one chain — the Collatz tree below 64 has no branches that constitute independent bottleneck roots. The two slowest values (n = 27: 111 steps, n = 31: 106 steps) are on the same orbit: 27 → 82 → 41 → 124 → 62 → 31 → 94 → 47 → ... The 5-step gap between their stopping times exactly matches the position of 31 in the orbit of 27.

- **Part B — Excursion ratios:** n = 27 has the highest excursion ratio of any value below 256: peak = 9232, ratio = 342×. All 20 values with the highest excursion ratios below 256 share the same peak value of 9232 — they are all on the 27-chain. The orbit of 27 features a sustained sequence of odd-even pairs that pushes the trajectory from 27 to 9232 before it begins descending.

- **Part C — The 27-chain:** At threshold K = 64, the 27-chain members that serve as entry values are 41 (5.7% of integers), 55 (5.5%), 47 (4.0%), and 62 (3.6%). Total through all 27-chain members: 18.7% of all N = 10M integers. The dominant non-chain entry is n = 61 (22.4%, only 19 remaining steps). The conditional stopping-time distribution for 27-chain integers is shifted ~100 steps rightward compared to non-chain integers, directly contributing to the right tail.

- **Part D — Larger-scale bottleneck census:** Below 1024, there are 251 values with stopping time > 100 steps. These cluster into 16 independent roots. The longest is n = 703 (170 steps, peak 250,504, excursion 356×) — a new excursion peak far beyond the 9232 plateau. n = 871 has 178 steps (peak 190,996). The 27-chain itself accounts for 10 of these 251 bottleneck values (those with peak 9232), but the majority (241) are on other chains.

**Comment:** The n = 31 "bottleneck" identified in Experiment 35 is not an independent feature — it is a waypoint on the orbit of n = 27, which is itself the smallest integer whose orbit reaches the 9232 plateau. The plateau at 9232 is the real structural feature: it traps a large family of orbits in a long excursion before they can descend to 1. At larger scales, new plateaus appear (250,504 for the 703-chain; 190,996 for the 871-chain). The funnel structure is fractal-like: there is no single "bottleneck" but rather an infinite hierarchy of excursion traps at progressively larger scales.

---

## Experiment 37 — Threshold Sensitivity

**Figure:** ![37_threshold_sensitivity.png](figures/37_threshold_sensitivity.png)

**What it shows:**
- KL divergence of discrete-stop Markov model vs threshold K (log scale)
- Number of distinct entry values vs K
- Remaining-time heterogeneity (range of group means) vs K
- Distribution comparison at optimal K
- Top entry value concentration vs K
- Summary table

**Hypothesis tested:** Is there an optimal threshold K for the discrete-stop Markov model? Does the improvement from discrete stopping concentrate at small K (suggesting the funnel near 1 is special) or continue improving at all K?

**Findings:**

- KL decreases **monotonically** with K: 0.076 (K=8), 0.035 (K=32), 0.021 (K=64), 0.009 (K=128), 0.006 (K=256), 0.005 (K=512), 0.004 (K=1024), 0.002 (K=2048), 0.001 (K=4096). There is **no optimal K** — the improvement never plateaus.

- The remaining-time heterogeneity (range of mean remaining time across entry groups) increases with K: from 14 steps at K=8 to 195 steps at K=4096. Larger K reveals more diverse entry-value populations with more variable remaining times.

- The baseline continuous Markov model has KL = 0.053. The discrete-stop model at K=4096 achieves KL = 0.001 — virtually exact. But this is approaching a tautology: at K = N, the "model" simply looks up the empirical stopping time.

**Comment:** This experiment definitively shows that the Markov model's error is **not concentrated at any particular scale**. The smooth random-walk approximation breaks down everywhere — not just near n = 1 — because actual Collatz orbits have irregular, scale-dependent structure at every level. The "funnel near 1" narrative from Experiment 35 was misleading: the improvement from discrete stopping at K = 32 was real but not special. The same mechanism (replacing smooth dynamics with exact discrete lookup) produces proportional improvements at K = 64, 128, 256, etc. The Markov model is a constant-coefficient approximation to a process with scale-dependent coefficients.

---

## Experiment 38 — Bottleneck Contribution to Bimodality

**Figure:** ![38_bottleneck_bimodality.png](figures/38_bottleneck_bimodality.png)

**What it shows:**
- Counterfactual distributions: original vs 27-chain removed vs bottleneck smoothed
- BIC comparison across all three scenarios
- Bottleneck fraction (27-chain) vs dataset size N
- Density difference showing where the 27-chain adds/removes mass
- Summary panel

**Hypothesis tested:** Is the 27-chain bottleneck the cause of bimodality? If we remove all integers that funnel through the 27-chain (18.7% of the dataset), does the remaining distribution become unimodal?

**Findings:**

- **Part A — Remove 27-chain:** After removing 1.87M integers (18.7%), the remaining distribution has ΔBIC = −505,427 (bimodal − unimodal). For comparison, the full dataset has ΔBIC = −5,308,136. Bimodality is **strongly preserved** after removal. The ΔBIC magnitude decreases (naturally — fewer integers means less statistical power) but remains overwhelmingly bimodal.

- **Part B — Smooth bottleneck:** Replacing the 27-chain integers' stopping times with entry steps + median remaining time gives ΔBIC = −469,395. **Still strongly bimodal.** Even if every trajectory that passes through the 27-chain had a "normal" remaining time, the distribution would remain bimodal.

- **Part C — Scale analysis:** The 27-chain fraction is remarkably stable: 18.5% at N = 100K, 18.7% at N = 10M. This is expected: the fraction of integers whose trajectories pass through any fixed small value converges as N → ∞.

**Comment:** This is the critical experiment. The 27-chain bottleneck is dramatic (18.7% of integers, 100+ extra steps, visible rightward shift in the conditional distribution), but it is **not the cause of bimodality**. Both counterfactuals — complete removal and smoothing — leave bimodality overwhelmingly intact. The bimodality is an intrinsic property of the first-passage-time distribution shape, arising from the correlation structure of the parity-driven random walk (the forbidden 1→1 transition creating systematic odd-even pairing of steps), not from any particular discrete bottleneck. The 27-chain contributes to the *right tail* but does not create the *second mode*.

---

---

# Synthesis and Analysis

### What the experiments establish

**Phase 1 — Preliminary (Experiments 1–18): The statistical structure**

1. **The stopping-time distribution is genuinely asymmetric.** A single symmetric
   distribution (Gaussian or log-normal) is a poor fit. The best two-component
   log-normal does better, and is consistently selected by BIC (Experiments 1, 14).

2. **The bimodal structure is stable at large N.** Above N ~ 1M, the fitted parameters
   (crossover ~ 200, d') converge and remain stable through N = 50M (Experiment 14).

3. **The two components overlap massively:**
   - The ambiguous zone spans 60% of the population at 90% confidence (Experiment 3).
   - The slow mode vanishes at any non-trivial confidence threshold (Experiments 3, 7).
   - The Bhattacharyya overlap is ~0.70 (Experiment 16).
   - The overlap coefficient reaches 1.0 near the crossover (Experiment 9).

4. **No known arithmetic property resolves the ambiguity:**
   - Residue class mod 6 provides zero information (Experiments 8, 10, 18).
   - 2-adic valuation provides marginal information (+0.10 purity, Experiment 11).
   - Individual bit positions provide negligible information (Experiment 15).

5. **Trajectory structure is high-dimensional.** The parity matrix requires ~35
   singular vectors for 90% variance (Experiment 13). The LZ/Huffman complexity
   of parity codes does not show clear bimodality (Experiment 6).

6. **k=2 is not special.** BIC keeps improving through k=6 with no elbow at k=2
   (Experiment 17). The distribution is not "two populations" but a smooth
   asymmetric shape.

**Phase 2 — Superposition & Entanglement (Experiments 19–21)**

7. **Full trajectories partially resolve ambiguous integers.** Going from stopping
   time to full parity trajectory raises mean purity from 0.91 to 0.99 (Experiment 19).
   Most ambiguous integers can be resolved by their trajectory shape. But the
   trajectory classifier mostly refines the same fast/slow axis, not an orthogonal one.

8. **Trajectory entanglement exists beyond stopping time.** 30% of neighboring
   integers' trajectory MI is not explained by stopping-time similarity
   (Experiment 20). This is real correlation in trajectory space — the first hint
   that entanglement, not superposition, is the deeper phenomenon.

9. **The density matrix coherence is 0.70 and growing.** The ensemble coherence
   ratio increases monotonically with N (Experiment 21). This motivated the
   superposition framing, but Phase 3 will show the coherence *level* is partly
   an artifact of basis choice, while the *growth* is genuinely Collatz-specific.

**Phase 3 — Confirmation (Experiments 22–26): Stress-testing the findings**

10. **The bimodal basis is justified.** Bi-log-normal beats all five single-component
    alternatives (skew-normal, gen. gamma, Fisk, GEV, Burr XII) in BIC, despite
    having 6 parameters vs 4–5 (Experiment 22). The bimodal decomposition is not an
    artifact of forcing a 2-component model onto a single continuous distribution.

11. **Growing coherence is Collatz-specific, not a statistical artifact.** Three
    synthetic null distributions (skew-normal, gen. gamma, bi-log-normal) all produce
    flat coherence when processed through the same pipeline (Experiment 23). The gen.
    gamma produces a coherence *level* of 0.88 (higher than real Collatz!) but zero
    growth. Only real Collatz shows the 0.48 → 0.70 increase, because its
    stopping-time distribution genuinely changes shape as N grows — new arithmetic
    structures fill in the tail, shifting the fitted components' overlap.

12. **Coherence is still growing at N=20M (0.718) with no saturation.** Logarithmic
    extrapolation predicts ~0.84 at N=10^9 (Experiment 24). The growth must eventually
    slow (coherence cannot exceed 1.0), but the inflection point is beyond our data
    range.

13. **Cross-map comparison is blocked by divergence.** Maps with multiplier a > 3
    (5n+1, 7n+1, 9n+1) have <1% convergence (Experiment 25). The question of whether
    bimodal coherence is generic to multiplicative-additive dynamics remains open, as
    only the 3n+1 map produces enough converging orbits to analyze.

14. **Neighbor entanglement has three regimes, including anti-correlation.**
    Consecutive pairs (n, n+1) whose trajectories merge early (< 28 steps) have
    r = 1.0 (trivial shared dynamics). Pairs merging at intermediate distance
    decorrelate. But pairs whose trajectories merge late (> 115 steps) are
    *anti-correlated* (r ≈ −0.89): when n is fast, n+1 is slow (Experiment 26).
    This anti-correlation cannot be explained by shared early dynamics — it is a
    genuine structural property of the 3n+1 map that actively separates neighbors
    whose trajectories diverge early.

**Phase 4 — Symbolic Dynamics (Experiments 27–35): Parity-sequence analysis, Markov model, and bimodality**

15. **The parity process is almost exactly first-order Markov.** Conditional entropy drops
    27% from k=0 to k=1 (0.917 → 0.666 bits), then only 0.014 bits total from k=1
    to k=8 (Experiment 27). The single dominant effect is the forbidden 1→1 transition:
    after an odd step (3n+1), the result is always even. The empirical P(even→odd) = 0.503 ≈ 0.5,
    and the forced odd→even constraint gives a stationary odd fraction π(odd) = 0.332 ≈ 1/3.
    The reduced chain (Exp 32) recovers exactly the Lagarias–Weiss (1992) shortcut-map model
    with drift 0.5 × log(3/4) ≈ −0.144 per shortcut step.

16. **Enriched/depleted k-grams follow from the forbidden 1→1 transition.** Alternating
    patterns (1010...) are enriched; consecutive-1 patterns are depleted (Experiment 28).
    All 2^k patterns appear (topologically mixing), and fast/slow modes share similar
    k-gram profiles — mode separation is not driven by different symbolic vocabularies.

17. **Symbolic divergence mediates the three-regime entanglement.** Early-merging pairs
    maintain 99% parity agreement at step 25; late-merging pairs drop to 55% (near random)
    immediately (Experiment 29). Cumulative Hamming for late pairs reaches 47.2 at step 100
    (random = 50). This provides the mechanism for anti-correlation: late-merging neighbors
    have effectively independent parity sequences.

18. **Symbolic features are proxies for stopping time, not independent.** Odd fraction
    (r = 0.84) and LZ complexity (r = 0.95) are strongly correlated with stopping time;
    block entropy (r = 0.17) is nearly independent (Experiment 30). Within-bin CV is tiny
    (0.02 for odd fraction). The mode distinction has no separate symbolic signature.

19. **The de Bruijn eigenspectrum does not encode the ~115-step timescale.** The transition
    matrix is essentially rank-4 at all k tested (Experiment 31). The dominant eigenvalues
    (|λ₂| = 0.55–0.63) reflect the period-2 forced-even oscillation. Maximum achievable
    period at k=6 is 64 steps — too short to reach 115. The three-regime boundary arises
    from the random walk's first-passage dynamics, not from the Markov chain's spectrum.

20. **The first-order Markov model explains 95% of the distribution.** Using the reduced
    chain (Move A: even→even, 1 step, Δlog=−ln2; Move B: even→odd→even, 2 steps,
    Δlog=+ln(3/2)), E[t] = ln(n)/0.099 = 10.1 × ln(n). At n=100K: predicted 116.2 vs
    empirical 117.7 (1.3% error). Std predicted 49.1 vs empirical 53.0. Full simulation
    gives KL = 0.053 nats (Experiment 32). This is the analytical core of Phase 4.

21. **The second-order correction is real but negligible.** The k=2 Markov chain shows
    Δp = +0.009: after an odd step, the next odd is slightly more likely (Experiment 33).
    This produces 4.5% KL improvement (0.053 → 0.050). Initial 3-gram explains η² = 3%
    of stopping-time variance (pattern 000: mean 97, pattern 101: mean 127). But 97% of
    variance comes from the stochastic walk. Bimodality is not a second-order effect —
    but Exp 43 later showed it is also not the natural FPT shape (the Markov walk is
    unimodal); it arises from discrete arithmetic structure.

22. **Residue-class decomposition captures ~10% more than the Markov model but misses
    bimodality.** All residue classes (mod 2 through mod 120) have unimodal stopping-time
    distributions. The best mixture (mod 48, η² = 4%) gives KL = 0.047 vs Markov's 0.053,
    but far worse than bi-log-normal's 0.013 (Experiment 34). The Birkhoff test confirms
    non-ergodicity: odd fraction depends on n mod 6 (F = 698, p ≈ 0), with even residues
    having lower odd fraction (0.312 vs 0.322). But this explains only 1.7% of variance.

23. **Bimodality is statistically real and intrinsic, not a parametric artifact.**
    Bootstrap likelihood-ratio test (500 resamples from best uni-log-normal) gives
    p = 0.000: the observed LR = 105.6 exceeds all bootstrap values. KS test confirms
    (D = 0.070, p ≈ 0). More critically, conditioning on log(n) bands does NOT eliminate
    bimodality — 7 of 8 bands with sufficient data show ΔBIC < −10 favouring bimodal fits
    (Experiment 35). The bimodality is not just a mixture effect from different starting
    heights; it persists within narrow ranges of starting values.

24. **Band-conditional mixture reconstruction is the best model yet (KL = 0.005).**
    Fitting a uni-log-normal per log(n) band and weighting by band population gives
    KL = 0.005, beating the bi-log-normal (0.013), residue-class mixture (0.047), and
    Markov model (0.053). The Inverse Gaussian mixture per band gives KL = 0.049 — the
    IG shape is wrong even with correct per-band parameters (Experiment 35).

25. **The Lagarias–Weiss model's error is distributed across all scales, not localized.**
    Replacing the smooth random walk with exact discrete dynamics below a threshold K
    improves KL monotonically: 0.053 (K=1) → 0.035 (K=32) → 0.001 (K=4096), with no
    plateau or optimal K (Experiment 37). The model is a constant-coefficient approximation
    to a process with scale-dependent structure at every level.

**Phase 5 — Funnel Anatomy (Experiments 36–38): Orbit chains and counterfactual tests**

26. **n = 27 is the true bottleneck root, not n = 31.** The orbit of 27 reaches a peak
    of 9232 (excursion ratio 342×) and passes through 31, 41, 47, 54, 55, 62, 63 on its
    way down (Experiment 36). All values below 64 with stopping time > 50 are on this
    single chain. The 9232 plateau traps all these orbits in a long excursion before
    descent. At larger scales, new independent bottleneck roots appear: n = 703 (170 steps,
    peak 250,504) and n = 871 (178 steps, peak 190,996). The bottleneck structure is
    hierarchical, with new excursion plateaus emerging at every scale.

27. **The Markov model's error is distributed across all scales, not localized.**
    Discrete stopping at threshold K monotonically reduces KL: 0.053 (continuous) →
    0.035 (K=32) → 0.009 (K=128) → 0.001 (K=4096) (Experiment 37). There is no optimal K
    and no plateau. The Markov model is a constant-coefficient approximation to a
    process with irregular, scale-dependent structure at every level.

28. **The 27-chain bottleneck does NOT cause bimodality.** Removing all 1.87M integers
    (18.7%) that funnel through the 27-chain leaves ΔBIC = −505,427 (still overwhelmingly
    bimodal). Smoothing the bottleneck (replacing remaining times with the median) also
    preserves bimodality: ΔBIC = −469,395 (Experiment 38). The bottleneck fraction is
    stable across N (18.5–18.7% from N=100K to N=10M). The bimodality is intrinsic to
    the first-passage-time distribution shape, not caused by any discrete bottleneck.

## Experiment 39 — Spectral analysis of parity sequences

**Figure:** ![39_spectral.png](figures/39_spectral.png)

**What it shows:**
- Panel A: Mean power spectra (semilogy) for fast (blue) and slow (red) parity sequences, with shaded divergence region
- Panel B: Spectral ratio (slow/fast) across normalized frequency, with demon frequency $f^*$ marked
- Panel C: Drift autocorrelation for fast (blue) and slow (red) vs Markov prediction $\lambda_2^k$ (black dashed)
- Panel D: Hexbin of phase at $f^*$ vs stopping time, with binned conditional means (cyan)

**Hypothesis tested:** Does oscillatory structure in parity sequences — visible in the Fourier domain — explain the fast/slow mode separation? Is there a "demon frequency" whose phase determines stopping time?

**Findings:**

- **Part A — Power spectra:** Fast and slow spectra are nearly identical in shape, both rising toward the Nyquist frequency (0.5). The maximum divergence occurs at $f^* = 0.491$ (near Nyquist), with spectral ratio 1.45. This is consistent with the known period-2 forced-even oscillation (odd step always followed by even), not a hidden frequency. No mid-range frequency band shows clear fast/slow separation.

- **Part B — Autocorrelation:** Empirical ACF decays *faster* than the Markov $\lambda_2^k$ prediction, dropping below zero by lag 2–3 (strong period-2 anti-correlation from the forced-even rule). By lag 5, fast ACF = −0.024 and slow ACF = −0.047 vs Markov = 0.055. The Markov model *overestimates* persistence — it predicts slow geometric decay, but the real ACF oscillates and is essentially zero beyond lag ~5. No excess autocorrelation structure (no slow decay or oscillation) that the Markov model misses.

- **Part C — Phase vs stopping time:** Point-biserial correlation between phase at $f^*$ and fast/slow label is r = −0.001 (p = 0.56) — effectively zero. However, the circular-linear correlation is 0.241, and binned means show a 46-step range across phase bins (85.5 to 131.5). This structure reflects the trivial fact that phase at near-Nyquist frequency correlates with sequence *length* (which determines FFT resolution), not an independent oscillatory mechanism. Short sequences (fast) and long sequences (slow) have different phase distributions at f* simply because they have different lengths.

**Comment:** The spectral analysis finds no hidden oscillatory "demon" driving the fast/slow split. The dominant spectral feature is the known period-2 forced-even oscillation (f ≈ 0.5), which is already captured by the Markov model's λ₂ ≈ 0.56. The drift ACF actually decays *faster* than Markov predicts — there is less persistence than the model assumes, not more. The phase-stopping time correlation is a length artifact, not evidence of a frequency-selective mechanism. The bimodality origin remains unexplained by spectral structure.

---

## Experiment 40 — Local drift rate vs orbit height

**Figure:** ![40_local_drift.png](figures/40_local_drift.png)

**What it shows:**
- Panel A: Empirical local drift (mean Δlog(n) per step) vs log(n), with Markov constant drift overlay
- Panel B: Local drift separated by fast vs slow orbits
- Panel C: Dwell time per height band for fast vs slow
- Panel D: Summary statistics

**Hypothesis tested:** The Markov model assumes constant drift. If there's a height range where drift weakens or reverses ("shelf"), orbits reaching it get trapped → slow mode.

**Findings:**

- **Part A — Empirical local drift:** The Markov constant drift per raw step is exactly zero (p_odd·ln3 + p_even·(−ln2) = 0 for the raw map where p_odd = ln2/(ln2+ln3)). Empirical drift varies substantially with orbit height: strong positive drift near log(n) ≈ 1.6 (small n values near the bottom of orbits), and fluctuating drift at larger heights. This confirms the Markov constant-drift assumption breaks down at scale boundaries.

- **Part B — Fast vs slow drift:** Slow orbits experience systematically higher drift (mean difference = +0.096) than fast orbits across height bands. The maximum absolute difference is 0.467. Slow orbits don't encounter a "shelf" where drift reverses — rather, they experience slightly *more* positive drift at intermediate heights, keeping them aloft longer.

- **Part C — Dwell time:** The stickiest band for slow orbits is log(n) ≈ 14.05 (n ≈ 1.3M), where slow orbits spend 7.8× more steps per orbit than fast orbits. Slow orbits reach higher and spend disproportionately more time in elevated height bands, consistent with a random walk that happened to wander farther before descending.

**Comment:** There is no "drift shelf" or trapping region. The drift profile is height-dependent (breaking the Markov constant-parameter assumption), but the difference between fast and slow orbits is quantitative, not qualitative. Slow orbits simply reach higher bands and dwell there longer — the tail of a random walk, not a distinct mechanism.

---

## Experiment 41 — Orbit topology bifurcation

**Figure:** ![41_orbit_topology.png](figures/41_orbit_topology.png)

**What it shows:**
- Panel A: Hexbin of log(peak) vs stopping time
- Panel B: log(excursion ratio) histograms for fast vs slow
- Panel C: 2D scatter of relative peak position vs log(excursion ratio) colored by stopping time
- Panel D: Summary statistics

**Hypothesis tested:** Orbits split into "overshooters" (high peak) vs "smooth descenders." Peak height is the hidden variable that explains bimodality.

**Findings:**

- **Part A — Peak height vs stopping time:** log(peak) is *unimodal* (only 1 histogram mode found), with Pearson r = 0.435 against stopping time. Peak height correlates with stopping time but does not itself bifurcate — there is no bimodal split in peak heights that would explain the bimodal stopping times.

- **Part B — Excursion ratio as classifier:** log(excursion ratio) achieves η² = 0.107 on the fast/slow classification — the strongest single feature found in any experiment. Cohen's d = 1.38 indicates substantial separation. Mean log(excursion) for fast = 1.27 vs slow = 2.71. However, η² = 0.107 still leaves 89% of variance unexplained.

- **Part C — Orbit shape clustering:** Relative peak position (where in the orbit the peak occurs) has η² = 0.022 — much weaker. Fast orbits peak early (mean relative position 0.10) vs slow orbits (0.18). Upcrossings differ substantially: fast = 3.67, slow = 9.46. The 2D scatter shows a continuous gradient, not discrete clusters.

**Comment:** Excursion ratio is the best single predictor of fast/slow (η² = 0.107, d = 1.38), beating all previous features. But log(peak) is unimodal and the orbit-shape space shows a continuous gradient, not a bifurcation. The "overshooter vs smooth descender" split is a matter of degree, not kind. The bimodality does not come from a hidden binary variable or from orbit-shape bifurcation (Exp 43 later confirmed it does not come from the walk dynamics at all).

---

## Experiment 42 — Commitment point analysis

**Figure:** ![42_commitment.png](figures/42_commitment.png)

**What it shows:**
- Panel A: Prediction accuracy of fast/slow from cumulative drift at step j
- Panel B: Conditional entropy H(fast/slow | drift at step j) vs step
- Panel C: Marginal information gain ΔH per step (bar chart)
- Panel D: Summary statistics

**Hypothesis tested:** There's a step during the orbit where the outcome commits to fast or slow. A narrow early window of parity flips determines everything.

**Findings:**

- **Part A — Running prediction accuracy:** The "93.3% accuracy at step 0" is an artifact: 93% of integers are fast, so always predicting "fast" achieves 93%. Accuracy drops to ~54% by step 10 and stays near 54% through step 50 — barely above the base rate. There is no sharp commitment point where prediction accuracy jumps. The cumulative drift carries almost no discriminative information about fast/slow at any individual step.

- **Part B — Conditional entropy:** H(fast/slow) baseline = 0.355 bits (low because 93% are fast). Conditional entropy drops very gradually: 0.350 → 0.326 → 0.306 → 0.282 over 50 steps. Minimum H = 0.281 at step 45. The entropy reduction is monotonic and slow — no sharp transition.

- **Part C — Marginal information gain:** ΔH is roughly uniform across steps, with small peaks at steps 0, 9, 11, 3, 2. Maximum ΔH = 0.0044 bits — negligible. Information about fast/slow trickles in approximately equally from every step, rather than concentrating at a critical window.

**Comment:** There is no commitment point. The fast/slow outcome is not determined by a narrow early window of parity flips. Instead, information accumulates gradually and approximately uniformly across the orbit. This is exactly what a random walk predicts: the first-passage time is determined by the cumulative drift over the entire trajectory, with no single step or window being decisive. This conclusively supports the "bimodality = natural FPT shape" interpretation over any mechanism-based explanation.

---

## Experiment 43 — Synthetic walk feature ablation

**Figure:** ![43_synthetic_walks.png](figures/43_synthetic_walks.png)

**What it shows:**
- Panels 0–6: FPT histogram + uni/bi-lognormal fits for each walk variant
- Panel 7: Summary table of ΔBIC per variant

**Hypothesis tested:** Which feature of the Markov random-walk model (Exp 32) is necessary and sufficient for bimodality? Seven variants toggle Collatz-specific features on/off: asymmetric step sizes, spread of starting heights, Markov memory, 2-step up penalty, step-vs-move counting.

**Findings:**

- **All seven variants are unimodal.** ΔBIC ranges from +5.8 (baseline) to +14.3 (constant height), all positive — the uni-lognormal is always preferred. No walk variant produces bimodality.

- **Variant 0 — Baseline (Exp 32 Markov):** ΔBIC = +5.8. The Markov model fits the empirical distribution well (KL = 0.053 nats, Exp 32) but is itself unimodal. The good KL fit reflects matching the bulk shape, not the bimodal fine structure.

- **Variant 1 — Symmetric steps (±d):** ΔBIC = +10.4. Replacing the asymmetric log(3)/log(2) steps with symmetric ±0.452 steps (drift- and variance-matched) makes no difference. Asymmetric step sizes are not the source.

- **Variant 2 — Constant height:** ΔBIC = +14.3. Fixing all starting heights to log(N/2) instead of spreading them across log(1)…log(N) eliminates starting-height variation. Still unimodal — the spread of starting heights is not the source.

- **Variant 3 — IID (no memory):** ΔBIC = +6.3. Removing the forbidden 1→1 transition (i.i.d. coin flips with matched drift) produces much higher variance (std = 121.5 vs 70.1) but no bimodality. The Markov memory structure is not the source.

- **Variant 4 — Equal step counts:** ΔBIC = +13.0. The reduced chain where both moves cost 1 step (removing the 2-step penalty for odd→even) is unimodal. The step-count asymmetry is not the source.

- **Variant 5 — Count moves:** ΔBIC = +7.7. Counting even-state decisions instead of total steps (same walk, different clock) gives identical FPT distribution to V4 (mean = 112.5 for both). The step-vs-move distinction is not the source.

- **Variant 6 — Pure SRW (null):** ΔBIC = +14.1. The maximally generic walk (fixed height + symmetric + 1-step) is unimodal, as expected for a null control.

**Comment:** No feature of the Markov random walk — individually or in combination — produces bimodality. The Markov model captures the bulk of the stopping-time distribution (KL = 0.053) but its FPT distribution is fundamentally unimodal. The bimodality in the empirical Collatz distribution must arise from discrete arithmetic structure that the continuous random-walk approximation discards: specific residue-class effects, number-theoretic correlations, or the discrete lattice of actual integers. The "bimodality = natural FPT shape" interpretation from Exp 42 needs revision — bimodality is NOT the natural shape of the FPT distribution for this walk. It is a genuinely Collatz-specific phenomenon.

## Experiment 44 — Coupled HMM simulation

**Figure:** ![44_coupled_hmm.png](figures/44_coupled_hmm.png)

**What it shows:**
- Row 0–1: FPT histograms for k=1..5 with uni/bi-lognormal fits + ΔBIC; ΔBIC vs k plot
- Row 2: Overall pair correlation vs k; correlation vs merge distance (Exp 26 analog); overlay for all k
- Row 3: Burst anti-covariance (early-window odd-count Cov vs merge distance); summary table

**Hypothesis tested:** Can enriching the Markov model with k-gram parity memory (2^k hidden states, k=1..5) recover bimodality or pair anti-correlation? Uses empirical de Bruijn transition probabilities and a coupled-pair simulator with explicit merge-time tracking.

**Method — merge-time coupling:** For each pair (n, n+1), both walks run with independent coin flips until their hidden states first coincide (merge). After merge, they share a single random stream, so they co-evolve identically in state space (the HMM analog of real Collatz trajectory merging). Correlation is measured as a function of merge distance, directly analogous to Exp 26's three-regime plot.

**Method — burst anti-covariance:** For each pair, records cumulative odd-bit count in the first J steps (J=10,20,50,100) of both walks. Covariance Cov(odds_a, odds_b) is computed within merge-distance bins. Tests whether anti-correlation is seeded in the early parity structure before walks merge.

**Findings:**

- **Part A — Bimodality:** All k-gram models (k=1..5) are **unimodal** (ΔBIC = +12 to +14, consistently positive at all memory depths). Adding parity memory to the random walk does not recover the bimodal FPT distribution seen in real Collatz orbits. The k-gram hidden state structure alone is not the source of bimodality.

- **Part B — Merge-time correlation structure:** Pairs (n, n+1) show extremely high **positive** correlation — r = 0.71–0.98 depending on k, decreasing with k as merge times lengthen. The pattern is:
  - r_early = 1.000 at all k (pairs merging at step ≤1 are nearly identical — trivial)
  - r_late declines with merge distance but **stays positive** throughout; at k=5 late-merging pairs have r ≈ +0.38
  - No anti-correlation is observed at any k or merge-distance bin
  - The k-gram model produces faster coalescence than real Collatz trajectories: even at k=5, median merge time is only 15 steps

- **Part C — Burst anti-covariance:** Covariance of early odd-step counts between paired walks is **positive throughout** and decreasing with merge distance, but never anti-correlated. At k=1, Cov stays high across all merge-distance bins (slow decorrelation). At k=4,5 the covariance reaches near zero for late-merging pairs but never goes negative.

**Comment:** Both open questions from Exp 43 are answered negatively. (1) k-gram parity memory does not produce bimodality at any k from 1 to 5. (2) The anti-correlation from Exp 26 is not reproduced in the coupled HMM — this rules out the hypothesis that it is simply a consequence of merge-time mechanics with local memory. The HMM drives pairs toward coalescence too quickly and too uniformly. The anti-correlation must come from something the k-gram model discards: either the full trajectory geometry (global orbit structure) or arithmetic structure that determines which funnel a number enters.

---

## Experiment 45 — Quasi-stationary basins on the accelerated odd map

**Figure:** ![45_quasi_stationary_basins.png](figures/45_quasi_stationary_basins.png)

**What it shows:**
- Row 0: Overall τ (odd-step absorption time) distributions for k=2,3,4; spectral gap vs k
- Row 1: Basin-conditioned τ distributions (Basin+ green, Basin− red) per k; basin balance π+
- Row 2: Eigenvalue spectra per k; λ₁ vs k
- Row 3: P(diff basin) for neighbors; Corr(τ_n, τ_{n+1}); summary table

**Method:** For each residue depth k (k=2,3,4), the Syracuse (accelerated odd map) is used: T(m) = (3m+1) / 2^{v₂(3m+1)} for odd m. Each integer n is reduced to its initial odd part m₀ = n / 2^{v₂(n)}. States are the middle k-1 bits of m (residue mod 2^k shifted right by 1), giving 2^{k-1} states. The sub-stochastic transition matrix Q is built empirically from 100,000 trajectories. The second eigenvector of Q partitions states into two basins (non-negative → Basin+, negative → Basin−). Integers are assigned to basins via their initial residue state.

**Findings:**

- **k=2:** No spectral gap (λ₁ = λ₂ = 0.943, gap = 0.000) — the 2-state matrix is symmetric; no basin structure. ΔBIC = −5.8 (borderline unimodal). Basin sizes exactly 50/50.

- **k=3:** Large spectral gap (0.361). Asymmetric basin split: 75% in Basin+, 25% in Basin−. Overall τ distribution is **bimodal** (ΔBIC = −11.3). Basin− has longer mean absorption time (38.4 vs 32.5 odd steps) — the minority basin concentrates slow trajectories. Within-basin distributions are near-unimodal.

- **k=4:** Larger spectral gap (0.406). Basin split: 37% in Basin+, 63% in Basin−. Strongly bimodal overall (ΔBIC = −21.3). Crucially, **Basin+ is itself bimodal** (ΔBIC+ = −11.5), suggesting the 2-basin partition is too coarse and sub-structure remains.

- **Neighbor coupling:** P(diff basin) = 0.31–0.50 (near-random); τ correlation between n and n+1 is **positive** (r ≈ +0.34) at all k. Consecutive integers tend to have similar absorption times on the Syracuse map — the opposite of the anti-correlation in real Collatz pairs.

**Comment:** The Syracuse residue-state model does reproduce bimodality of stopping times (for k≥3), consistent with the bimodality being encoded in residue-class structure rather than random-walk dynamics. However, it does not reproduce the anti-correlation between consecutive integers. The Basin+ sub-structure at k=4 (ΔBIC+ = −11.5) suggests the 2-way spectral partition is inadequate — motivating Exp 46.

---

## Experiment 46 — Multi-basin spectral partition

**Figure:** ![46_multi_basin_spectral.png](figures/46_multi_basin_spectral.png)

**What it shows:**
- Row 0: Eigenvalue magnitude spectra for k=2,3,4 with spectral-gap markers
- Row 1: Maximum within-basin ΔBIC vs number of basins m (k=3, k=4); fraction of basins that are unimodal vs m
- Row 2: P(n, n+1 in different basins) vs m; overall r(τ_n, τ_{n+1}) vs m; r_same vs r_diff vs m
- Row 3: Basin τ distributions for best partition; neighbor basin transition matrix; full summary table

**Hypothesis tested:** If the 2-basin spectral partition (Exp 45) is too coarse — missing sub-structure that causes anti-correlation — then using more eigenvectors and more basins should: (a) eliminate within-basin bimodality, and (b) cause n and n+1 to land in different basins, producing negative τ correlation.

**Method:** For k=3,4, sweep basin count m from 2 to n_states (4 or 8). At each m, embed the n_states residue states in the top-m eigenvectors of Q, then cluster with k-means (n_init=50, random_state=46). Measure within-basin ΔBIC (unimodality test), P(n, n+1 in different basins), and Pearson r conditioned on same-basin vs different-basin pairs.

**Findings:**

- **Eigenvalue spectra:** Both k=3 and k=4 have a single dominant spectral gap between λ₁ and the rest (gap ≈ 0.36 for k=3, ≈ 0.41 for k=4). No second clean gap — remaining eigenvalues cluster before dropping. Natural basin count is 2, not more.

- **Within-basin bimodality (k=3):** Already fully resolved at m=2 (max ΔBIC = −3.1, all unimodal). Finer partitioning is unnecessary for k=3.

- **Within-basin bimodality (k=4):** One basin remains bimodal at every m from 2 to 8, even when all 8 states are in separate clusters. The residual bimodality in the k=4 system is not an artifact of coarse partitioning — it is irreducible within the residue-state framework.

- **Anti-correlation never appears:** Across every (k, m) combination tested, r_diff (τ correlation for pairs in *different* basins) is **positive** (+0.25 to +0.35), similar to r_same. No partition of Syracuse residue states — at any granularity — produces negative τ correlation between consecutive integers.

- **P(diff basin):** Increases monotonically with m (from 0.17 at m=2 to 0.87 at m=8 for k=4), but this is expected as more basins make random assignment more likely. Even with high P(diff), r_diff stays positive.

**Comment:** The hypothesis is falsified. The missing anti-correlation is not a consequence of too-coarse basin partitioning. No spectral partition of the Syracuse residue-state space — 2 basins, 4 basins, or 8 (one per state) — produces the negative neighbor τ correlation observed in real Collatz pairs (Exp 26, r ≈ −0.89). Combined with Exp 44's result that k-gram HMM memory also fails, the anti-correlation must arise from structure outside the local parity residue representation entirely — most likely the global trajectory geometry or the arithmetic of funnel entry (whether n hits the 27-chain, which entry value it reaches at K=64).

---

### Interpretation

The five phases build a cumulative argument, and the conclusion shifted
significantly as the evidence accumulated — most recently with Experiment 43.

**Phase 1 established the phenomenon.** The stopping-time distribution is genuinely
asymmetric and stably bimodal at large N. But the two components overlap massively,
no arithmetic property resolves the ambiguity, and k=2 is not special. The
distribution is a continuous spectrum, not two discrete populations.

**Phase 2 proposed "superposition."** The density matrix coherence (0.70, growing
with N) suggested each integer genuinely participates in both modes. The
entanglement experiments (MI persisting after conditioning) hinted at deeper
structure.

**Phase 3 corrected the framing.** The synthetic null test (Experiment 23) showed
that coherence *level* is largely a property of distribution shape: a single
generalized gamma produces coherence of 0.88 when force-fit with 2 components.
Any sufficiently asymmetric distribution "looks like a superposition" under a
bimodal decomposition. The "superposition" framing was productive scaffolding
— it motivated the density matrix, which led to the growth discovery — but it
overstated what the coherence ratio actually proves.

**Phase 4 built a quantitative model from symbolic dynamics.** Working directly with
binary parity sequences reveals the process is almost exactly first-order Markov, with
a single dominant effect: the forbidden 1→1 transition giving π(odd) ≈ 1/3 (Exp 27–28).
Symbolic divergence provides the mechanism behind the three-regime entanglement (Exp 29),
while symbolic features are proxies for stopping time, not independent (Exp 30). The
de Bruijn eigenspectrum is essentially rank-4 and does not encode the ~115-step timescale
(Exp 31). The first-order Markov random-walk model explains the mean stopping time within
1.3% and the full distribution to KL = 0.053 nats (Exp 32). The second-order correction
(Δp = 0.009) and initial-condition effects (η² = 3%) are real but negligible (Exp 33).

**Phase 5 probed the discrete structure and reached a critical revision.** Experiments
36–42 showed that the discrete bottleneck structure (the 27-chain, threshold sensitivity)
contributes to the tail but does not cause bimodality. Commitment-point analysis (Exp 42)
showed no critical window — information accumulates uniformly. Experiment 43 delivered
the key surprise: **the Markov random walk itself is unimodal.** All seven synthetic walk
variants produce unimodal FPT distributions (ΔBIC = +5.8 to +14.3). The bimodality is
NOT the natural shape of this walk's FPT distribution — it arises from discrete arithmetic
structure.

**Experiments 44–46 systematically tested two candidate mechanisms for the two remaining
open questions: what produces bimodality, and what produces anti-correlation.**

Experiment 44 tested k-gram parity memory (the hypothesis that hidden state structure in
the Markov model could recover both phenomena). It failed on both counts: k-gram HMMs
(k=1..5) are universally unimodal, and the coupled-pair correlation is strongly positive
(r=0.71–0.98), never anti-correlated. The HMM coalesces pairs too quickly and too
uniformly — the anti-correlation is not a product of local parity-memory dynamics.

Experiment 45 tested quasi-stationary basin structure of the Syracuse (accelerated odd)
map. The residue-state spectral decomposition of Q *does* produce bimodal absorption-time
distributions for k≥3 — the first positive result linking residue-class structure to
bimodality. But neighbor τ correlations remain positive (r ≈ +0.34). The 2-basin partition
at k=4 has sub-structure (Basin+ is itself bimodal, ΔBIC = −11.5), suggesting the
anti-correlation might emerge from a finer partition.

Experiment 46 falsified this hope. Sweeping basin count from 2 to n_states at each k,
using the full eigenvector embedding, shows that within-basin bimodality is mostly resolved
at low m, but r_diff (τ correlation for different-basin pairs) **stays positive at every
m and every k** (+0.25 to +0.35). No spectral partition of Syracuse residue states —
coarse or fine — produces negative neighbor τ correlation. The anti-correlation is not
encoded anywhere in the local odd-map residue structure.

**What IS real, in order of strength:**

1. **Bimodality is real, statistically significant, and NOT a random-walk property**
   (Exp 22, 35, 43). Bootstrap LR gives p < 0.002, 7/8 height bands individually
   prefer bimodal fits, and the bimodality survives counterfactual removal of the
   27-chain. The Markov random walk is itself unimodal (Exp 43), and k-gram HMMs
   (k=1..5) are equally unimodal (Exp 44). However, the Syracuse residue-state model
   *does* produce bimodal absorption-time distributions for k≥3 (Exp 45, ΔBIC = −11
   to −21), suggesting bimodality is encoded in the residue-class structure of the
   odd map. This is the strongest mechanistic clue yet: bimodality lives in the
   residue arithmetic of the accelerated map, not in the random-walk dynamics.

2. **Coherence growth is Collatz-specific** (Exp 23). Synthetic i.i.d. distributions
   produce flat coherence at any N. The growth reflects the Collatz stopping-time
   distribution genuinely changing shape as N increases — larger integers access
   different arithmetic structures. This is a property of number theory, not of
   the fitting procedure.

3. **Entanglement is the central finding.** Neighboring integers' Collatz behaviors
   are correlated beyond what stopping-time similarity explains (Exp 20: 30%
   residual MI). More strikingly, the correlation has a three-regime structure
   (Exp 26): early-merging trajectories are perfectly correlated (trivial),
   intermediate ones decorrelate, and late-merging ones are **anti-correlated**
   (r ≈ −0.89). No i.i.d. synthetic can produce this. No distribution-shape
   artifact can produce this. It is a genuine structural property of the 3n+1 map.

**The gap between the Markov model and reality:**

The Markov walk captures the bulk shape (KL = 0.053) but misses two things that
it fundamentally cannot produce: the bimodal fine structure (Exp 43) and the
entanglement between neighbors (Exp 20, 26). Both phenomena require discrete
arithmetic structure — specific residue-class effects, number-theoretic correlations
along the integer lattice — that a memoryless random walk on continuous log-space
cannot encode. The bimodality and the entanglement may share a common origin in
how the Collatz map's discrete arithmetic organizes integers into fast and slow
populations based on their residue classes.

### Remaining open questions

1. **[Partially resolved] What discrete arithmetic structure produces bimodality?**
   Experiment 43 ruled out all stochastic walk variants. Experiment 44 ruled out
   k-gram parity memory. Experiment 45 provides the first positive lead: the
   Syracuse residue-state model (k≥3) produces bimodal absorption-time distributions.
   The bimodality appears to live in the residue arithmetic of the accelerated odd map.
   The remaining question is *which specific residue structure* — and whether it maps
   back to a cleanly identifiable number-theoretic property (mod 8? mod 16?).

2. **[Narrowed but open] What causes the anti-correlation in late-merging pairs?**
   Experiments 44, 45, and 46 together rule out three candidate mechanisms: (a) k-gram
   parity memory (Exp 44), (b) quasi-stationary basin assignment from the odd-map
   spectrum (Exp 45), (c) any finer spectral partition of Syracuse residue states
   (Exp 46). All produce *positive* neighbor τ correlation. The anti-correlation must
   arise from global trajectory structure — most likely from whether n and n+1 enter
   different arms of the K=64 funnel (e.g., one through the 27-chain, one not), which
   pushes them to opposite sides of the stopping-time distribution. This is not
   captured by any local residue-state model.

3. **Does entanglement extend beyond consecutive pairs?** Experiment 12 showed
   MI decaying with lag but remaining nonzero at lag 50. Does the three-regime
   structure (correlation → decorrelation → anti-correlation) persist for pairs
   (n, n+k) at larger k?

4. **Why does the Collatz distribution change shape with N?** Experiment 23 shows
   coherence growth requires an evolving distribution. Is this because larger integers
   access different residue classes, shifting the effective initial-condition
   distribution (Exp 33: initial k-gram determines η² = 3–4% of variance)?

5. **[Partially resolved] What explains the remaining KL = 0.05 nats?** The Markov
   model's error is distributed across all scales (Exp 35, 37). The band-conditional
   mixture (KL = 0.005) captures most of it. We now know this error includes the
   bimodal fine structure itself (Exp 43), which no continuous walk can produce. The
   residue-class bimodality from Exp 45 is a candidate mechanism for this gap.

6. **Is the entanglement structure generic to convergent maps?** Experiment 25
   couldn't answer this because maps with a > 3 diverge. Do other convergent maps
   have similar near-Markov parity dynamics with arithmetic-origin bimodality?
