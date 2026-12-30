# platonic-pde

> **30 Dec 2026: The classical surrogates used below are invalid (the kernel fit interpolates the real features). The pre-registered comparisons against them do not support the claim. Under revision.**

**Do physics foundation models see the same flow?** Representational convergence across PDE
foundation models, measured against the controls that make such claims interpretable.

Status: 16 Dec 2026. Analysis closed. Three pre-registered tests ([`PREREG.md`](PREREG.md)) were
run on new stimulus seeds. Models: Poseidon-B (ETH CAMLab), DPOT-Ti/S and MPP-AViT-B. Walrus does
not pass the plausibility check on these flows (see below).

## Main result

1. **Raw convergence is mostly classical.** Poseidon and DPOT agree strongly (CKA 0.77 vs 0.18 for
   weight-shuffled controls), but in decaying turbulence that agreement is almost entirely the energy
   spectrum and the coarse-grained field.
2. **Beyond those descriptions: a gap over classical surrogates, confirmed in a pre-registered test.**
   After removing the radial spectrum, the coarse 4x4 field and the anisotropic low-k spectrum by
   linear regression, much of the remaining agreement is still classical: *surrogate* models that
   contain only classical information (a nonlinear fit of each model's features from the three
   descriptions, plus independent noise of matched variance) reach 0.40 where the trained models
   reach 0.53, and lie above the shuffled control and the null. But the trained models consistently
   exceed the surrogates. Because that baseline was chosen after seeing seeds 0-2, it was tested on
   new seeds 3-5 with a decision rule committed beforehand: Poseidon-B vs DPOT-S beat the 95th
   percentile of 20 surrogate draws in **6 of 6 cases** (`decay_matched`, `forced`), mean gap
   **0.15** (threshold 0.05); in every case the trained value lies above all 20 draws. DPOT-Ti and
   mean pooling also pass 6/6 (mean-pooled gap smaller, about 0.07).
3. **The gap survives turbulence statistics (pre-registered Test 2).** A fourth description block
   was added and removed: velocity structure functions of order 2-4, the vorticity structure
   function, the vorticity histogram and moments, coherent-vortex counts and sizes, and energy,
   enstrophy and palinstrophy. The surrogates were rebuilt from all four blocks. The trained models
   still exceed the 95th percentile of the surrogates in **6 of 6** cases, with mean gap **0.126**,
   i.e. 84 % of the earlier gap. The shared structure is **spatially resolved**. After mean pooling
   the new block explains most of the gap (ratio 0.40), and for Poseidon-B vs DPOT-Ti it closes it
   (2/6): what the models share as global summaries is largely classical turbulence statistics.
4. **Third architecture: adapter-dependent (pre-registered Test 3).** MPP-AViT-B passes the
   plausibility check with 4 of 8 adapter variants. The rule for picking one variant was not fixed
   in advance, so the test was repeated over all passing variants (Amendment 2). At 128 px (V3/V4,
   which are numerically identical, and V6) MPP vs Poseidon-B passes, with gap 0.08-0.10. MPP vs
   DPOT-S beats the surrogates in 6/6 cases but misses the 0.05 threshold (gap 0.04-0.05). At
   256 px (V8) neither pair passes. By the pre-registered rule the result is **variant-dependent**.
   A third architecture shares the structure partly, and not robustly across input formats.
5. **Scope.** Firm for Poseidon-B and DPOT-S, in smooth late-time flows (`decay_matched`,
   `forced`), for spatially resolved representations. In the early decaying sets `v2` and `spec`
   the surrogates reach the trained value (seeds 0-2, not pre-registered). Cross-architecture
   generality is not established.
6. **Methodological lesson.** Cross-validated *nonlinear* (kernel) removal appeared to show shared
   structure in every set. It is an artefact: out-of-sample residuals are largest for stimuli that are
   isolated in description space, in both models alike (rank correlation of residual norms
   0.75-0.84), and the result swings with kernel width (0.73 to 0.24 in `v2`). Classical surrogates
   reach about 0.26 under that method. For "beyond X" claims, weight-shuffled controls are not a
   sufficient baseline; surrogates built from X are. A related observation: weight-shuffled
   networks of different architectures agree with each other very strongly on raw features. MPP
   shuffled vs Poseidon shuffled reaches 0.88-0.90, more than trained MPP. Shuffled controls largely
   measure the input. How far training moves MPP away from its own shuffled copy depends on the
   input format: CKA trained vs shuffled is 0.74-0.85 at 128 px (0.84-0.85 for V3/V4, 0.74-0.80 for
   V6) and 0.62-0.66 at 256 px.
7. **Post-hoc check, input similarity.** A post-hoc deconfounded-CKA check (Cui et al. 2022) keeps the
   gap (0.159 / 0.137). Without this step it is 0.151 / 0.126 (three / four blocks removed, seeds 3-5).
   Code: `scripts/posthoc/`, criterion and results: `results/analysis/posthoc_dcka/`.

Agreement left after linear removal of all three descriptions (best-match linear CKA, Poseidon-B vs
DPOT-S, 4x4 pooling, mean over seeds 0-2; principal components 10/40/20):

| Stimulus set | Flows | trained | shuffled | null 95 % | classical surrogate |
| --- | --- | --- | --- | --- | --- |
| `v2` | decaying, amplitude 0.4, t = 4 | 0.21 | 0.30 | 0.09 | about equal to trained |
| `spec` | decaying, spectrum-matched groups | 0.24 | 0.31 | 0.07 | about equal to trained |
| `decay_matched` | decaying, amplitude 0.1, t = 12, no forcing | 0.56 | 0.31 | 0.17 | 0.42 |
| `forced` | same, with DPOT's training forcing | 0.53 | 0.30 | 0.14 | 0.39 |
| `forced_rot` | same, forcing rotated 90° | 0.51 | 0.30 | 0.13 | 0.39 |
| `forced_k21` | same, forcing at another wavenumber | 0.57 | 0.31 | 0.17 | 0.42 |

Pre-registered test on new seeds 3-5 (same pair and pooling; surrogate: 20 noise draws):

| Case | trained | surrogate mean | surrogate 95th pct. | passed |
| --- | --- | --- | --- | --- |
| `decay_matched`, seeds 3 / 4 / 5 | 0.589 / 0.576 / 0.579 | 0.429 / 0.424 / 0.425 | 0.434 / 0.430 / 0.431 | 3 / 3 |
| `forced`, seeds 3 / 4 / 5 | 0.537 / 0.540 / 0.555 | 0.394 / 0.395 / 0.403 | 0.400 / 0.405 / 0.414 | 3 / 3 |

Pre-registered Test 2, all four description blocks removed (same pair and pooling; surrogate built
from all four blocks, 20 noise draws):

| Case | trained | surrogate mean | surrogate 95th pct. | passed |
| --- | --- | --- | --- | --- |
| `decay_matched`, seeds 3 / 4 / 5 | 0.602 / 0.598 / 0.604 | 0.472 / 0.470 / 0.470 | 0.477 / 0.480 / 0.477 | 3 / 3 |
| `forced`, seeds 3 / 4 / 5 | 0.554 / 0.560 / 0.571 | 0.437 / 0.438 / 0.443 | 0.445 / 0.447 / 0.455 | 3 / 3 |

Pre-registered Test 3, MPP-AViT-B, all passing adapter variants (4x4 pooling, three descriptions
removed, seeds 3-5 of `decay_matched` and `forced`; gap = mean of trained − surrogate mean):

| Variant | Input | MPP vs Poseidon-B: above 95th pct. | gap | MPP vs DPOT-S: above 95th pct. | gap | Result |
| --- | --- | --- | --- | --- | --- | --- |
| V3 | 128 px, 10 frames, 4 fields | 6 / 6 | 0.082 | 6 / 6 | 0.039 | Partial |
| V4 | 128 px, 10 frames, 2 fields | 6 / 6 | 0.082 | 6 / 6 | 0.039 | Partial |
| V6 | 128 px, 4 frames, 4 fields | 6 / 6 | 0.095 | 6 / 6 | 0.047 | Partial |
| V8 | 256 px, 10 frames, 4 fields | 3 / 6 | 0.011 | 0 / 6 | 0.000 | Does not generalize |

![Agreement left after removing all three classical descriptions, per stimulus set](results/fig6_regimes.png)

*Figure: trained vs shuffled vs null only; the surrogate baseline (table) came later and changes
the reading. All models pass the plausibility check (error below persistence) in every set.
`results/fig7_cv_kernel.png` shows the rejected kernel analysis and is kept for the record.*

Method in one paragraph: own pseudo-spectral 2D Navier-Stokes solver (verified against an exact
solution); each model gets the flows in its own format (adapters by Navier-Stokes similarity,
documented below); activations from all layers, mean- and 4x4-pooled; each trained model is
compared with a copy whose weights are permuted within every tensor, with a permutation null, and
with classical surrogates (kernel-ridge fit from the descriptions plus matched noise); descriptions
are removed by linear regression on their principal components (or exactly, by group-centring, for
spectrum-matched groups). Decision rules for every robustness step were fixed before the
computation. Earlier stages, superseded claims and negative results (the forcing claim, Walrus,
Poseidon-T/L at late times, "agreement predicts error") follow below.

## Decaying turbulence: convergence explained by classical descriptions

Poseidon and DPOT, two physics foundation models of different architecture, converge strongly
(CKA 0.77 vs 0.18 for weight-shuffled controls), but that convergence is almost entirely explained
by the two classical reduced descriptions of a flow, the **energy spectrum** and the
**coarse-grained field**: once both are removed, trained models agree no more than shuffled ones.

## Second regime: forced turbulence (stimuli "forced", seed 0)

> **Superseded (14 Dec 2026):** the attribution to forcing below no longer holds. The matched
> control `decay_matched` (same flows, no forcing) converges just as strongly; see «Main result».
> Numbers in this section use the old decomposition (110 regressors) and the uncorrected null.

192 flows with the FNO vorticity forcing (as in DPOT's pretraining data), viscosities 1e-4 and 1e-5,
input t = 12 with a 10-frame history at spacing 1.0, target t = 13. Adapters: DPOT native (spacing
1.0, no rescaling); Poseidon with velocities scaled by a = 0.39/rms(u) = 3.31 and lead 1/a, the same
flow by Navier-Stokes similarity (the similarity-predicted lead 0.30 fell between the two best leads
tested on 8 pilot flows, 0.2 and 0.4, and was used without further tuning).
Errors: Poseidon-B 0.068, DPOT-Ti 0.121, DPOT-S 0.128; persistence 0.324.

| Poseidon-B vs DPOT-S, agreement left after removing | Trained | Shuffled | Null 95 % |
| --- | --- | --- | --- |
| mean-pooled: spectrum + coarse field | 0.38 | 0.11 | 0.03 |
| mean-pooled: + anisotropic 2D spectrum | 0.28 | 0.10 | 0.04 |
| 4x4-pooled: spectrum + coarse field | 0.49 | 0.28 | 0.16 |
| 4x4-pooled: + anisotropic 2D spectrum | 0.54 | 0.34 | 0.15 |

In forced turbulence the two architectures share structure beyond three classical descriptions
(radial spectrum, coarse field, anisotropic low-k spectrum); in decaying turbulence they do not.
Across three stimulus seeds (Modal pipeline, 9 runs) the regime difference holds: in forced
turbulence the smallest trained value exceeds the largest control and the null in every seed
(4x4-pooled, all three descriptions removed: Poseidon-B vs DPOT-S 0.55 [0.52-0.59] vs shuffled
0.33 [0.33-0.34], null 0.15; vs DPOT-Ti 0.61 [0.59-0.65] vs 0.30 [0.28-0.30]); in decaying
turbulence (v2, spec) trained is at or below the control. Per-seed results: results/pipeline/
(branch `pipeline`).

Open confound: forced turbulence with the FNO forcing is also DPOT's training distribution.
Control: set `forced_rot`, the same forcing turned by 90 degrees (same physics, unseen direction).
On 8 pilot flows DPOT-S gets worse (0.143 -> 0.189, persistence 0.37 / 0.32) while Poseidon-B,
which never saw forcing, is unchanged (0.07): DPOT has learned the forcing direction.

## Spectrum test (stimuli "spec")

24 groups of 8 siblings that start from an identical 2D spectrum with random phases, evolved like
stimuli v2. At input time the log spectrum is 99.6 % group-determined, the pixels 11 %; all trained
models pass the plausibility check (errors 0.14–0.19 vs persistence 0.29).

| Poseidon-B vs DPOT-S, agreement left | Trained | Shuffled | Null 95 % |
| --- | --- | --- | --- |
| mean-pooled, raw | 0.77 | 0.18 | – |
| mean-pooled, spectrum removed (group-centred) | 0.08 | 0.06 | 0.03 |
| 4x4-pooled, spectrum removed | 0.90 | 0.41 | 0.08 |
| 4x4-pooled, spectrum and coarse field removed | 0.23 | 0.31 | 0.08 |

- Every trained model encodes both descriptions almost perfectly: log spectrum (mean-pooled,
  best layer) 0.83–0.95, coarse field (4x4-pooled, best layer) 0.98–0.99. DPOT-M gives the same raw
  numbers as DPOT-S (0.75 vs 0.15 mean-pooled; 0.10 vs 0.03 without spectrum); its full
  decomposition was too slow for 2 CPU cores and is left for the GPU run.
- Mean-pooled representations of trained models are 87–98 % group-determined (they see mostly the
  spectrum). For Poseidon-B this comes from training (shuffled: 14–17 % in the middle stages); for
  DPOT the Fourier architecture is spectral even when shuffled (92–98 %).
- 4x4-pooled representations of both trained models match the coarse-grained input field almost
  perfectly (CKA 0.98; Poseidon-B shuffled 0.95), which explains the high structural agreement.
- Best-match CKA averages over the first model's layers and is not symmetric; the reverse
  direction (DPOT rows) gives 0.16–0.23 for the mean-pooled, spectrum-removed row. The conclusion
  is the same.

Reproduce: `scripts/make_spectrum_stimuli.py`, `scripts/extract_v2.py --stimuli data/stimuli_spec.npz
--out data/features_spec --models ...`, `scripts/analyse_spectrum_test.py`, `scripts/baseline_decomposition.py`.

## Cross-architecture results (stimuli v2)

Shared stimuli: the same 192 initial conditions, evolved to t = 4.0 with a 10-frame history
(spacing 0.4) for DPOT; target t = 4.4 for every model.

| Model | Relative error | Passes plausibility (< persistence 0.277)? |
| --- | --- | --- |
| Poseidon-B | 0.125 | yes |
| DPOT-Ti / S / M | 0.156 / 0.172 / 0.182 | yes |
| Poseidon-T | 0.409 | no (pretrained on t ≤ 1 only) |
| Poseidon-L | 0.670 | no (pretrained on t ≤ 1 only) |

Only models that pass enter the comparison.

| Pair | Best-match CKA trained | Shuffled control |
| --- | --- | --- |
| Poseidon-B vs DPOT-S | 0.78 | 0.21 |
| Poseidon-B vs DPOT-Ti | 0.78 | 0.22 |
| Poseidon-B vs DPOT-M | 0.76 | 0.21 |
| DPOT-Ti vs DPOT-S | 0.98 | 0.95 |
| DPOT-S vs DPOT-M | 0.96 | 0.96 |

1. **Cross-architecture convergence is real but mostly spectral.** Every layer of DPOT-S tracks the
   log energy spectrum of the input (CKA 0.93–0.95), Poseidon-B 0.64–0.85. With pixel and spectrum
   RDMs partialled out, Poseidon-B vs DPOT-S drops from 0.73 to 0.18 (shuffled: 0.01).
2. **Not only the viscosity effect.** Within each viscosity level, trained similarity stays above
   the control (0.39–0.67 vs 0.08–0.22).
3. **Regime dependence.** At t = 0.25 (v1) the spectrum varies less and models encode it weakly
   (CKA 0.17–0.66); there Poseidon models diverge. At t = 4.0 (v2) all models encode it strongly
   (0.58–0.95) and converge.
4. **Shuffled controls depend on architecture.** Within a family the shuffled baseline is high
   (Poseidon-T vs B on v2: 0.90; DPOT: 0.95), across families low (0.21). Trained-minus-shuffled
   is therefore not comparable across pairs; the spectrum-partialled test is the informative one.
5. **H3 does not hold per stimulus.** Within conditions, local representational agreement does not
   predict error once plain output disagreement is controlled (all p > 0.17; shuffled controls
   show effects of the same size). The condition-level hint in the pilot tracked viscosity.

DPOT adapter (documented choice): vorticity in channel 0, other channels padded with ones as in
DPOT's own pipeline, frames spaced D = 0.4 and scaled by D. By Navier-Stokes similarity this is the
same flow at frame spacing 1, the unit of DPOT's FNO pretraining data. Spacings 0.05–0.5 and a
transposed layout were tested; D = 0.4 untransposed was the only setting clearly better than
persistence at the training-like viscosity.

## Pilot result (stimuli v1, Poseidon family only)

Across 180 analysis specifications, trained Poseidon-T and Poseidon-B share *less*
representational structure than randomly initialised or weight-shuffled copies of the same
networks (95 % of non-embedding specifications). Point 4 above qualifies this: within a family
the shuffled baseline is high by construction.

## What the pilot did

| Step | Detail |
| --- | --- |
| Stimuli | 192 flows from our own pseudo-spectral 2D Navier-Stokes solver (periodic [0,1]^2, 128^2), 2 initial-condition families (sines, Gaussian vortices) x 4 viscosities (1e-4, 4e-4, 1.6e-3, 6.4e-3) x 24 seeds. nu = 4e-4 matches Poseidon's NS pretraining data. Input = state at t=0.25, target = t=0.5. |
| Solver check | Taylor-Green decay exact to 4e-14; energy budget dE/dt = -2 nu Z to 1e-4. |
| In-distribution check | Poseidon-T zero-shot error 4 % (sines) / 3 % (Gauss) at nu = 4e-4 vs 72 % / 45 % for persistence; error rises to 30 % at nu = 6.4e-3, so viscosity works as a continuous, exactly controlled distribution shift. |
| Models | Poseidon-T (21M), -B (158M), -L (629M), pretrained; 3+1 fresh-init controls; 2+1 weight-shuffled controls (trained weights permuted within each tensor: same norms, learning destroyed). |
| Representations | 9 stages (embedding, 4 encoder, 4 decoder), mean-pooled and 4x4-pooled. |
| Metrics | linear CKA, debiased CKA, RSA, partial RSA (input pixel and energy-spectrum RDMs removed), mutual kNN (k=10); bootstrap CIs. |

## Findings (pilot, to be replicated)

1. **No convergence within the Poseidon family.** Mean-pooled CKA between trained T and B is
   0.25–0.38 at every non-embedding stage; untrained pairs reach 0.73–0.93, shuffled pairs
   0.35–0.93 (`results/fig1_convergence_by_stage.png`). The result holds in 95 % of specifications
   (`results/fig2_multiverse.png`).
2. **No size scaling.** B–L (0.20–0.48) and T–L (0.18–0.31) are not more similar than T–B.
3. **Learned structure is real but model-specific.** Trained models encode the initial-condition
   family far more than controls (B up to 0.64 partial RSA vs about 0.05), but each in its own way.
4. **Viscosity is under-represented.** The input energy spectrum alone aligns with viscosity at
   0.52; no model layer exceeds 0.29 (`results/fig3_physics_alignment.png`). This fits the error
   growth under viscosity shift.
5. **Agreement as a trust signal (H3), first hint only.** Across the 8 conditions, T–B agreement
   at the last decoder stage correlates with lower error (Spearman −0.50, n = 8, not significant).
   For sines, agreement collapses from 0.94 to 0.09 exactly where error jumps to 0.30.

Caveats: one stimulus set, one model family with shared architecture and data, Hugging Face
initialisation (std 0.02) for fresh controls, no seed replicates of the trained models.

## Reproduce

```bash
pip install torch transformers==4.29.2 --no-deps  # plus the requirements below
pip install -e path/to/camlab-ethz/poseidon --no-deps
pip install -r requirements.txt
PYTHONPATH=. python scripts/make_stimuli.py                 # ~4 min on 2 CPU cores
PYTHONPATH=. python scripts/extract_pilot.py --models T B L T-rand0 T-rand1 T-rand2 B-rand0 T-shuf0 T-shuf1 B-shuf0
PYTHONPATH=. python scripts/analyse_pilot.py
# cross-architecture (needs github.com/HaoZhongkai/DPOT checked out next to this repo under ext/DPOT)
PYTHONPATH=. python scripts/make_stimuli.py --history --out data/stimuli_v2_hist.npz   # ~20 min
PYTHONPATH=. python scripts/extract_v2.py
PYTHONPATH=. python scripts/analyse_cross.py
PYTHONPATH=. python scripts/spectrum_control.py
PYTHONPATH=. python scripts/h3_per_stimulus.py
PYTHONPATH=. python -m pytest tests
```

## Layout

```
platonic_pde/ns2d.py      batched spectral NS solver + initial-condition families
platonic_pde/extract.py   hook-based activation extraction, Poseidon adapter, controls
platonic_pde/metrics.py   CKA (biased/debiased), RSA, partial RSA, mutual kNN, bootstrap, permutation
scripts/                  make_stimuli, extract_pilot, analyse_pilot
results/                  pilot_results.json, figures, analysis log
```

## Next

1. What Poseidon and DPOT share that MPP at 256 px does not: training data, prediction horizon or
   input resolution.
2. Name the spatially resolved residual physically (e.g. local coherent structures), now that
   global turbulence statistics are excluded.
3. Further architectures, with an adapter-selection rule fixed in advance.

License: MIT.
