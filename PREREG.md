# Pre-registration: trained models vs classical surrogates

Fixed and committed on 15 Dec 2026, **before** any data for the seeds below was generated. Analysis
code is frozen at the commit that adds this file. Only the options listed under "Code changes" may
be added.

## Hypothesis

After linear removal of the three classical descriptions, Poseidon-B and DPOT-S agree more than
surrogate models that contain only classical information plus independent noise.

On seeds 0-2 this held in 12 of 12 cases. Those seeds suggested the hypothesis, so they do not count
as evidence. This test uses new seeds only.

## Design

- **Stimulus sets:** `decay_matched` and `forced`, unchanged generators and base seeds.
- **Seeds:** 3, 4, 5. All six (set, seed) cases are new data.
- **Models:** Poseidon-B, DPOT-S, DPOT-Ti and their weight-shuffled copies; unchanged adapters.
- **Analysis:** `scripts/decompose.py`, row `minus_spectrum_coarse_2dspec`, principal components
  10/40/20, 4x4 pooling, permutation null with n_perm = 50.
- **Surrogates:** as in Block U (`--surrogate`, `--surrogate-row minus_spectrum_coarse_2dspec`), with
  **20 independent noise draws** per case (noise seeds 1000-1019).

## Decision rule

- **Primary pair:** Poseidon-B vs DPOT-S.
- **Per case:** «passed» if the trained CKA lies above the 95th percentile of the 20 surrogate CKAs.
- **Confirmed** if *both* hold:
  - at least 5 of 6 cases pass, *and*
  - the mean of (trained − mean surrogate) over the 6 cases is ≥ 0.05.
- **Not confirmed:** otherwise. The README then states the gap as not replicated.
- **Reported, not decisive:** Poseidon-B vs DPOT-Ti, mean pooling, shuffled controls and the null.

## Code changes allowed

- An option for the number of surrogate draws and their noise seeds.
- A local runner for stimulus generation and extraction, if Modal is unavailable. Its output must be
  identical in format to the Modal pipeline. Before use, check it by regenerating one existing case
  (`forced`, seed 0): stimuli must match bit for bit, features to float tolerance.

Nothing else changes.

## Amendment 1 (15 Dec 2026, before any data for seeds 3-5 exists)

The bit-for-bit criterion for the local runner was too strict. Regenerating `forced` seed 0 locally
(Windows) reproduces the Modal (Linux) stimuli up to rounding in the last float32 bit: 79-451 of
several million entries differ, at most 6e-8 relative to the maximum. Generator, seeds, scalars and
labels are identical. The cause is platform-dependent FFT rounding. The replacement criterion is
checked on `forced` seed 0, and all three conditions must hold:

1. **Stimuli:** max |local − Modal| / max |Modal| ≤ 1e-6.
2. **Features:** for every model (Poseidon-B, DPOT-S, DPOT-Ti, shuffled copies), layer and pooling,
   linear CKA between local and Modal features ≥ 0.999.
3. **Analysis:** `decompose.py` (row `minus_spectrum_coarse_2dspec`, 4x4, Poseidon-B vs DPOT-S) on
   local features reproduces the Modal-based trained, shuffled and surrogate values within 0.01
   absolute.

If any condition fails, the test waits for Modal. Hypothesis, design and decision rule are unchanged.

---

# Pre-registration 2: further classical descriptions and a third architecture

Fixed and committed on 15 Dec 2026, **before** any analysis with the descriptions or the model
below. The stimuli and features for seeds 0-5 already exist; what is fixed here is the analysis
and the decision rule.

## Test 2: does the surrogate gap survive further classical descriptions?

### Fourth description block «sf»

Computed from the input field of each stimulus, the same field as for the other three blocks:

- **Velocity structure functions:** longitudinal and transverse second-order structure functions
  S2, plus longitudinal S3 and S4, at 8 log-spaced separations from 1 to 32 grid cells (averaged
  over both axes).
- **Vorticity structure function:** second-order S2 at the same separations.
- **Vorticity histogram:** 16 bins over ±4 standard deviations of the stimulus' own vorticity, plus
  the standard deviation itself, skewness and kurtosis.
- **Coherent vortices:** connected regions with |ω| > 2σ, using periodic connectivity. Features are
  their number, mean area, largest area and max |ω|.
- **Global quantities:** energy, enstrophy and palinstrophy.

All features are log-transformed where strictly positive, then standardized. **K_SF = 20**
principal components. The block is residualized on the first three blocks, in the same way the
existing blocks are residualized on each other. Total regressors 90 ≤ N/2.

### New row

`minus_all4` = `minus_spectrum_coarse_2dspec` followed by removal of the sf block. **Surrogates as
before**, with two changes: the kernel fit uses all four blocks, and the noise is matched to the
residual after `minus_all4`. 20 draws, noise seeds 1000-1019.

### Decision rule

- **Data:** seeds 3-5, `decay_matched` and `forced`, Poseidon-B vs DPOT-S, 4x4 pooling. These are
  the same six cases as pre-registration 1.
- **«Gap survives»:** trained > 95th percentile of the 20 surrogates in ≥ 5 of 6 cases, *and* mean
  (trained − mean surrogate) ≥ 0.05.
- **«Gap explained»:** otherwise. The README then reports that the gap is accounted for by
  structure-function and vortex statistics.
- **Always reported:** the ratio of the mean gap under `minus_all4` to the mean gap under
  pre-registration 1 (0.151).
- **Reported, not decisive:** seeds 0-2, `forced_rot`, `forced_k21`, DPOT-Ti and mean pooling.

## Test 3: third architecture (only if it passes the plausibility check)

- **Candidate:** a pretrained multi-physics transformer with public weights whose training data
  includes 2D incompressible Navier-Stokes. First choice is MPP-AViT (Multiple Physics
  Pretraining). The adapter must follow Navier-Stokes similarity, as for the other models, and be
  documented.
- **Plausibility, fixed now:** prediction error below persistence on `decay_matched` and `forced`,
  seed 0. The candidate gets at most 8 adapter variants, *all* reported. If none passes, the model
  is documented as a negative result, as Walrus was, and Test 3 ends.
- **If it passes:** the pairs (new model vs Poseidon-B) and (new model vs DPOT-S) go through
  `minus_spectrum_coarse_2dspec` with surrogates, exactly as in pre-registration 1, on seeds 3-5 of
  both sets.
- **Rule:** the same as in pre-registration 1, applied per pair.
  - **«Generalizes to a third architecture»:** both pairs pass.
  - **«Partial»:** one pair passes.
  - **«Does not generalize»:** neither passes.

## Amendment 2 (16 Dec 2026, after Test 3, before the analysis below)

The rule for choosing among the MPP adapter variants that passed the plausibility check was not
recorded in advance. V8 was chosen because it had the smallest mean error. To make the Test 3
conclusion independent of that choice, the Test 3 analysis is repeated for **every** passing
variant (4 of 8). The rule itself is unchanged.

- **«Does not generalize» stands** if at most one variant yields «Generalizes» or «Partial».
- **«Variant-dependent»** otherwise. The README then reports the Test 3 result as
  adapter-dependent.

## Addendum, 30 Dec 2026 (after all results; the text above is unchanged)

30 Dec 2026: The classical surrogates used above are invalid (the kernel fit interpolates the real features). The pre-registered comparisons against them do not support the claim. Under revision.
Audit: `scripts/posthoc/surrogate_audit.py`, `results/analysis/surrogate_audit/`.
