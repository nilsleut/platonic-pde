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

30 Dec 2026: The classical surrogates used above are invalid (the kernel fit interpolates the real features). The pre-registered comparisons against them do not support the claim. The project is closed; see the README.
Audit: `scripts/posthoc/surrogate_audit.py`, `results/analysis/surrogate_audit/`.

## Calibration, exploratory (30 Dec 2026, committed before procedures (b) and (c) were computed)

Question: can residual agreement after a classical prediction learned on other seeds
(`scripts/posthoc/pooled_seeds.py`) tell shared **non-classical** from shared **classical** structure
when the answer is known? This is a calibration on synthetic model pairs, not a test of the real models.

**Synthetic pairs** (`scripts/posthoc/calibration.py`), on the 1152 existing flows of `decay_matched`
and of `forced`. Each model consists of a linear classical part taken from a randomly drawn real layer,
an unshared part (its own random convolutional network applied to the input field) and a shared part S.
Eigenvalue decay, linear R2 and residual variance follow the real layer.

| Scenario | Shared beyond the linear classical part |
| --- | --- |
| S0 | nothing |
| S1a | smooth nonlinear functions of 6 leading description components |
| S1b | smooth nonlinear functions of all 69 description components (hard to learn) |
| S2 | functions of the phases of the fine field (6 <= k <= 12) |
| S2half | as S2, half the shared share of variance |
| S3 | S1b and S2 in equal parts |

The shared share of the residual variance (`RHO` in the code) was set on 6 separate pilot pairs so that
procedure (a) gives a residual CKA of about 0.44, as in the real models. Only (a) and out-of-sample R2
were looked at in the pilot. The classical predictor explains -0.002 of S2 out of sample (960 flows),
0.06-0.09 of S1b and 0.19-0.24 of S1a.

**Procedures** (each value: mean over the six held-out seeds; linear + kernel prediction, three blocks):

- (a) residual CKA with 960 training flows;
- (b) as (a), but models A and B are predicted from disjoint halves of the training flows (480 each,
  balanced over the four flow cells; mean of both assignments);
- (c) (b) at 160, 240, 320 and 480 flows per half, least-squares fit of c + s * N^(-1/2); the value is c.

**Rule.** Threshold per procedure and set: mean + 3 standard deviations of 10 S1b pairs (100-109).
A pair passes if its value is above the threshold. A procedure is **calibrated** if, on 20 new pairs per
scenario (200-219) and in both sets, at most 1 of 20 passes in each of S0, S1a and S1b, and at least
16 of 20 pass in each of S2half and S3.

- **One is calibrated:** a new decision rule and new seeds follow.
- **None is calibrated:** the question is not decidable with this approach and amount of data. No further
  procedures are tried.

**Limits known before the computation:**

1. S1b, S2 and S3 are matched in (a), and S2half lies below them by construction. So (a) can hardly
   pass, and (b) only if it changes the order. The informative procedure is (c).
2. The result depends on how hard S1b is to learn, which is a choice. Here the nonlinear predictor
   explains 0.10-0.11 of its linear residual, less than in the real models (0.15-0.23), so S1b is
   the harder case. A shared classical function that cannot be learned at all from 960 flows cannot be
   told from S2 by any of these procedures. This is reported as S1bhard, outside the rule.
3. Every synthetic model has one layer; the real comparison takes the best match over layers.
