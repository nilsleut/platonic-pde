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
