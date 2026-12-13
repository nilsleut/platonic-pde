# platonic-pde

**Do physics foundation models see the same flow?** Representational convergence across PDE
foundation models, measured against the controls that make such claims interpretable.

Status: pilot (13 Dec 2026). Poseidon family only (T, B, L); Walrus, DPOT and MPP follow on GPU.

## Pilot result in one sentence

Across 180 analysis specifications, trained Poseidon-T and Poseidon-B share *less*
representational structure than randomly initialised or weight-shuffled copies of the same
networks (95 % of non-embedding specifications), so pretraining drives these models apart rather
than together, and a raw CKA value without such controls cannot be read as convergence.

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

Walrus (1.3B) and DPOT need a GPU: same stimuli through their adapters, then the cross-architecture
comparison. Then 500+ stimuli, rollout errors over longer horizons, and the full specification curve.

License: MIT.
