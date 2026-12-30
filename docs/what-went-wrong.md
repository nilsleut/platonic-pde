# What went wrong

30 December 2026. This project asked whether two physics foundation models (Poseidon-B and DPOT-S) share
structure beyond classical descriptions of a flow. A pre-registered test said yes. The test was invalid.

## The mistake

The baseline was a "classical surrogate" of each model: its features predicted from the classical
descriptions by kernel regression, plus independent noise. It was meant to contain classical information
only. The fit had 186-191 effective degrees of freedom for 192 flows and was evaluated in sample, on the
flows it was fitted to. It therefore reproduced the real features almost exactly, including any structure
it was meant to exclude. The surrogates were the real features plus noise, and the reported gap (0.15)
came from that noise. With the noise scaled to match the real residual variance, the surrogates agree with
each other as much as the trained models do (0.559 vs 0.563).

## Why pre-registration did not catch it

Pre-registration fixes the rule before the data. It does not check that the test measures what it claims
to measure. The rule was followed exactly, on new data, and 6 of 6 cases passed.

## What would have caught it

- Applying the full rule to weight-shuffled networks. They passed as well, 6 of 6 (mean gap 0.0504,
  threshold 0.05).
- Checking the effective degrees of freedom of the fit against the number of flows.
- Calibrating the procedure on synthetic model pairs with a known answer before the confirmatory run.

## How it was found

By reading the code before a planned extension, and before the paper was submitted. An audit with a rule
fixed in advance confirmed it in 6 of 6 cases (`results/analysis/surrogate_audit/`). The draft was withdrawn.

## What still holds

1. Raw agreement between the two models is largely classical. In early decaying flows, CKA is 0.77 vs 0.18
   for weight-shuffled controls, and almost all of it is the energy spectrum and the coarse field.
2. After linear removal of the descriptions, trained models agree more than weight-shuffled ones in
   late-time flows (0.51-0.57 vs 0.30-0.31). This does not show structure beyond classical descriptions.
3. Part of that remainder is a nonlinear classical function (exploratory). Learned on 960 flows from other
   seeds, it explains a further 12-23 % of the linear residual, and agreement falls from about 0.51 to
   0.44 (shuffled 0.18-0.24). The curve has not saturated.

Whether anything non-classical is left is not decidable with this approach. In a later calibration on
synthetic pairs, none of three procedures detected it when it was there (0 of 20 pairs per scenario). Two
of the three could hardly have passed, because the scenarios were matched to the same residual agreement.
