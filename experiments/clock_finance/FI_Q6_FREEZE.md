# FI-Q6 — period-scale sweep after FI-Q5 gate failure

Date: 2026-12-05, before training.

## Why this branch is open

FI-Q5 failed the entanglement-specific gate: adding CNOT and joint Z/ZZ readout did not beat Q2 without CNOT. Its freeze explicitly directs the next step to another development route without opening CF9. This screen follows E18's single-axis period-scale question. It does not reopen FI-Q5 or establish a compressor.

## Hypothesis and scope

Test whether the phase scale used to prepare the selected financial features explains the absence of a Q3-over-Q2 signal. Compare four predeclared scales `c ∈ {0.25, 0.5, 1.0, 2.0}` in `sin/cos(2πx/(c·IQR))`. At each scale, channel selection is recalculated using train-only mutual information. Q2/Q3 circuits, Z+ZZ readout, MLPs, seeds, split, optimizer, update count, batch indices and checkpoint rule remain identical to FI-Q5.

This is exploratory classification on classical FI-2010 data. CF8 test and CF9 are excluded. It is not a compression/rate-distortion study, finite-shot result, QPU result, or quantum-advantage claim.

## Data and models

Use the same verified archive and NoAuction_Zscore CF8 train member as FI-Q5. Internal chronological split is first 80% fit, purge 100, final 20% development validation. Train-only MI uses the same 50,000 event sample, 16 bins, and seed. For each `c`, rank the 144 feature channels by MI(sin)+MI(cos), retain the top four pairs, and map the eight standardized phase coordinates with `α=π·tanh(z/2)`.

For each `c`, train Q2/Q3 two-layer 8-qubit circuits with the FI-Q5 local-Z/ring-ZZ readout, matched 8→3→16→3 MLP, larger 8→8→16→3 MLP and 8→3 linear control. Recompute the 432D full-helix Ridge context at that same c. Use seeds {11,29,47}, 3,000/class cap, 12,000-event validation sample, Adam lr=.003, batch64, 600 updates, checkpoints every 50 updates and best validation macro-F1 per seed. Reuse FI-Q5's deterministic data, seed and batch construction for paired comparison. The c=.5 cell must reproduce FI-Q5's selected channels and scores within numerical tolerance; otherwise stop before interpreting the sweep.

## Decision rule

Per c, report mean and each-seed macro-F1 for Q2, Q3, both MLPs, linear and full-helix Ridge. A period-scale candidate passes only if Q3 exceeds both Q2 and the matched MLP in mean and wins against each on at least 2/3 seeds. If one or more c values pass, select the passing c with the largest mean Q3−Q2; ties choose the smaller c. This is a development candidate only; freeze a separate confirmation before any CF9 access. If no c passes, CF9 remains sealed and no entanglement-specific financial lead is claimed from this sweep.

## Resource accounting

Expected runtime is approximately four FI-Q5 screens (~16 minutes) based on measured FI-Q5 wall time; report actual wall, CPU and peak RSS. The simulator is analytic statevector and counts no shots. All per-c scores, histories, predictions, configs and code/protocol hashes are saved. Checkpoint-selected validation scores are descriptive; no confirmatory confidence intervals are calculated.
