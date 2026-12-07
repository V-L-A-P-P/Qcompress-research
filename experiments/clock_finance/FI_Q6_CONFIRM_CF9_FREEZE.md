# FI-Q6 conditional confirmation on CF9

Date: 2026-12-05, preregistered before any CF9 data access.

## Execution gate

Run this confirmation only if `results_fi_q6/result.json` has `status=development_candidate_found`, includes a non-null `selected_candidate_c`, has completed all four frozen scales, and its c=.5 FI-Q5 reproducibility check passed. The selected c must be read from the frozen rule in FI-Q6; no manual substitution is allowed. The confirmation script must verify these conditions and all hashes before opening any CF9 member. If any check fails, exit without reading CF9.

## Question and data

Does the FI-Q6 candidate show an entanglement-specific label-5 classification benefit on the next temporal fold? Use the official NoAuction_Zscore CF9 **test** matrix only. Use CF8 train as the only fitting data and reproduce the frozen preprocessing/feature selection and model checkpoints from FI-Q6. Do not use CF9 train, CF9 validation, or any CF9 labels for fitting, scaling, channel selection, checkpoint selection, thresholds, or calibration.

This is a one-time temporal confirmation for a task-specific classifier on classical financial data. It is not an archive compressor, rate–distortion result, finite-shot experiment, QPU result, or generic quantum-advantage claim.

## Frozen models and metrics

Evaluate the three already saved checkpoints for Q2, Q3 and matched 8→3→16→3 MLP at the selected c. Include the stronger MLP, linear and full-helix Ridge as secondary context, using the same CF8-fitted transforms and saved Q6 predictions/weights; do not retrain or select on CF9. Primary metrics are macro-F1, balanced accuracy and accuracy. Primary paired contrasts are Q3−Q2 and Q3−matched MLP.

Report all three seed-specific scores and differences. Use a paired moving-block bootstrap with 512-event blocks and 2,000 resamples for each primary contrast. Confirmation passes only if both mean contrasts are positive, both paired 95% intervals are entirely above zero, and Q3 beats Q2 on at least 2/3 seeds. A failed confirmation closes this candidate; no further c/model selection on CF9.

## Finite-shot readout supplement

As a predeclared secondary resource check, evaluate Q2 and Q3 using common computational-basis bitstring samples for all 16 commuting Z/ZZ readouts. Use `S={256,1024}` shots per event, ten independent shot repeats, and a deterministic uniform sample of 4,096 CF9 test event positions selected with seed 20261249 without using labels. Apply the frozen analytic-trained checkpoint and head directly to the sampled expectation estimates; do not retrain or recalibrate. Report macro-F1 per seed/repeat, Q3−Q2 and Q3−matched-MLP contrasts, shot executions, single-qubit outcomes and simulation time. This is descriptive on the 4,096-event subset; it does not change the primary analytic confirmation gate and has no inferential CI.

## Audit and resources

Save the CF9 member path, archive/freeze/script hashes, sample/label counts, predictions, confusion matrices, block-bootstrap seeds, wall/CPU time and peak RSS. Record that CF9 was opened once. CF8 test remains unused. The finite-shot supplement is an ideal sampling simulation, not QPU/noise data; no model/header bytes or compressor RD are inferred from this test.
