# CRA-R2 — one-shot lossy random access to real classical telemetry

Frozen 2026-12-05 before computing source statistics or fitting encoders. This is a new application test of the known 2→1 QRAC, not a claim that QRAC itself is novel or that it compresses a replayable file.

## Question and hypothesis

For one future query to a classical telemetry record, can one transmitted/stored qubit recover the requested event more accurately than the optimal one-bit classical lossy code? A positive result is limited to one consumed query. It does not imply smaller lossless archives or repeated random access from one copy.

Primary hypothesis: on the untouched ETTh2 stream, the train-optimized one-qubit code has higher held-out average query accuracy than the exact train-optimized one-bit classical code at equal query prior w=0.5 and ideal channel. Practical signal threshold: +2 percentage points. Secondary noise points use Bloch shrink η∈{0.95,0.90,0.80,0.70}; query priors w∈{0.60,0.75,0.90} are exploratory only and cannot replace the primary result.

## Data and access record

Source: `data/raw/d10_etth1/ETTh2.csv`, SHA-256 `a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b`, 2,417,960 bytes. ETTh2 was transfer-only and not used in E50. Before this freeze, the header and first 119 data rows were read solely to confirm the schema; no aggregate statistics, model selection, or test-period values were inspected. Fixed channels: `HUFL` and `OT`.

Split by row order before feature construction: train [0,10452), validation [10452,13936), test [13936,17420). Within each split, discard its first row and construct binary events `x=1[HUFL_t>HUFL_(t−1)]`, `y=1[OT_t>OT_(t−1)]`; do not difference across split boundaries. No threshold is fitted. The held-out test is generated and opened once after the train/validation preflight and code audit pass.

## Methods and controls

- C1: globally optimal deterministic one-bit encoder and per-query decoder for the empirical training distribution, found by exhaustive enumeration. Validation is used only for a frozen tie-break if training optima tie.
- Q1: source-aware one-qubit code. For each of four `(x,y)` symbols, prepare a pure Bloch vector; use two binary projective measurements whose relative angle is optimized on training data. Freeze angle and state map before test access. One requested bit consumes one prepared qubit and one measurement.
- X2: exact two-bit classical transmission, reported as the lossless utility reference, not as a matched-rate control.
- Both lossy methods receive the same pair and query index; no source metadata is free. Query prior is w=P(query HUFL)=0.5 primary. Other priors are secondary.

## Outcomes, uncertainty and decision rule

Primary metric: held-out expected bit accuracy and paired difference Q1−C1. Use 10,000 moving-block bootstrap replicates with 168-row blocks; report 95% CI. Also report Hamming distortion, per-query accuracy, source entropy, conditional frequency table, and error by week. Report all secondary priors/noise points without selecting a favorable one post hoc.

A research signal passes if the primary CI lower bound is above zero. A practically useful signal additionally requires point gain ≥2 pp and a positive paired lower bound at η≥0.80 on the frozen noise grid. If either gate fails, report the negative/inconclusive result.

## Full resource ledger

Report one classical bit versus one physical qubit per pair separately; do not equate their physical cost. Count payload, headers, model/angle metadata and their amortization, state-preparation rotations, query-dependent measurement basis operations, exactly one shot per query, source/query frequency, wall time, CPU time and peak RSS. Noise is an analytic depolarizing/readout simulation. No QPU, physical latency, energy or repeated-query capability is claimed. A separate classical archive that can answer repeated queries must be reported as a different service, not folded into the one-shot comparison.

## Integrity gates

Use a fresh script and result directory; never overwrite prior CRA-R1 or E50 artifacts. Record source/config/script hashes and all seeds. Independent audit recomputes the exhaustive classical optimum, quantum Born probabilities, and bootstrap from saved predictions. The test is not used to tune the Bloch angle, query weights, event definition, or noise model.
