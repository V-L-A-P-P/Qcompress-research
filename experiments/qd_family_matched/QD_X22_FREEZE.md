# QD-X22 — one-qubit QAE versus uncompressed quantum memory with fresh states

Frozen 2026-12-05 before generating evaluation states or calculating X22 metrics. This is a new, fresh-state resource comparison; it reuses the already selected X3 models and four known source mechanisms without retuning them. It does not claim a new QAE principle or source-topology generalization.

## Question and hypothesis

When storage noise is present, can a source-family-conditioned 4q→1q QAE preserve states at least as well as retaining all four input qubits, while using one rather than four memory qubits? The comparison charges noise to every conditional encode/decode gate and to storage. The uncompressed control uses no compression gates and is therefore the operational raw-memory reference. The ideal 3q span code is shown only as an optimistic context bound, not as the primary noisy control.

Primary conditions: λ1=0.0001, λ2=0.001 after each one-/two-qubit conditional gate and λmem∈{0.01,0.025}. Secondary grid: λ2∈{0,0.0001,0.0005,0.001} × λmem∈{0,0.001,0.005,0.01,0.025}, with λ1 fixed. Channel definitions match X14/X21. No point is selected after test access.

## Frozen inputs and new evaluation states

Reuse source matrices `experiments/qd_cross_mechanism/source_matrices_x3.npz` (SHA-256 `787ea3e3ab9c51b608eaf03b3ef282fc416964f703350f5ed15cffb2cdf7579a`), selected X3 models, and the X11/X13 product-projective calibration records. Model seeds: ring 927, star 911, brickwork 911, alternating_cz 923. Model/source hashes are embedded in the runner output. X20/X21 evaluation states are forbidden.

Generate 256 fresh logical Haar states per family using seeds 30101–30104, then embed them in the four frozen source subspaces. Calibration confusion is fixed to X13 λcal=.01; the label has independent bit-flip p=.01 and 3× repetition. This charges 12 calibration states per family bank and 6 transmitted label bits per stream as in X14; the old calibration matrix is not re-estimated or tuned on X22. The simulation uses exact probabilities, not finite-shot calibration.

## Methods

1. **Conditional QAE:** apply the selected family-specific inverse encoder; add noise after every gate; store one logical qubit under λmem; decode with the forward encoder and reset trash; average fidelity over the frozen family-label confusion and label channel.
2. **Raw memory:** store all four source qubits for the same duration under the same per-qubit λmem; no encode/decode gates. This is the primary fair operational reference for storing the same state without compression.
3. **Ideal 3q span reference:** exact noiseless span compression with λmem on three stored qubits. Report as an optimistic bound only; no gate-noisy claim is made for it.

## Metrics and decision rules

Report mean and worst-family state fidelity, per-family fidelity, paired ΔF versus raw memory, 95% stratified bootstrap CI over the 256 fresh states per family, stored qubits and qubit-time, encode/decode one-/two-qubit gate counts and depth, calibration states/measurements, transmitted label bits, model-bank bytes, and amortized setup per N∈{1,16,256,4096} stored states. Record CPU wall/process time, peak RSS, simulator/backend, and actual shots (zero analytic shots). No QPU, device latency, or energy claim.

A resource-use signal passes at a primary point if conditional QAE's paired mean-fidelity difference has a 95% CI lower bound above −0.005, its worst-family fidelity is at least .95, and it uses one stored qubit versus four raw-memory qubits. A stronger fidelity advantage is separately reported only when the CI lower bound is above zero. Report both primary points regardless of outcomes. This does not collapse qubit-time, gates, bytes, and fidelity into one arbitrary scalar.

## Integrity gates

Before scoring, verify source/model/calibration hashes, encoder unitarity, noiseless fast/full agreement below 1e−10, new state seeds and uniqueness, and that no X20/X21 test arrays are read. Save all per-state predictions. Independently recompute summaries and bootstrap from saved predictions. A failed preflight stops dependent scoring and is recorded. Never overwrite existing X20/X21 outputs.
