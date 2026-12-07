# FI-Q6 CF9 confirmation Amendment 1 — finite-shot supplement

Date: 2026-12-05, before any CF9 data access.

The original conditional freeze covered analytic confirmation. To satisfy the project's shot-accounting objective, add a secondary, descriptive finite-shot measurement to the same one-time CF9 evaluation. The primary confirmation metrics, gate, models, candidate scale rule, and test population do not change.

The frozen supplement uses 256 and 1,024 shots per event, ten shot repeats, all local-Z and ring-ZZ observables sampled jointly from one computational-basis bitstring, and a deterministic uniform sample of 4,096 event positions (seed 20261249; labels do not select the sample). Trained checkpoints remain frozen. Report event-level predictions, per-seed/repeat macro-F1, paired Q3−Q2 contrasts, exact circuit-execution and qubit-outcome counts, and CPU sampling time. The supplement is descriptive and does not alter the analytic gate or permit tuning on CF9.

This is an ideal probability-sampling simulator, not a physical QPU or hardware-noise experiment. Record the freeze amendment hash before the CF9 member is read.
