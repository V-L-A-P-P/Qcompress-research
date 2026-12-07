from pathlib import Path
from zipfile import ZipFile
from time import perf_counter, process_time
import json, resource, sys
import numpy as np
from fi2010_helix_predict import (
    ARCHIVE, ARCHIVE_SHA, LABEL_ROW, N_FEATURES, PROJECT, SEED, TEST, TRAIN,
    balanced_indices, block_delta_ci, fit_eval, metric_pack, parse_labels, sha256
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_helix_confirm_cf8"
TRAIN8 = "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_8.txt"
TEST8 = "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_8.txt"
CONFIGS = {
    "linear": (None, 0.01),
    "helix": (0.5, 0.01),
    "poly": (None, 0.01),
    "rff": (0.25, 1.0)
}
SELECTION_SEED = 20261234

def read_cf8_member(z, member):
    rows, labels, ncols = [], None, None
    with z.open(member) as f:
        for row_idx in range(LABEL_ROW + 1):
            line = f.readline()
            if not line:
                raise ValueError(f"missing row {row_idx}: {member}")
            if row_idx < N_FEATURES:
                row = np.fromstring(line, dtype=np.float32, sep=" ")
                if ncols is None:
                    ncols = row.size
                if row.size != ncols or not np.isfinite(row).all():
                    raise ValueError(f"invalid feature row {row_idx}: {row.size}, expected {ncols}")
                rows.append(row)
            elif row_idx == LABEL_ROW:
                raw = np.fromstring(line, dtype=np.float64, sep=" ")
                if raw.size != ncols:
                    raise ValueError(f"invalid label row: {raw.size}, expected {ncols}")
                labels = parse_labels(raw, f"CF8 {member} label-5")
    return np.stack(rows), labels

def peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)

def run():
    wall0, cpu0 = perf_counter(), process_time()
    if sha256(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("official archive SHA-256 mismatch")
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    OUT.mkdir()
    with ZipFile(ARCHIVE) as z:
        train_rows, y_train = read_cf8_member(z, TRAIN8)
        test_rows, y_test = read_cf8_member(z, TEST8)
    xraw, xtest_raw = train_rows.T, test_rows.T
    del train_rows, test_rows
    if set(np.unique(y_train).tolist()) != {1, 2, 3} or set(np.unique(y_test).tolist()) != {1, 2, 3}:
        raise ValueError("unexpected CF8 label set; expected exactly {1,2,3}")
    mu = xraw.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = xraw.std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-8] = 1.0
    xtrain = ((xraw - mu) / sd).astype(np.float32, copy=False)
    xtest = ((xtest_raw - mu) / sd).astype(np.float32, copy=False)
    del xraw, xtest_raw
    q25, q75 = np.quantile(xtrain, [0.25, 0.75], axis=0)
    iqr = (q75 - q25).astype(np.float32)
    iqr[iqr < 1e-3] = 1e-3
    train_idx = balanced_indices(y_train, 12000, SELECTION_SEED)
    predictions, metrics = {}, {}
    for family, (param, alpha) in CONFIGS.items():
        predictions[family] = fit_eval(xtrain[train_idx], y_train[train_idx], xtest, y_test,
                                       family, param, alpha, iqr)
        metrics[family] = metric_pack(y_test, predictions[family])
    delta_linear, ci_linear, nblocks = block_delta_ci(y_test, predictions["helix"], predictions["linear"], 20261206)
    delta_poly, ci_poly, _ = block_delta_ci(y_test, predictions["helix"], predictions["poly"], 20261207)
    delta_rff, ci_rff, _ = block_delta_ci(y_test, predictions["helix"], predictions["rff"], 20261208)
    shifted_y = np.roll(y_test, 4096)
    result = {
        "experiment": "FI-M1C frozen FI-2010 CF8 label-5 confirmation",
        "status": "confirmation_pass" if delta_linear > 0 and ci_linear[0] > 0 else "confirmation_fail",
        "archive_sha256": ARCHIVE_SHA,
        "freeze_sha256": sha256(ROOT / "FI2010_HELIX_CONFIRM_CF8_FREEZE.md"),
        "script_sha256": sha256(Path(__file__)),
        "development_source": "FI-M1P CF7 train-internal selection; exact configs frozen before CF8 content access",
        "data": {"train_features_shape": [N_FEATURES, int(len(y_train))],
                 "test_features_shape": [N_FEATURES, int(len(y_test))],
                 "train_label_counts": {str(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
                 "test_label_counts": {str(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
                 "class_semantics": {"1": "up", "2": "stationary", "3": "down"}},
        "configs": {k: {"param": v[0], "alpha": v[1]} for k, v in CONFIGS.items()},
        "fit": {"sample_cap_per_class": 12000, "sampling_seed": SELECTION_SEED,
                "features": N_FEATURES, "scaler_stats": "CF8 train only", "class_weight": "balanced"},
        "test_metrics": metrics,
        "paired_block_bootstrap": {"block_events": 512, "resamples": 2000, "primary_seed": 20261206,
                                   "full_blocks": nblocks,
                                   "helix_minus_linear_macro_f1": {"delta": delta_linear, "ci95": ci_linear},
                                   "helix_minus_polynomial_macro_f1_secondary": {"delta": delta_poly, "ci95": ci_poly},
                                   "helix_minus_rff_macro_f1_secondary": {"delta": delta_rff, "ci95": ci_rff}},
        "gate": {"primary_helix_minus_linear_positive_ci": bool(delta_linear > 0 and ci_linear[0] > 0),
                 "helix_specific_vs_polynomial": bool(delta_poly > 0 and ci_poly[0] > 0),
                 "helix_specific_vs_rff": bool(delta_rff > 0 and ci_rff[0] > 0)},
        "circular_shift_negative_control": {"label_shift_events": 4096,
                                             "metrics": {k: metric_pack(shifted_y, v) for k, v in predictions.items()}},
        "resources": {"wall_s": perf_counter() - wall0, "cpu_s": process_time() - cpu0, "peak_rss_bytes": peak_rss_bytes()},
        "limitations": ["same FI-2010 benchmark, next anchored day only", "aggregated feature matrices lack verified stock offsets",
                        "classification score is not trading return", "no compression, VQC, QPU, or quantum-advantage test"]
    }
    np.savez_compressed(OUT / "predictions.npz", y_test=y_test, **{f"pred_{k}": v for k, v in predictions.items()})
    result["predictions_sha256"] = sha256(OUT / "predictions.npz")
    (OUT / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"status": result["status"], "gate": result["gate"], "test_metrics": metrics,
                      "paired_block_bootstrap": result["paired_block_bootstrap"],
                      "resources": result["resources"], "result": str(OUT / "result.json")}, indent=2))

if __name__ == "__main__":
    run()
