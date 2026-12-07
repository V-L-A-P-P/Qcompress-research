from pathlib import Path
from zipfile import ZipFile
from time import perf_counter, process_time
import hashlib, json, resource, sys
import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
ARCHIVE = PROJECT / "data/external/fi2010/BenchmarkDatasets.zip"
OUT = ROOT / "results_helix_prediction"
ARCHIVE_SHA = "cea93692a270724fa91e8f124da641db727d757e5e0f0bb85067709e9932f664"
if not ARCHIVE.is_file():
    ARCHIVE = ARCHIVE.with_name("fi2010_subset.zip")
    ARCHIVE_SHA = "a17d68de9a14879bce75db16c54d7abbcf92328492770aab0b886d83e30afabb"
TRAIN = "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_7.txt"
TEST = "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_7.txt"
N_FEATURES, LABEL_ROW, TEST_EVENTS = 144, 148, 55478
ALPHAS, HELIX_SCALES, RFF_GAMMAS = (0.01, 0.1, 1.0, 10.0), (0.25, 0.5, 1.0, 2.0, 4.0, 8.0), (0.25, 1.0, 4.0)
BLOCK, BOOT, SEED = 512, 2000, 20261205

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def parse_labels(values, context):
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite labels in {context}")
    rounded = np.rint(arr)
    if not np.all(np.abs(arr - rounded) <= 1e-6):
        raise ValueError(f"non-integer labels in {context}")
    out = rounded.astype(np.int8)
    if not set(np.unique(out).tolist()).issubset({1, 2, 3}):
        raise ValueError(f"unexpected class values in {context}: {np.unique(out)}")
    return out

def read_prefix_tokens(stream, n):
    values, carry = [], b""
    while len(values) < n:
        chunk = stream.read(4096)
        if not chunk:
            break
        data = carry + chunk
        tokens = data.split()
        if data and not data[-1:].isspace():
            carry = tokens.pop() if tokens else data
        else:
            carry = b""
        need = n - len(values)
        values.extend(tokens[:need])
    if len(values) != n:
        raise ValueError(f"short token prefix: wanted {n}, got {len(values)}")
    return parse_labels(values, "CF7 test label-5 prefix")

def read_training(z):
    rows, label = [], None
    with z.open(TRAIN) as f:
        for row_idx in range(LABEL_ROW + 1):
            line = f.readline()
            if not line:
                raise ValueError(f"missing train row {row_idx}")
            if row_idx < N_FEATURES:
                row = np.fromstring(line, dtype=np.float32, sep=" ")
                if row.size != 254750 or not np.isfinite(row).all():
                    raise ValueError(f"invalid train feature row {row_idx}: {row.size}")
                rows.append(row)
            elif row_idx == LABEL_ROW:
                raw_label = np.fromstring(line, dtype=np.float64, sep=" ")
                if raw_label.size != 254750:
                    raise ValueError(f"invalid train label row: {raw_label.size}")
                label = parse_labels(raw_label, "CF7 train label-5")
    return np.stack(rows), label

def read_test_prefix(z, ncols):
    rows, label = [], None
    with z.open(TEST) as f:
        for row_idx in range(LABEL_ROW + 1):
            if row_idx < N_FEATURES:
                line = f.readline()
                if not line:
                    raise ValueError(f"missing test feature row {row_idx}")
                row = np.fromstring(line, dtype=np.float32, sep=" ", count=ncols)
                if row.size != ncols or not np.isfinite(row).all():
                    raise ValueError(f"invalid test feature prefix {row_idx}: {row.size}")
                rows.append(row)
            elif row_idx < LABEL_ROW:
                if not f.readline():
                    raise ValueError(f"missing intermediate test label row {row_idx}")
            elif row_idx == LABEL_ROW:
                label = read_prefix_tokens(f, ncols)
    return np.stack(rows), label

def balanced_indices(y, cap, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for cls in (1, 2, 3):
        ids = np.flatnonzero(y == cls)
        if ids.size > cap:
            ids = rng.choice(ids, size=cap, replace=False)
        chosen.append(ids)
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out

def rff_parameters():
    rng = np.random.default_rng(SEED)
    base = rng.normal(size=(N_FEATURES, 288)).astype(np.float32)
    phase = rng.uniform(0, 2 * np.pi, size=288).astype(np.float32)
    return base, phase

RFF_BASE, RFF_PHASE = rff_parameters()

def transform(x, family, param, iqr=None):
    if family == "linear":
        return x
    if family == "helix":
        angle = (2 * np.pi) * x / (float(param) * iqr)
        return np.concatenate((x, np.sin(angle), np.cos(angle)), axis=1).astype(np.float32, copy=False)
    if family == "poly":
        return np.concatenate((x, x * x, x * x * x), axis=1).astype(np.float32, copy=False)
    if family == "rff":
        gamma = float(param)
        omega = RFF_BASE * np.sqrt(2.0 * gamma / N_FEATURES)
        phase = x @ omega + RFF_PHASE
        rff = np.sqrt(2.0 / omega.shape[1]) * np.cos(phase)
        return np.concatenate((x, rff), axis=1).astype(np.float32, copy=False)
    raise ValueError(f"unknown family {family}")

def make_classifier(alpha):
    return RidgeClassifier(alpha=float(alpha), class_weight="balanced", solver="cholesky")

def metric_pack(y, pred):
    return {
        "macro_f1": float(f1_score(y, pred, labels=[1, 2, 3], average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix_labels_1_2_3": confusion_matrix(y, pred, labels=[1, 2, 3]).tolist()
    }

def fit_eval(xfit, yfit, xeval, yeval, family, param, alpha, iqr):
    xtr = transform(xfit, family, param, iqr)
    xev = transform(xeval, family, param, iqr)
    scaler = StandardScaler()
    xtr = scaler.fit_transform(xtr)
    xev = scaler.transform(xev)
    clf = make_classifier(alpha)
    clf.fit(xtr, yfit)
    return clf.predict(xev)

def tune_family(family, params, xfit, yfit, xval, yval, iqr):
    fit_ids = balanced_indices(yfit, 8000, SEED + 11)
    xsub, ysub = xfit[fit_ids], yfit[fit_ids]
    candidates = []
    for param in params:
        for alpha in ALPHAS:
            pred = fit_eval(xsub, ysub, xval, yval, family, param, alpha, iqr)
            score = metric_pack(yval, pred)
            candidates.append({"family": family, "param": param, "alpha": alpha, **score})
    candidates.sort(key=lambda r: (-r["macro_f1"], r["alpha"], float("inf") if r["param"] is None else r["param"]))
    return candidates[0], candidates

def confusion_by_block(y, pred):
    nblocks = len(y) // BLOCK
    out = np.zeros((nblocks, 3, 3), dtype=np.int64)
    for i in range(nblocks):
        s = slice(i * BLOCK, (i + 1) * BLOCK)
        out[i] = confusion_matrix(y[s], pred[s], labels=[1, 2, 3])
    return out

def macro_from_cm(cm):
    tp = np.diag(cm).astype(np.float64)
    den = 2 * tp + (cm.sum(axis=0) - tp) + (cm.sum(axis=1) - tp)
    return float(np.mean(np.divide(2 * tp, den, out=np.zeros(3), where=den > 0)))

def block_delta_ci(y, pred_a, pred_b, seed):
    nblocks = len(y) // BLOCK
    if nblocks < 20:
        raise ValueError(f"too few full bootstrap blocks: {nblocks}")
    cm_a, cm_b = confusion_by_block(y, pred_a), confusion_by_block(y, pred_b)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, nblocks, size=(BOOT, nblocks))
    draws_a = cm_a[ids].sum(axis=1)
    draws_b = cm_b[ids].sum(axis=1)
    delta = np.asarray([macro_from_cm(a) - macro_from_cm(b) for a, b in zip(draws_a, draws_b)])
    point = metric_pack(y, pred_a)["macro_f1"] - metric_pack(y, pred_b)["macro_f1"]
    return float(point), [float(v) for v in np.quantile(delta, [0.025, 0.975])], nblocks

def peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)

def run():
    t0, c0 = perf_counter(), process_time()
    if sha256(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("official archive SHA-256 mismatch")
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    nval = int(TEST_EVENTS * 0.8)
    OUT.mkdir()
    with ZipFile(ARCHIVE) as z:
        train_rows, y_train = read_training(z)
        test_rows, y_test = read_test_prefix(z, nval)
    if set(np.unique(y_train).tolist()) != {1, 2, 3} or set(np.unique(y_test).tolist()) != {1, 2, 3}:
        raise ValueError("unexpected label set; expected exactly {1,2,3}")
    xraw = train_rows.T
    del train_rows
    split = int(0.8 * len(y_train))
    fit_end = split - 100
    if fit_end <= 0:
        raise ValueError("invalid purged chronological split")
    fit_raw = xraw[:fit_end]
    mu = fit_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = fit_raw.std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-8] = 1.0
    xtrain = ((xraw - mu) / sd).astype(np.float32, copy=False)
    del xraw, fit_raw
    xtest = ((test_rows.T - mu) / sd).astype(np.float32, copy=False)
    del test_rows
    q25, q75 = np.quantile(xtrain[:fit_end], [0.25, 0.75], axis=0)
    iqr = (q75 - q25).astype(np.float32)
    iqr[iqr < 1e-3] = 1e-3
    xfit, yfit = xtrain[:fit_end], y_train[:fit_end]
    xval, yval = xtrain[split:], y_train[split:]
    if len(xval) != len(yval):
        raise ValueError("internal validation shape mismatch")
    families = {
        "linear": (None,),
        "helix": HELIX_SCALES,
        "poly": (None,),
        "rff": RFF_GAMMAS
    }
    selected, tuning = {}, {}
    for family, params in families.items():
        best, records = tune_family(family, params, xfit, yfit, xval, yval, iqr)
        selected[family], tuning[family] = best, records
    control_family = max(("poly", "rff"), key=lambda f: selected[f]["macro_f1"])
    final_idx = balanced_indices(y_train, 12000, SEED + 29)
    preds, metrics = {}, {}
    for family in ("linear", "helix", "poly", "rff"):
        config = selected[family]
        preds[family] = fit_eval(xtrain[final_idx], y_train[final_idx], xtest, y_test, family,
                                 config["param"], config["alpha"], iqr)
        metrics[family] = metric_pack(y_test, preds[family])
    delta_linear, ci_linear, nblocks = block_delta_ci(y_test, preds["helix"], preds["linear"], SEED)
    delta_control, ci_control, _ = block_delta_ci(y_test, preds["helix"], preds[control_family], SEED + 1)
    shifted_y = np.roll(y_test, 4096)
    shifted = {f: metric_pack(shifted_y, p) for f, p in preds.items()}
    signal = bool(delta_linear > 0 and ci_linear[0] > 0)
    specific = bool(signal and delta_control > 0 and ci_control[0] > 0)
    result = {
        "experiment": "FI-M1P FI-2010 label-5 helix application screen",
        "status": "development_signal" if signal else "no_development_signal",
        "scope": "CF7 development only; label-5 pointwise classification; feature rows were previously opened; no per-stock or quantum-advantage claim",
        "archive_sha256": ARCHIVE_SHA,
        "freeze_sha256": sha256(ROOT / "FI2010_HELIX_PREDICT_FREEZE.md"),
        "script_sha256": sha256(Path(__file__)),
        "protocol_amendment_sha256": sha256(ROOT / "FI2010_HELIX_PREDICT_AMENDMENT_1.md"),
        "data": {"train_features_shape": [144, 254750], "test_features_prefix_shape": [144, nval],
                 "label_row_zero_based": LABEL_ROW, "train_label_values_used": int(len(y_train)),
                 "test_label_values_used": int(len(y_test)), "test_label_suffix_values_parsed": 0, "label_parser_chunk_bytes": 4096, "label_parser_final_chunk_unparsed": True,
                 "train_label_counts": {str(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
                 "test_label_counts": {str(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
                 "class_semantics": {"1": "up", "2": "stationary", "3": "down"}},
        "split": {"internal_fit_events": int(fit_end), "purged_events": 100,
                  "internal_validation_events": int(len(yval)), "test_validation_prefix_events": int(nval)},
        "transform": {"input_standardization": "fit on chronological internal-fit portion only; final refit scaler uses selected model fit sample",
                      "helix_period": "c * train IQR per feature", "helix_scales": list(HELIX_SCALES),
                      "alphas": list(ALPHAS), "rff_gammas": list(RFF_GAMMAS), "class_weight": "balanced",
                      "tuning_sample_cap_per_class": 8000, "final_sample_cap_per_class": 12000,
                      "rff_seed": SEED},
        "internal_selection": {"selected": selected, "best_classical_control": control_family, "all_candidate_scores": tuning},
        "test_metrics": metrics,
        "paired_block_bootstrap": {"block_events": BLOCK, "resamples": BOOT, "seed": SEED, "full_blocks": nblocks,
                                   "helix_minus_linear_macro_f1": {"delta": delta_linear, "ci95": ci_linear},
                                   "helix_minus_best_classical_control": {"family": control_family, "delta": delta_control, "ci95": ci_control}},
        "gates": {"development_signal_vs_linear": signal, "helix_specific_signal_vs_equal_dim_control": specific,
                  "practical_signal": bool(specific and delta_linear >= 0.01)},
        "circular_shift_negative_control": {"label_shift_events": 4096, "metrics": shifted},
        "resources": {"wall_s": perf_counter() - t0, "cpu_s": process_time() - c0, "peak_rss_bytes": peak_rss_bytes()},
        "limitations": ["CF7 labels are development evidence, not fresh confirmation", "CF7 feature values were opened earlier",
                        "aggregated matrices have no verified stock offsets", "no VQC, QPU, compression, or archive-size measurement"]
    }
    np.savez_compressed(OUT / "predictions.npz", y_test=y_test, **{f"pred_{k}": v for k, v in preds.items()})
    result["predictions_sha256"] = sha256(OUT / "predictions.npz")
    (OUT / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"status": result["status"], "gate": result["gates"], "selected": selected,
                      "test_metrics": metrics, "paired_block_bootstrap": result["paired_block_bootstrap"],
                      "resources": result["resources"], "result": str(OUT / "result.json")}, indent=2))

if __name__ == "__main__":
    run()
