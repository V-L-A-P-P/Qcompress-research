from pathlib import Path
from zipfile import ZipFile
from time import perf_counter, process_time
import json, resource, sys
from datetime import datetime, timezone
import numpy as np
import torch
import pennylane as qml
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from fi2010_helix_confirm_cf8 import TRAIN8, read_cf8_member
from fi2010_helix_predict import ARCHIVE, ARCHIVE_SHA, LABEL_ROW, N_FEATURES, balanced_indices, metric_pack, sha256
from fi_q3_direct_phase import mutual_information_discrete
from fi_q5_zz_readout import NREAD, SEED, SEEDS, deep_output, make_deep_circuit, model_predict, q_predict
from fi_q6_period_scale import C_VALUES, helix_map_c, phase_map_c

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_fi_q6_confirm_cf9"
TEST9 = "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_9.txt"
MI_SEED, BOOT_SEED, BLOCK, BOOT = 20261237, 20261248, 512, 2000
SHOT_BUDGETS, SHOT_REPEATS, SHOT_SAMPLE_N, SHOT_SEED = (256, 1024), 10, 4096, 20261249

def peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)

def read_member(z, member):
    rows, labels, ncols = [], None, None
    f = z.open(member)
    (OUT / "cf9_access_started.json").write_text(json.dumps({"member": member, "opened_utc": datetime.now(timezone.utc).isoformat(), "access_count": 1}, indent=2) + "\n")
    with f:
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
            else:
                raw = np.fromstring(line, dtype=np.float64, sep=" ")
                if raw.size != ncols:
                    raise ValueError(f"invalid label row: {raw.size}, expected {ncols}")
                labels = np.rint(raw).astype(np.int8)
                if not np.allclose(raw, labels, atol=1e-8) or set(np.unique(labels).tolist()) != {1, 2, 3}:
                    raise ValueError("unexpected CF9 label values")
    return np.stack(rows), labels

def model_from_state(npz, c, family, seed):
    if family == "mlp_matched":
        model = torch.nn.Sequential(torch.nn.Linear(8, 3), torch.nn.Tanh(), torch.nn.Linear(3, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)).double()
    elif family == "mlp_full":
        model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Tanh(), torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)).double()
    elif family == "linear":
        model = torch.nn.Linear(8, 3).double()
    else:
        raise ValueError(f"unsupported classical family: {family}")
    state = {name: torch.as_tensor(npz[f"{family}_seed{seed}_{name.replace('.', '_')}"]) for name in model.state_dict()}
    model.load_state_dict(state)
    return model

def block_cms(y, pred):
    nblocks = len(y) // BLOCK
    if nblocks < 20:
        raise ValueError(f"too few full bootstrap blocks: {nblocks}")
    return np.stack([confusion_matrix(y[i * BLOCK:(i + 1) * BLOCK], pred[i * BLOCK:(i + 1) * BLOCK], labels=[1, 2, 3]) for i in range(nblocks)])

def macro_from_cm(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(np.float64)
    fp = cm.sum(axis=-2) - tp; fn = cm.sum(axis=-1) - tp
    den = 2 * tp + fp + fn
    return np.mean(np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0), axis=-1)

def mean_seed_block_ci(y, preds_a, preds_b, seed):
    cms_a = np.stack([block_cms(y, p) for p in preds_a]); cms_b = np.stack([block_cms(y, p) for p in preds_b])
    nblocks = cms_a.shape[1]; rng = np.random.default_rng(seed)
    ids = rng.integers(0, nblocks, size=(BOOT, nblocks))
    sum_a, sum_b = cms_a[:, ids].sum(axis=2), cms_b[:, ids].sum(axis=2)
    delta_draws = (macro_from_cm(sum_a) - macro_from_cm(sum_b)).mean(axis=0)
    point = np.mean([metric_pack(y, a)["macro_f1"] - metric_pack(y, b)["macro_f1"] for a, b in zip(preds_a, preds_b)])
    return {"mean_seed_delta": float(point), "ci95": [float(v) for v in np.quantile(delta_draws, [.025, .975])],
            "bootstrap_replicates": BOOT, "block_events": BLOCK, "full_blocks": int(nblocks), "unused_tail_events": int(len(y) - nblocks * BLOCK)}

def make_probability_circuit(entangle):
    dev = qml.device("default.qubit", wires=8, shots=None)
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(alpha, theta):
        if alpha.ndim != 2 or alpha.shape[1] != 8 or theta.shape != (2, 8, 5):
            raise ValueError("unexpected FI-Q6 probability circuit input shape")
        for j in range(8):
            qml.RY(alpha[:, j], wires=j)
        for layer in range(2):
            for j in range(8):
                qml.RX(theta[layer, j, 0], wires=j); qml.RY(theta[layer, j, 1], wires=j); qml.RZ(theta[layer, j, 2], wires=j)
            if entangle:
                for j in range(8):
                    qml.CNOT(wires=[j, (j + 1) % 8])
            for j in range(8):
                qml.RX(theta[layer, j, 3], wires=j); qml.RY(theta[layer, j, 4], wires=j)
        return qml.probs(wires=range(8))
    return circuit

def readout_table():
    bits = ((np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1).astype(np.float64)
    z = 1.0 - 2.0 * bits
    return np.concatenate((z, z * np.roll(z, -1, axis=1)), axis=1)

def probability_batches(circuit, theta, x):
    rows = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            alpha = torch.as_tensor(x[start:start + 256], dtype=torch.float64)
            rows.append(circuit(alpha, theta).detach().cpu().numpy())
    p = np.concatenate(rows)
    if p.shape != (len(x), 256):
        raise ValueError(f"unexpected probability shape: {p.shape}")
    p = np.clip(p, 0.0, 1.0); p /= p.sum(axis=1, keepdims=True)
    return p

def sample_readout_features(probabilities, shots, rng, observables):
    features = np.empty((len(probabilities), observables.shape[1]), dtype=np.float64)
    for i, p in enumerate(probabilities):
        counts = rng.multinomial(shots, p)
        features[i] = counts @ observables / shots
    return features

def run():
    wall0, cpu0 = perf_counter(), process_time()
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    q6_path, freeze_path = ROOT / "results_fi_q6" / "result.json", ROOT / "FI_Q6_CONFIRM_CF9_FREEZE.md"
    amendment_path = ROOT / "FI_Q6_CONFIRM_CF9_AMENDMENT_1.md"
    if not amendment_path.exists():
        raise SystemExit("finite-shot amendment missing; exiting before any CF9 member is opened")
    if sha256(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("official archive SHA-256 mismatch")
    q6 = json.loads(q6_path.read_text())
    if q6["status"] != "development_candidate_found" or q6["candidate_selection"]["selected_candidate_c"] is None:
        raise SystemExit("Q6 gate failed; exiting before any CF9 member is opened")
    if q6.get("freeze_sha256") != sha256(ROOT / "FI_Q6_FREEZE.md") or q6.get("script_sha256") != sha256(ROOT / "fi_q6_period_scale.py"):
        raise SystemExit("Q6 hash mismatch; exiting before any CF9 member is opened")
    if [p["c"] for p in q6["period_results"]] != list(C_VALUES) or q6["period_results"][0].get("q5_reproduction_check", "").startswith("passed") is False:
        raise SystemExit("Q6 completion/reproduction gate failed; exiting before any CF9 member is opened")
    c = float(q6["candidate_selection"]["selected_candidate_c"])
    if c not in C_VALUES:
        raise ValueError(f"invalid selected c: {c}")
    weights_path = ROOT / "results_fi_q6" / f"predictions_c{c:g}.npz"
    if not weights_path.exists():
        raise FileNotFoundError(weights_path)
    npz = np.load(weights_path, allow_pickle=False)
    with ZipFile(ARCHIVE) as z:
        train_rows, y_train = read_cf8_member(z, TRAIN8)
    raw = train_rows.T; del train_rows
    split, ntrain = int(0.8 * len(y_train)), len(y_train); fit_end = split - 100
    mu = raw[:fit_end].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = raw[:fit_end].std(axis=0, dtype=np.float64).astype(np.float32); sd[sd < 1e-8] = 1.0
    xtrain = ((raw - mu) / sd).astype(np.float32, copy=False); del raw
    q25, q75 = np.quantile(xtrain[:fit_end], [0.25, 0.75], axis=0)
    iqr = (q75 - q25).astype(np.float32); iqr[iqr < 1e-3] = 1e-3
    mi_ids = np.sort(np.random.default_rng(MI_SEED).choice(fit_end, size=min(50000, fit_end), replace=False))
    phase_mi = phase_map_c(xtrain[mi_ids], iqr, c)
    mi = mutual_information_discrete(phase_mi, y_train[mi_ids], bins=16)
    channels = np.argsort(-(mi[:144] + mi[144:]), kind="stable")[:4]
    period_row = next(p for p in q6["period_results"] if p["c"] == c)
    if channels.tolist() != period_row["selected_channels_zero_based"]:
        raise ValueError("selected channels differ from frozen Q6 result; CF9 remains unopened")
    selected_cols = np.concatenate((channels, channels + 144))
    phase_mu, phase_sd = phase_mi[:, selected_cols].mean(axis=0), phase_mi[:, selected_cols].std(axis=0)
    phase_sd[phase_sd < 1e-8] = 1.0
    train_ids = balanced_indices(y_train[:fit_end], 3000, SEED)
    val_ids = np.asarray(npz["validation_ids"], dtype=np.int64)
    yval = np.asarray(npz["validation_labels"])
    if not np.array_equal(y_train[val_ids], yval):
        raise ValueError("Q6 validation labels mismatch; CF9 remains unopened")
    def selected_angles(x):
        p = phase_map_c(x, iqr, c)[:, selected_cols]
        return (np.pi * np.tanh(((p - phase_mu) / phase_sd) / 2.0)).astype(np.float64)
    aval = selected_angles(xtrain[val_ids])
    preflight = {}
    for family in ("q2", "q3"):
        circuit = make_deep_circuit(family == "q3")
        for seed in SEEDS:
            theta = torch.as_tensor(npz[f"{family}_seed{seed}_theta"], dtype=torch.float64)
            head = torch.nn.Linear(NREAD, 3, dtype=torch.float64)
            with torch.no_grad():
                head.weight.copy_(torch.as_tensor(npz[f"{family}_seed{seed}_head_weight"], dtype=torch.float64))
                head.bias.copy_(torch.as_tensor(npz[f"{family}_seed{seed}_head_bias"], dtype=torch.float64))
            pred = q_predict(circuit, theta, head, aval)
            saved = np.asarray(npz[f"pred_{family}_seed{seed}"])
            if not np.array_equal(pred, saved):
                raise ValueError(f"Q6 {family} seed{seed} preflight mismatch; CF9 remains unopened")
            preflight[f"{family}_seed{seed}"] = "exact validation predictions reproduced"
    for family in ("mlp_matched", "mlp_full", "linear"):
        for seed in SEEDS:
            model = model_from_state(npz, c, family, seed)
            pred = model_predict(model, aval)
            saved = np.asarray(npz[f"pred_{family}_seed{seed}"])
            if not np.array_equal(pred, saved):
                raise ValueError(f"Q6 {family} seed{seed} preflight mismatch; CF9 remains unopened")
            preflight[f"{family}_seed{seed}"] = "exact validation predictions reproduced"
    readouts = readout_table()
    for family in ("q2", "q3"):
        theta = torch.as_tensor(npz[f"{family}_seed{SEEDS[0]}_theta"], dtype=torch.float64)
        alpha = torch.as_tensor(aval[:16], dtype=torch.float64)
        probability_circuit = make_probability_circuit(family == "q3")
        probs = probability_batches(probability_circuit, theta, aval[:16])
        sampled_expectations = probs @ readouts
        exact_expectations = deep_output(make_deep_circuit(family == "q3"), alpha, theta).detach().cpu().numpy()
        if not np.allclose(sampled_expectations, exact_expectations, rtol=0, atol=1e-8):
            raise ValueError(f"{family} bitstring readout preflight mismatch; CF9 remains unopened")
        preflight[f"{family}_bitstring_readout"] = "Z/ZZ from p(z) reproduces analytic circuit expectations"
    OUT.mkdir()
    with ZipFile(ARCHIVE) as z:
        test_rows, ytest = read_member(z, TEST9)
    xtest = ((test_rows.T - mu) / sd).astype(np.float32, copy=False); del test_rows
    atest = selected_angles(xtest)
    predictions = {}
    for family in ("q2", "q3"):
        circuit = make_deep_circuit(family == "q3")
        for seed in SEEDS:
            theta = torch.as_tensor(npz[f"{family}_seed{seed}_theta"], dtype=torch.float64)
            head = torch.nn.Linear(NREAD, 3, dtype=torch.float64)
            with torch.no_grad():
                head.weight.copy_(torch.as_tensor(npz[f"{family}_seed{seed}_head_weight"], dtype=torch.float64))
                head.bias.copy_(torch.as_tensor(npz[f"{family}_seed{seed}_head_bias"], dtype=torch.float64))
            predictions[f"{family}_seed{seed}"] = q_predict(circuit, theta, head, atest)
    for family in ("mlp_matched", "mlp_full", "linear"):
        for seed in SEEDS:
            predictions[f"{family}_seed{seed}"] = model_predict(model_from_state(npz, c, family, seed), atest)
    hmi = helix_map_c(xtrain[mi_ids], iqr, c); hscale = StandardScaler().fit(hmi)
    htrain = hscale.transform(helix_map_c(xtrain[train_ids], iqr, c)).astype(np.float32)
    htest = hscale.transform(helix_map_c(xtest, iqr, c)).astype(np.float32)
    ridge = RidgeClassifier(alpha=0.01, class_weight="balanced", solver="cholesky").fit(htrain, y_train[train_ids])
    predictions["full_helix_ridge"] = ridge.predict(htest)
    score_rows = {name: metric_pack(ytest, pred) for name, pred in predictions.items()}
    primary = {}
    for right, seed_base in (("q2", BOOT_SEED), ("mlp_matched", BOOT_SEED + 1)):
        left_preds = [predictions[f"q3_seed{s}"] for s in SEEDS]
        right_preds = [predictions[f"{right}_seed{s}"] for s in SEEDS]
        deltas = [score_rows[f"q3_seed{s}"]["macro_f1"] - score_rows[f"{right}_seed{s}"]["macro_f1"] for s in SEEDS]
        primary[f"q3_minus_{right}"] = {"per_seed_macro_f1_delta": deltas,
                                         "positive_seeds": int(np.sum(np.asarray(deltas) > 0)),
                                         **mean_seed_block_ci(ytest, left_preds, right_preds, seed_base)}
    passed = all(primary[k]["mean_seed_delta"] > 0 and primary[k]["ci95"][0] > 0 for k in primary) and primary["q3_minus_q2"]["positive_seeds"] >= 2
    shot_sample_ids = np.sort(np.random.default_rng(SHOT_SEED).choice(len(ytest), size=min(SHOT_SAMPLE_N, len(ytest)), replace=False))
    yshot = ytest[shot_sample_ids]; ashot = atest[shot_sample_ids]; observables = readout_table()
    shot_predictions, shot_records = {}, []
    shot_wall0, shot_cpu0 = perf_counter(), process_time()
    for family in ("q2", "q3"):
        circuit = make_probability_circuit(family == "q3")
        for seed in SEEDS:
            theta = torch.as_tensor(npz[f"{family}_seed{seed}_theta"], dtype=torch.float64)
            head_w = np.asarray(npz[f"{family}_seed{seed}_head_weight"], dtype=np.float64)
            head_b = np.asarray(npz[f"{family}_seed{seed}_head_bias"], dtype=np.float64)
            probs = probability_batches(circuit, theta, ashot)
            for shots in SHOT_BUDGETS:
                for repeat in range(SHOT_REPEATS):
                    rng = np.random.default_rng(SHOT_SEED + (0 if family == "q2" else 100_000) + seed * 1000 + shots * 10 + repeat)
                    features = sample_readout_features(probs, shots, rng, observables)
                    pred = (features @ head_w.T + head_b).argmax(axis=1) + 1
                    key = f"{family}_seed{seed}_shots{shots}_repeat{repeat}"
                    shot_predictions[key] = pred.astype(np.int8)
                    shot_records.append({"family": family, "seed": seed, "shots_per_event": shots, "repeat": repeat,
                                         **metric_pack(yshot, pred)})
    shot_wall_s, shot_cpu_s = perf_counter() - shot_wall0, process_time() - shot_cpu0
    shot_summary = {}
    for shots in SHOT_BUDGETS:
        q2_scores = np.asarray([[r["macro_f1"] for r in shot_records if r["family"] == "q2" and r["seed"] == seed and r["shots_per_event"] == shots] for seed in SEEDS])
        q3_scores = np.asarray([[r["macro_f1"] for r in shot_records if r["family"] == "q3" and r["seed"] == seed and r["shots_per_event"] == shots] for seed in SEEDS])
        repeat_delta = (q3_scores - q2_scores).mean(axis=0)
        mlp_score = float(np.mean([metric_pack(yshot, predictions[f"mlp_matched_seed{s}"][shot_sample_ids])["macro_f1"] for s in SEEDS]))
        shot_summary[str(shots)] = {"q2_mean_macro_f1": float(q2_scores.mean()), "q3_mean_macro_f1": float(q3_scores.mean()),
                                    "q3_minus_q2_mean": float(repeat_delta.mean()),
                                    "q3_beats_q2_repeats": int(np.sum(repeat_delta > 0)), "shot_repeats": SHOT_REPEATS,
                                    "matched_mlp_analytic_mean_macro_f1_on_shot_subset": mlp_score,
                                    "q3_minus_mlp_point_difference": float(q3_scores.mean() - mlp_score),
                                    "per_seed_q3_means": {str(seed): float(q3_scores[i].mean()) for i, seed in enumerate(SEEDS)},
                                    "per_seed_q2_means": {str(seed): float(q2_scores[i].mean()) for i, seed in enumerate(SEEDS)}}
    total_shot_executions = len(shot_sample_ids) * sum(SHOT_BUDGETS) * SHOT_REPEATS * len(SEEDS) * 2
    shot_predictions["shot_sample_ids"] = shot_sample_ids
    shot_predictions["shot_sample_labels"] = yshot
    np.savez_compressed(OUT / "cf9_test_predictions.npz", y_true=ytest, **predictions)
    np.savez_compressed(OUT / "cf9_finite_shot_predictions.npz", **shot_predictions)
    result = {"experiment": "FI-Q6 one-time CF9 confirmation", "status": "confirmation_pass" if passed else "confirmation_fail",
              "scope": "CF9 test only; models trained on CF8; no CF9 train/validation access; classifier not compressor",
              "CF9_opened": True, "archive_sha256": ARCHIVE_SHA, "freeze_sha256": sha256(freeze_path),
              "amendment_sha256": sha256(amendment_path), "q6_result_sha256": sha256(q6_path), "script_sha256": sha256(Path(__file__)),
              "selected_c": c, "selected_channels_zero_based": channels.tolist(),
              "data": {"CF8_train_events": int(ntrain), "CF9_test_events": int(len(ytest)),
                       "CF9_label_counts": {str(k): int(v) for k, v in zip(*np.unique(ytest, return_counts=True))},
                       "class_semantics": {"1": "up", "2": "stationary", "3": "down"}},
              "preflight": preflight, "test_metrics": score_rows, "primary_contrasts": primary,
              "finite_shot_supplement": {"status": "descriptive_only", "readout": "8 local Z + 8 ring ZZ from the same Z-basis bitstrings",
                                          "shots_per_event": list(SHOT_BUDGETS), "repeats": SHOT_REPEATS,
                                          "sample_events": int(len(shot_sample_ids)), "sample_seed": SHOT_SEED,
                                          "sample_selection": "uniform positions, independent of labels",
                                          "sample_label_counts": {str(k): int(v) for k, v in zip(*np.unique(yshot, return_counts=True))},
                                          "shot_seed_rule": "base + family_offset + model_seed*1000 + shots*10 + repeat",
                                          "total_circuit_executions": int(total_shot_executions),
                                          "single_qubit_outcomes": int(total_shot_executions * 8),
                                          "wall_s": shot_wall_s, "cpu_s": shot_cpu_s,
                                          "summary": shot_summary, "runs": shot_records},
              "gate": "both mean Q3 contrasts positive and paired 95% CIs above 0; Q3 beats Q2 on >=2/3 seeds",
              "resources": {"wall_s": perf_counter() - wall0, "cpu_s": process_time() - cpu0,
                            "peak_rss_bytes": peak_rss_bytes(), "analytic_statevector": True},
              "limitations": ["finite-shot supplement is an ideal multinomial sampling simulator, not QPU or hardware noise",
                              "no rate-distortion or archive", "single temporal fold", "no generic quantum advantage claim"]}
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "selected_c": c, "primary_contrasts": primary,
                      "resources": result["resources"], "result": str(OUT / "result.json")}, indent=2), flush=True)

if __name__ == "__main__":
    run()
