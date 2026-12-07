from pathlib import Path
from time import perf_counter, process_time
import json, resource, sys
import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from fi2010_helix_confirm_cf8 import TRAIN8, read_cf8_member
from fi2010_helix_predict import ARCHIVE, ARCHIVE_SHA, balanced_indices, metric_pack, sha256
from qhc.quantum import make_batched_circuit, batched_output

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_fi_q3"
NQ, BATCH, STEPS = 8, 64, 600
SEEDS, SEED = (11, 29, 47), 20261235
FAMILIES = ("q2", "q3", "mlp_matched", "mlp_full", "linear")

def peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)

def phase_map(x, iqr):
    angle = 2 * np.pi * x / (0.5 * iqr)
    return np.concatenate((np.sin(angle), np.cos(angle)), axis=1).astype(np.float32, copy=False)

def feature_map(x, iqr):
    angle = 2 * np.pi * x / (0.5 * iqr)
    return np.concatenate((x, np.sin(angle), np.cos(angle)), axis=1).astype(np.float32, copy=False)

def mutual_information_discrete(values, labels, bins=16):
    result = np.zeros(values.shape[1], dtype=np.float64)
    quantiles = np.linspace(0, 1, bins + 1)
    for j in range(values.shape[1]):
        edges = np.unique(np.quantile(values[:, j], quantiles))
        code = np.searchsorted(edges[1:-1], values[:, j], side="right")
        table = np.zeros((bins, 3), dtype=np.float64)
        for b, cls in zip(code, labels):
            table[b, int(cls) - 1] += 1
        joint = table / table.sum()
        px, py = joint.sum(axis=1, keepdims=True), joint.sum(axis=0, keepdims=True)
        denom = px @ py
        mask = joint > 0
        result[j] = np.sum(joint[mask] * np.log(joint[mask] / denom[mask]))
    return result

def macro_f1(y, pred):
    return float(f1_score(y, pred, labels=[1, 2, 3], average="macro", zero_division=0))

def q_predict(circuit, theta, head, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            xt = torch.as_tensor(x[i:i + 256], dtype=torch.float64)
            out.append(head(batched_output(circuit, xt, theta)).argmax(1).cpu().numpy() + 1)
    return np.concatenate(out)

def model_predict(model, x):
    with torch.no_grad():
        return model(torch.as_tensor(x, dtype=torch.float64)).argmax(1).cpu().numpy() + 1

def train_one(family, seed, xtrain, ytrain, xval, yval, batches, weights):
    torch.manual_seed(seed)
    if family in ("q2", "q3"):
        circuit = make_batched_circuit(n=NQ, entangle=(family == "q3"), diff_method="backprop")
        theta = torch.nn.Parameter(torch.as_tensor(np.random.default_rng(seed).normal(0, 0.1, (NQ, 5)), dtype=torch.float64))
        head = torch.nn.Linear(NQ, 3, dtype=torch.float64)
        params = [theta, *head.parameters()]
        forward = lambda xb: head(batched_output(circuit, xb, theta))
        predict = lambda xv: q_predict(circuit, theta, head, xv)
    elif family == "mlp_matched":
        model = torch.nn.Sequential(torch.nn.Linear(8, 2), torch.nn.Tanh(), torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3)).double()
        params = list(model.parameters())
        forward, predict = model, lambda xv: model_predict(model, xv)
    elif family == "mlp_full":
        model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3)).double()
        params = list(model.parameters())
        forward, predict = model, lambda xv: model_predict(model, xv)
    else:
        model = torch.nn.Linear(8, 3).double()
        params = list(model.parameters())
        forward, predict = model, lambda xv: model_predict(model, xv)
    opt = torch.optim.Adam(params, lr=0.003)
    xt, yt = torch.as_tensor(xtrain, dtype=torch.float64), torch.as_tensor(ytrain - 1, dtype=torch.long)
    best, hist, best_pred = {"macro_f1": -1.0, "step": 0}, [], None
    for step in range(STEPS + 1):
        if step % 50 == 0:
            pred = predict(xval)
            rec = {"step": step, "macro_f1": macro_f1(yval, pred), "accuracy": float(accuracy_score(yval, pred))}
            hist.append(rec)
            if rec["macro_f1"] > best["macro_f1"]:
                best, best_pred = rec.copy(), pred.copy()
                if family in ("q2", "q3"):
                    weights[f"{family}_seed{seed}_theta"] = theta.detach().cpu().numpy().copy()
                    weights[f"{family}_seed{seed}_head_weight"] = head.weight.detach().cpu().numpy().copy()
                    weights[f"{family}_seed{seed}_head_bias"] = head.bias.detach().cpu().numpy().copy()
                else:
                    for name, val in model.state_dict().items():
                        weights[f"{family}_seed{seed}_{name.replace('.', '_')}"] = val.detach().cpu().numpy().copy()
        if step == STEPS:
            break
        loss = torch.nn.functional.cross_entropy(forward(xt[batches[step]]), yt[batches[step]])
        opt.zero_grad(); loss.backward(); opt.step()
    weights[f"pred_{family}_seed{seed}"] = best_pred
    return {"family": family, "seed": seed, "selected_checkpoint": best, "history": hist}

def run():
    wall0, cpu0 = perf_counter(), process_time()
    if sha256(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("official archive SHA-256 mismatch")
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    OUT.mkdir()
    with __import__("zipfile").ZipFile(ARCHIVE) as z:
        rows, y = read_cf8_member(z, TRAIN8)
    raw = rows.T
    del rows
    split, n = int(0.8 * len(y)), len(y)
    fit_end = split - 100
    if set(np.unique(y).tolist()) != {1, 2, 3}:
        raise ValueError("unexpected CF8 training labels")
    mu = raw[:fit_end].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = raw[:fit_end].std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-8] = 1.0
    x = ((raw - mu) / sd).astype(np.float32, copy=False)
    del raw
    q25, q75 = np.quantile(x[:fit_end], [0.25, 0.75], axis=0)
    iqr = (q75 - q25).astype(np.float32); iqr[iqr < 1e-3] = 1e-3
    mi_rng = np.random.default_rng(20261237)
    mi_ids = np.sort(mi_rng.choice(fit_end, size=min(50000, fit_end), replace=False))
    mi_phase = phase_map(x[mi_ids], iqr)
    mi = mutual_information_discrete(mi_phase, y[mi_ids], bins=16)
    source_scores = mi[:144] + mi[144:]
    channels = np.argsort(-source_scores, kind="stable")[:4]
    selected_cols = np.concatenate((channels, channels + 144))
    phase_mu, phase_sd = mi_phase[:, selected_cols].mean(axis=0), mi_phase[:, selected_cols].std(axis=0)
    phase_sd[phase_sd < 1e-8] = 1.0
    train_ids = balanced_indices(y[:fit_end], 3000, SEED)
    val_pool = np.arange(split, n)
    val_ids = np.sort(np.random.default_rng(20261236).choice(val_pool, size=min(12000, len(val_pool)), replace=False))
    def selected_angles(ids):
        p = phase_map(x[ids], iqr)[:, selected_cols]
        z = (p - phase_mu) / phase_sd
        return (np.pi * np.tanh(z / 2.0)).astype(np.float64)
    atrain, aval = selected_angles(train_ids), selected_angles(val_ids)
    htrain = feature_map(x[train_ids], iqr)
    hval = feature_map(x[val_ids], iqr)
    hscale = StandardScaler().fit(mi_phase[:,:0]) if False else None
    mi_h = feature_map(x[mi_ids], iqr)
    hscale = StandardScaler().fit(mi_h)
    htrain = hscale.transform(htrain).astype(np.float32)
    hval = hscale.transform(hval).astype(np.float32)
    ytrain, yval = y[train_ids], y[val_ids]
    rng = np.random.default_rng(SEED + 100)
    batches = {seed: rng.integers(0, len(train_ids), size=(STEPS, BATCH)) for seed in SEEDS}
    weights = {"validation_ids": val_ids, "validation_labels": yval}
    runs = []
    for family in FAMILIES:
        for seed in SEEDS:
            runs.append(train_one(family, seed, atrain, ytrain, aval, yval, batches[seed], weights))
    ridge = RidgeClassifier(alpha=0.01, class_weight="balanced", solver="cholesky").fit(htrain, ytrain)
    ridge_pred = ridge.predict(hval)
    weights["pred_full_helix_ridge"] = ridge_pred
    summary = {}
    for fam in FAMILIES:
        scores = [r["selected_checkpoint"]["macro_f1"] for r in runs if r["family"] == fam]
        summary[fam] = {"per_seed_macro_f1": scores, "mean_macro_f1": float(np.mean(scores))}
    delta = np.asarray(summary["q3"]["per_seed_macro_f1"]) - np.asarray(summary["mlp_matched"]["per_seed_macro_f1"])
    summary["q3_minus_matched_mlp_per_seed"] = delta.tolist()
    summary["q3_minus_matched_mlp_mean"] = float(delta.mean())
    summary["q3_positive_seeds_vs_matched_mlp"] = int(np.sum(delta > 0))
    summary["q3_minus_q2_mean"] = float((np.asarray(summary["q3"]["per_seed_macro_f1"]) - np.asarray(summary["q2"]["per_seed_macro_f1"])).mean())
    summary["q3_minus_full_mlp_mean"] = float((np.asarray(summary["q3"]["per_seed_macro_f1"]) - np.asarray(summary["mlp_full"]["per_seed_macro_f1"])).mean())
    np.savez_compressed(OUT / "validation_predictions_selected_models.npz", **weights)
    result = {
        "experiment": "FI-Q3 direct phase-pair VQC development screen",
        "status": "development_gate_pass" if summary["q3_minus_matched_mlp_mean"] > 0 and summary["q3_positive_seeds_vs_matched_mlp"] >= 2 else "development_gate_fail",
        "scope": "CF8 train internal validation only; CF8 test/CF9 excluded; not compression",
        "archive_sha256": ARCHIVE_SHA, "freeze_sha256": sha256(ROOT / "FI_Q3_FREEZE.md"),
        "script_sha256": sha256(Path(__file__)),
        "data": {"train_events": int(n), "fit_events": int(fit_end), "purged_events": 100,
                 "train_sample_events": int(len(train_ids)), "validation_sample_events": int(len(val_ids)),
                 "mi_sample_events": int(len(mi_ids)), "selected_source_channels_zero_based": channels.tolist(),
                 "selected_phase_columns_zero_based": selected_cols.tolist(),
                 "selected_channels_combined_mi": {str(i): float(source_scores[i]) for i in channels},
                 "all_phase_coordinate_mi": mi.tolist()},
        "representation": {"helix_c": 0.5, "phase_coords": 8, "mi_bins": 16,
                           "mi_seed": 20261237, "angle_map": "pi*tanh(z/2)"},
        "training": {"seeds": list(SEEDS), "optimizer": "Adam", "learning_rate": 0.003,
                     "batch_size": BATCH, "updates": STEPS, "checkpoint_interval": 50,
                     "train_cap_per_class": 3000, "validation_seed": 20261236},
        "models": {"q2": "8-qubit VQC, CNOT ring off, 67 parameters", "q3": "8-qubit VQC, CNOT ring on, 67 parameters",
                   "mlp_matched": "8->2->8->3 Tanh, 69 parameters", "mlp_full": "8->8->3 Tanh, 99 parameters",
                   "linear": "8->3, 27 parameters", "full_helix_ridge": "Ridge on 432 helix features"},
        "selection": {"checkpoint": "best validation macro-F1 per seed; tie earliest",
                      "primary_gate": "Q3 mean exceeds matched MLP and Q3 wins at least 2/3 seeds",
                      "summary": summary, "full_helix_ridge_validation": metric_pack(yval, ridge_pred)},
        "runs": runs,
        "resources": {"wall_s": perf_counter() - wall0, "cpu_s": process_time() - cpu0,
                      "peak_rss_bytes": peak_rss_bytes(), "analytic_statevector": True},
        "limitations": ["feature selection uses labels from development train only", "selected channels may overfit this benchmark",
                        "no fresh test confirmation", "no finite shots/QPU/archive/rate-distortion", "not a quantum advantage claim"]
    }
    result["predictions_sha256"] = sha256(OUT / "validation_predictions_selected_models.npz")
    (OUT / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"status": result["status"], "selection": summary,
                      "selected_channels": channels.tolist(), "full_helix_ridge": result["selection"]["full_helix_ridge_validation"],
                      "resources": result["resources"], "result": str(OUT / "result.json")}, indent=2))

if __name__ == "__main__":
    run()
