from pathlib import Path
from time import perf_counter, process_time
import json, resource, sys
import numpy as np
import pennylane as qml
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from fi2010_helix_confirm_cf8 import TRAIN8, read_cf8_member
from fi2010_helix_predict import ARCHIVE, ARCHIVE_SHA, balanced_indices, metric_pack, sha256
from fi_q3_direct_phase import phase_map, feature_map, mutual_information_discrete

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_fi_q5"
NQ, DEPTH, NREAD, BATCH, STEPS = 8, 2, 16, 64, 600
SEEDS, SEED = (11, 29, 47), 20261235
FAMILIES = ("q2", "q3", "mlp_matched", "mlp_full", "linear")

def peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)

def make_deep_circuit(entangle):
    dev = qml.device("default.qubit", wires=NQ, shots=None)
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(alpha, theta):
        if alpha.ndim != 2 or alpha.shape[1] != NQ or theta.shape != (DEPTH, NQ, 5):
            raise ValueError("unexpected batched deep-VQC input shape")
        for j in range(NQ):
            qml.RY(alpha[:, j], wires=j)
        for layer in range(DEPTH):
            for j in range(NQ):
                qml.RX(theta[layer, j, 0], wires=j)
                qml.RY(theta[layer, j, 1], wires=j)
                qml.RZ(theta[layer, j, 2], wires=j)
            if entangle:
                for j in range(NQ):
                    qml.CNOT(wires=[j, (j + 1) % NQ])
            for j in range(NQ):
                qml.RX(theta[layer, j, 3], wires=j)
                qml.RY(theta[layer, j, 4], wires=j)
        observables = [qml.PauliZ(j) for j in range(NQ)]
        observables.extend(qml.PauliZ(j) @ qml.PauliZ((j + 1) % NQ) for j in range(NQ))
        return tuple(qml.expval(obs) for obs in observables)
    return circuit

def deep_output(circuit, alpha, theta):
    return torch.stack(circuit(alpha, theta), dim=1)

def q_predict(circuit, theta, head, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            xt = torch.as_tensor(x[i:i + 256], dtype=torch.float64)
            out.append(head(deep_output(circuit, xt, theta)).argmax(1).cpu().numpy() + 1)
    return np.concatenate(out)

def model_predict(model, x):
    with torch.no_grad():
        return model(torch.as_tensor(x, dtype=torch.float64)).argmax(1).cpu().numpy() + 1

def macro_f1(y, pred):
    return float(f1_score(y, pred, labels=[1, 2, 3], average="macro", zero_division=0))

def train_one(family, seed, xtrain, ytrain, xval, yval, batches, weights):
    torch.manual_seed(seed)
    if family in ("q2", "q3"):
        circuit = make_deep_circuit(family == "q3")
        theta = torch.nn.Parameter(torch.as_tensor(np.random.default_rng(seed).normal(0, 0.1, (DEPTH, NQ, 5)), dtype=torch.float64))
        head = torch.nn.Linear(NREAD, 3, dtype=torch.float64)
        params = [theta, *head.parameters()]
        forward = lambda xb: head(deep_output(circuit, xb, theta))
        predict = lambda xv: q_predict(circuit, theta, head, xv)
    elif family == "mlp_matched":
        model = torch.nn.Sequential(torch.nn.Linear(8, 3), torch.nn.Tanh(), torch.nn.Linear(3, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)).double()
        params = list(model.parameters()); forward = model; predict = lambda xv: model_predict(model, xv)
    elif family == "mlp_full":
        model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Tanh(), torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)).double()
        params = list(model.parameters()); forward = model; predict = lambda xv: model_predict(model, xv)
    else:
        model = torch.nn.Linear(8, 3).double()
        params = list(model.parameters()); forward = model; predict = lambda xv: model_predict(model, xv)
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
    raw = rows.T; del rows
    split, n = int(0.8 * len(y)), len(y); fit_end = split - 100
    if set(np.unique(y).tolist()) != {1, 2, 3}:
        raise ValueError("unexpected CF8 training labels")
    mu = raw[:fit_end].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = raw[:fit_end].std(axis=0, dtype=np.float64).astype(np.float32); sd[sd < 1e-8] = 1.0
    x = ((raw - mu) / sd).astype(np.float32, copy=False); del raw
    q25, q75 = np.quantile(x[:fit_end], [0.25, 0.75], axis=0)
    iqr = (q75 - q25).astype(np.float32); iqr[iqr < 1e-3] = 1e-3
    mi_ids = np.sort(np.random.default_rng(20261237).choice(fit_end, size=min(50000, fit_end), replace=False))
    mi_phase = phase_map(x[mi_ids], iqr)
    mi = mutual_information_discrete(mi_phase, y[mi_ids], bins=16)
    source_scores = mi[:144] + mi[144:]
    channels = np.argsort(-source_scores, kind="stable")[:4]
    if channels.tolist() != [91, 98, 110, 120]:
        raise ValueError(f"channel selection mismatch before metrics: {channels.tolist()}")
    selected_cols = np.concatenate((channels, channels + 144))
    phase_mu, phase_sd = mi_phase[:, selected_cols].mean(axis=0), mi_phase[:, selected_cols].std(axis=0)
    phase_sd[phase_sd < 1e-8] = 1.0
    train_ids = balanced_indices(y[:fit_end], 3000, SEED)
    val_ids = np.sort(np.random.default_rng(20261236).choice(np.arange(split, n), size=min(12000, n - split), replace=False))
    def selected_angles(ids):
        p = phase_map(x[ids], iqr)[:, selected_cols]
        return (np.pi * np.tanh(((p - phase_mu) / phase_sd) / 2.0)).astype(np.float64)
    atrain, aval = selected_angles(train_ids), selected_angles(val_ids)
    hmi = feature_map(x[mi_ids], iqr)
    hscale = StandardScaler().fit(hmi)
    htrain = hscale.transform(feature_map(x[train_ids], iqr)).astype(np.float32)
    hval = hscale.transform(feature_map(x[val_ids], iqr)).astype(np.float32)
    ytrain, yval = y[train_ids], y[val_ids]
    rng = np.random.default_rng(SEED + 100)
    batches = {seed: rng.integers(0, len(train_ids), size=(STEPS, BATCH)) for seed in SEEDS}
    weights = {"validation_ids": val_ids, "validation_labels": yval}
    runs = [train_one(family, seed, atrain, ytrain, aval, yval, batches[seed], weights)
            for family in FAMILIES for seed in SEEDS]
    ridge = RidgeClassifier(alpha=0.01, class_weight="balanced", solver="cholesky").fit(htrain, ytrain)
    ridge_pred = ridge.predict(hval); weights["pred_full_helix_ridge"] = ridge_pred
    summary = {}
    for family in FAMILIES:
        scores = [r["selected_checkpoint"]["macro_f1"] for r in runs if r["family"] == family]
        summary[family] = {"per_seed_macro_f1": scores, "mean_macro_f1": float(np.mean(scores))}
    d_mlp = np.asarray(summary["q3"]["per_seed_macro_f1"]) - np.asarray(summary["mlp_matched"]["per_seed_macro_f1"])
    d_q2 = np.asarray(summary["q3"]["per_seed_macro_f1"]) - np.asarray(summary["q2"]["per_seed_macro_f1"])
    summary["q3_minus_matched_mlp_per_seed"] = d_mlp.tolist()
    summary["q3_minus_q2_per_seed"] = d_q2.tolist()
    summary["q3_minus_matched_mlp_mean"] = float(d_mlp.mean())
    summary["q3_minus_q2_mean"] = float(d_q2.mean())
    summary["q3_positive_seeds_vs_matched_mlp"] = int(np.sum(d_mlp > 0))
    summary["q3_positive_seeds_vs_q2"] = int(np.sum(d_q2 > 0))
    summary["q3_minus_full_mlp_mean"] = float((np.asarray(summary["q3"]["per_seed_macro_f1"]) - np.asarray(summary["mlp_full"]["per_seed_macro_f1"])).mean())
    np.savez_compressed(OUT / "validation_predictions_selected_models.npz", **weights)
    result = {
        "experiment": "FI-Q5 two-layer phase VQC with local-Z and ring-ZZ readout",
        "status": "development_gate_pass" if summary["q3_minus_matched_mlp_mean"] > 0 and summary["q3_minus_q2_mean"] > 0 and summary["q3_positive_seeds_vs_matched_mlp"] >= 2 and summary["q3_positive_seeds_vs_q2"] >= 2 else "development_gate_fail",
        "scope": "CF8 train internal validation only; CF8 test/CF9 excluded; not compression",
        "archive_sha256": ARCHIVE_SHA, "freeze_sha256": sha256(ROOT / "FI_Q5_FREEZE.md"),
        "script_sha256": sha256(Path(__file__)),
        "data": {"train_events": int(n), "fit_events": int(fit_end), "purged_events": 100,
                 "train_sample_events": int(len(train_ids)), "validation_sample_events": int(len(val_ids)),
                 "selected_channels_zero_based": channels.tolist(), "selected_phase_columns_zero_based": selected_cols.tolist()},
        "representation": {"helix_c": 0.5, "MI_bins": 16, "MI_sample": len(mi_ids), "MI_seed": 20261237},
        "readout": {"observables": ["Z_j for j=0..7", "Z_j Z_(j+1 mod 8) for j=0..7"],
                    "commuting_common_basis": True, "outputs": NREAD},
        "models": {"q2": "8-qubit depth2, CNOT off, 131 parameters",
                   "q3": "8-qubit depth2, CNOT ring, 131 parameters",
                   "mlp_matched": "8->3->16->3 Tanh, 142 parameters",
                   "mlp_full": "8->8->16->3 Tanh, 267 parameters",
                   "linear": "8->3, 27 parameters", "full_helix_ridge": "Ridge on 432 features"},
        "training": {"seeds": list(SEEDS), "lr": 0.003, "batch_size": BATCH, "updates": STEPS,
                     "checkpoint_interval": 50, "train_cap_per_class": 3000,
                     "validation_seed": 20261236, "optimizer": "Adam"},
        "selection": {"per_seed_checkpoint": "best validation macro-F1; tie earliest",
                      "primary_gate": "Q3 > Q2 and matched MLP in mean and at least 2/3 seeds each",
                      "summary": summary, "full_helix_ridge_validation": metric_pack(yval, ridge_pred)},
        "runs": runs,
        "resources": {"wall_s": perf_counter() - wall0, "cpu_s": process_time() - cpu0,
                      "peak_rss_bytes": peak_rss_bytes(), "analytic_statevector": True},
        "limitations": ["validation checkpoint selection, no inferential CI", "CF9 remains sealed",
                        "no finite shots/QPU", "no archive/rate-distortion", "no broad quantum advantage claim"]
    }
    result["predictions_sha256"] = sha256(OUT / "validation_predictions_selected_models.npz")
    (OUT / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"status": result["status"], "selection": summary,
                      "full_helix_ridge": result["selection"]["full_helix_ridge_validation"],
                      "resources": result["resources"], "result": str(OUT / "result.json")}, indent=2))

if __name__ == "__main__":
    run()
