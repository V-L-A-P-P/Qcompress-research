from pathlib import Path
from time import perf_counter, process_time
import json, sys
import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from fi2010_helix_confirm_cf8 import TRAIN8, read_cf8_member
from fi2010_helix_predict import ARCHIVE, ARCHIVE_SHA, balanced_indices, metric_pack, sha256
from fi_q3_direct_phase import mutual_information_discrete
from fi_q5_zz_readout import BATCH, FAMILIES, SEED, SEEDS, STEPS, macro_f1, peak_rss_bytes, train_one

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_fi_q6"
C_VALUES = (0.5, 0.25, 1.0, 2.0)
MI_SEED, VAL_SEED, BATCH_SEED = 20261237, 20261236, SEED + 100

def phase_map_c(x, iqr, c):
    angle = 2 * np.pi * x / (c * iqr)
    return np.concatenate((np.sin(angle), np.cos(angle)), axis=1).astype(np.float32, copy=False)

def helix_map_c(x, iqr, c):
    angle = 2 * np.pi * x / (c * iqr)
    return np.concatenate((x, np.sin(angle), np.cos(angle)), axis=1).astype(np.float32, copy=False)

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
    mi_ids = np.sort(np.random.default_rng(MI_SEED).choice(fit_end, size=min(50000, fit_end), replace=False))
    train_ids = balanced_indices(y[:fit_end], 3000, SEED)
    val_ids = np.sort(np.random.default_rng(VAL_SEED).choice(np.arange(split, n), size=min(12000, n - split), replace=False))
    baseline = json.loads((ROOT / "results_fi_q5" / "result.json").read_text())["selection"]["summary"]
    period_results, saved_weights = [], {}
    progress = {"status": "running", "completed_scales": [], "expected_scales": list(C_VALUES), "CF9_opened": False}
    (OUT / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
    for c in C_VALUES:
        period_wall = perf_counter()
        mi_phase = phase_map_c(x[mi_ids], iqr, c)
        mi = mutual_information_discrete(mi_phase, y[mi_ids], bins=16)
        channels = np.argsort(-(mi[:144] + mi[144:]), kind="stable")[:4]
        selected_cols = np.concatenate((channels, channels + 144))
        phase_mu, phase_sd = mi_phase[:, selected_cols].mean(axis=0), mi_phase[:, selected_cols].std(axis=0)
        phase_sd[phase_sd < 1e-8] = 1.0
        def selected_angles(ids):
            p = phase_map_c(x[ids], iqr, c)[:, selected_cols]
            return (np.pi * np.tanh(((p - phase_mu) / phase_sd) / 2.0)).astype(np.float64)
        atrain, aval = selected_angles(train_ids), selected_angles(val_ids)
        hmi = helix_map_c(x[mi_ids], iqr, c)
        hscale = StandardScaler().fit(hmi)
        htrain = hscale.transform(helix_map_c(x[train_ids], iqr, c)).astype(np.float32)
        hval = hscale.transform(helix_map_c(x[val_ids], iqr, c)).astype(np.float32)
        rng = np.random.default_rng(BATCH_SEED)
        batches = {seed: rng.integers(0, len(train_ids), size=(STEPS, BATCH)) for seed in SEEDS}
        weights = {"validation_ids": val_ids, "validation_labels": y[val_ids]}
        runs = [train_one(family, seed, atrain, y[train_ids], aval, y[val_ids], batches[seed], weights)
                for family in FAMILIES for seed in SEEDS]
        ridge = RidgeClassifier(alpha=0.01, class_weight="balanced", solver="cholesky").fit(htrain, y[train_ids])
        ridge_pred = ridge.predict(hval); weights["pred_full_helix_ridge"] = ridge_pred
        summary = {}
        for family in FAMILIES:
            scores = [r["selected_checkpoint"]["macro_f1"] for r in runs if r["family"] == family]
            summary[family] = {"per_seed_macro_f1": scores, "mean_macro_f1": float(np.mean(scores))}
        d_mlp = np.asarray(summary["q3"]["per_seed_macro_f1"]) - np.asarray(summary["mlp_matched"]["per_seed_macro_f1"])
        d_q2 = np.asarray(summary["q3"]["per_seed_macro_f1"]) - np.asarray(summary["q2"]["per_seed_macro_f1"])
        gate = bool(d_mlp.mean() > 0 and d_q2.mean() > 0 and np.sum(d_mlp > 0) >= 2 and np.sum(d_q2 > 0) >= 2)
        summary.update({"q3_minus_matched_mlp_per_seed": d_mlp.tolist(), "q3_minus_q2_per_seed": d_q2.tolist(),
                        "q3_minus_matched_mlp_mean": float(d_mlp.mean()), "q3_minus_q2_mean": float(d_q2.mean()),
                        "q3_positive_seeds_vs_matched_mlp": int(np.sum(d_mlp > 0)),
                        "q3_positive_seeds_vs_q2": int(np.sum(d_q2 > 0)),
                        "q3_minus_full_mlp_mean": float((np.asarray(summary["q3"]["per_seed_macro_f1"]) - np.asarray(summary["mlp_full"]["per_seed_macro_f1"])).mean())})
        period = {"c": c, "period_definition": "T=c*IQR", "status": "candidate_gate_pass" if gate else "candidate_gate_fail",
                  "selected_channels_zero_based": channels.tolist(), "selected_phase_columns_zero_based": selected_cols.tolist(),
                  "MI_sample": len(mi_ids), "MI_bins": 16, "summary": summary,
                  "full_helix_ridge_validation": metric_pack(y[val_ids], ridge_pred), "runs": runs,
                  "wall_s": perf_counter() - period_wall}
        if c == 0.5:
            if channels.tolist() != [91, 98, 110, 120]:
                raise ValueError(f"c=.5 channel selection mismatch: {channels.tolist()}")
            for family in ("q2", "q3", "mlp_matched"):
                if not np.allclose(summary[family]["per_seed_macro_f1"], baseline[family]["per_seed_macro_f1"], rtol=0, atol=1e-10):
                    raise ValueError(f"c=.5 failed FI-Q5 reproducibility for {family}")
            period["q5_reproduction_check"] = "passed for channel selection and Q2/Q3/matched-MLP seed scores (atol=1e-10)"
        else:
            period["q5_reproduction_check"] = None
        period_results.append(period)
        for key, value in weights.items():
            saved_weights[f"c{c:g}_{key}"] = value
        np.savez_compressed(OUT / f"predictions_c{c:g}.npz", **weights)
        progress["completed_scales"].append(c)
        progress["last_scale_status"] = period["status"]
        (OUT / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
        print(json.dumps({"c": c, "status": period["status"], "q2": summary["q2"]["mean_macro_f1"],
                          "q3": summary["q3"]["mean_macro_f1"], "mlp": summary["mlp_matched"]["mean_macro_f1"],
                          "q3_minus_q2": summary["q3_minus_q2_mean"], "wall_s": period["wall_s"]}), flush=True)
    candidates = [p for p in period_results if p["status"] == "candidate_gate_pass"]
    selected = sorted(candidates, key=lambda p: (-p["summary"]["q3_minus_q2_mean"], p["c"]))[0]["c"] if candidates else None
    result = {"experiment": "FI-Q6 E18 direct-phase period scale screen", "status": "development_candidate_found" if selected is not None else "development_gate_fail",
              "scope": "CF8 train internal validation only; CF8 test/CF9 excluded; classifier not compressor",
              "archive_sha256": ARCHIVE_SHA, "freeze_sha256": sha256(ROOT / "FI_Q6_FREEZE.md"),
              "script_sha256": sha256(Path(__file__)), "scales_in_execution_order": list(C_VALUES),
              "data": {"train_events": int(n), "fit_events": int(fit_end), "purged_events": 100,
                       "train_sample_events": int(len(train_ids)), "validation_sample_events": int(len(val_ids)),
                       "validation_seed": VAL_SEED, "MI_seed": MI_SEED, "channel_selection": "train-only per scale"},
              "training": {"seeds": list(SEEDS), "lr": 0.003, "batch_size": BATCH, "updates": STEPS,
                           "checkpoint_interval": 50, "train_cap_per_class": 3000, "optimizer": "Adam"},
              "candidate_selection": {"gate": "Q3 > Q2 and matched MLP in mean and >=2/3 seeds each",
                                      "rule": "among passing c, maximize mean Q3-Q2; ties choose smaller c",
                                      "selected_candidate_c": selected},
              "period_results": period_results,
              "resources": {"wall_s": perf_counter() - wall0, "cpu_s": process_time() - cpu0,
                            "peak_rss_bytes": peak_rss_bytes(), "analytic_statevector": True},
              "limitations": ["checkpoint-selected validation; no inferential CI", "CF9 remains sealed",
                              "no finite shots/QPU", "no archive/rate-distortion", "no general quantum advantage claim"]}
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    progress["status"] = result["status"]; progress["selected_candidate_c"] = selected
    (OUT / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "selected_candidate_c": selected,
                      "resources": result["resources"], "result": str(OUT / "result.json")}, indent=2), flush=True)

if __name__ == "__main__":
    run()
