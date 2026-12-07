import argparse, hashlib, json, platform, resource, shutil, sys, time
from pathlib import Path
import numpy as np
import pennylane as qml
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / 'results_h5'
N, DIM, K, LABELS = 4, 16, 1, 4
SOURCE_SEEDS = (3101, 3102, 3103, 3104)
TRAIN_SEEDS = (4101, 4102, 4103, 4104)
TEST_SEEDS = (5101, 5102, 5103, 5104)
OPT_SEEDS = (211, 223, 227, 229, 233)
TRAIN_PER_LABEL, TEST_PER_LABEL, STEPS = 32, 1024, 300
LEARNING_RATE, CLASSICAL_BOUND = 0.05, 2 / 3
MODELS_FROM = None


def ring(reverse=False):
    pairs = [(i, (i + 1) % N) for i in range(N)]
    for a, b in (pairs[::-1] if reverse else pairs):
        qml.CNOT(wires=[a, b])


def source_circuit(theta):
    for q in range(N):
        qml.RY(theta[0, q, 0], wires=q); qml.RZ(theta[0, q, 1], wires=q)
    ring()
    for q in range(N):
        qml.RY(theta[1, q, 0], wires=q); qml.RZ(theta[1, q, 1], wires=q)


def qae_ansatz(theta):
    depth = theta.shape[0]
    for layer in range(depth):
        for q in range(N):
            qml.RZ(theta[layer, q, 1], wires=q); qml.RY(theta[layer, q, 0], wires=q)
        if layer + 1 < depth:
            ring(reverse=True)


def make_sources():
    params, unitaries = [], []
    for seed in SOURCE_SEEDS:
        t = np.random.default_rng(seed).uniform(0, 2 * np.pi, size=(2, N, 2))
        v = qml.matrix(source_circuit, wire_order=range(N))(t)
        params.append(t); unitaries.append(v)
    return np.asarray(params), np.asarray(unitaries)


def sample_states(unitary, count, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(count, 2)) + 1j * rng.normal(size=(count, 2))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    embedded = np.zeros((count, DIM), dtype=np.complex128)
    embedded[:, 0], embedded[:, 8] = a[:, 0], a[:, 1]
    return embedded @ unitary.T


def get_data():
    source_params, unitaries = make_sources()
    train = np.stack([sample_states(unitaries[j], TRAIN_PER_LABEL, TRAIN_SEEDS[j]) for j in range(LABELS)])
    test = np.stack([sample_states(unitaries[j], TEST_PER_LABEL, TEST_SEEDS[j]) for j in range(LABELS)])
    return source_params, unitaries, train, test


def qnode_for(depth):
    dev = qml.device('default.qubit', wires=N)

    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circuit(states, theta):
        qml.StatePrep(states, wires=range(N), normalize=False)
        qae_ansatz(theta)
        return qml.state()

    return circuit


def evaluate(theta, states):
    matrix = qml.matrix(qae_ansatz, wire_order=range(N))(theta)
    encoded = states @ matrix.T
    blocks = encoded.reshape(-1, 2, DIM // 2)
    latent = blocks @ blocks.conj().transpose(0, 2, 1)
    v = blocks[:, :, 0]
    return np.einsum("ni,nij,nj->n", v.conj(), latent, v).real


def source_contract(unitaries, train, test):
    basis = np.column_stack([unitaries[j][:, col] for j in range(LABELS) for col in (0, 8)])
    rank = int(np.linalg.matrix_rank(basis, tol=1e-10))
    unitary_error = float(max(np.max(np.abs(v.conj().T @ v - np.eye(DIM))) for v in unitaries))
    train_norm_error = float(np.max(np.abs(np.linalg.norm(train, axis=2) - 1)))
    test_norm_error = float(np.max(np.abs(np.linalg.norm(test, axis=2) - 1)))
    if rank != 2 * LABELS or unitary_error > 1e-10 or max(train_norm_error, test_norm_error) > 1e-12:
        raise RuntimeError(f'source contract failed: rank={rank}, unitary={unitary_error}, norms={train_norm_error}/{test_norm_error}')
    return {'union_support_rank': rank, 'expected_union_support_rank': 2 * LABELS, 'max_unitary_error': unitary_error, 'max_train_state_norm_error': train_norm_error, 'max_test_state_norm_error': test_norm_error}


def preflight():
    params, unitaries = make_sources()
    train = np.stack([sample_states(unitaries[j], 2, 7001 + j) for j in range(LABELS)])
    contract = source_contract(unitaries, train, train)
    circuit = qnode_for(2)
    theta_np = np.random.default_rng(701).normal(0, 0.1, size=(2, N, 2))
    theta = torch.nn.Parameter(torch.tensor(theta_np, dtype=torch.float64))
    states = torch.tensor(train[0], dtype=torch.complex128)
    loss = 1 - circuit(states, theta).reshape(-1, 2, DIM // 2)[:, :, 0].abs().square().sum(dim=1).mean()
    loss.backward()
    grad_norm = float(theta.grad.norm())
    qnode_f = 1 - float(loss.detach())
    matrix = qml.matrix(qae_ansatz, wire_order=range(N))(theta.detach().numpy())
    matrix_f = float(np.square(np.abs((train[0] @ matrix.T).reshape(-1, 2, 8)[:, :, 0])).sum(axis=1).mean())
    if not np.isfinite(grad_norm) or grad_norm == 0 or abs(qnode_f - matrix_f) > 1e-10:
        raise RuntimeError(f'preflight failed: grad={grad_norm}, qnode/matrix delta={abs(qnode_f - matrix_f)}')
    record = {'experiment': 'QD-H5-preflight', 'freeze_sha256': hashlib.sha256((HERE / 'QD_H5_FREEZE.md').read_bytes()).hexdigest(), 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'source_contract': contract, 'gradient_norm': grad_norm, 'qnode_vs_matrix_trash_score_delta': abs(qnode_f - matrix_f), 'source_params_sha256': hashlib.sha256(params.tobytes()).hexdigest()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


def fit(train_states, depth, seed, tag):
    if MODELS_FROM is not None:
        source = MODELS_FROM / tag
        path = OUT / tag
        path.mkdir(parents=True, exist_ok=False)
        for name in ('theta.npy', 'history.json'): shutil.copy2(source / name, path / name)
        meta = json.loads((MODELS_FROM / 'result.json').read_text())['runs'][tag].copy()
        if hashlib.sha256((path / 'theta.npy').read_bytes()).hexdigest() != meta['theta_sha256']:
            raise ValueError(f'model hash mismatch: {tag}')
        return np.load(path / 'theta.npy', allow_pickle=False), meta
    circuit = qnode_for(depth)
    theta = torch.nn.Parameter(torch.tensor(np.random.default_rng(seed).normal(0, 0.1, size=(depth, N, 2)), dtype=torch.float64))
    optimizer = torch.optim.Adam([theta], lr=LEARNING_RATE)
    train_t = torch.tensor(train_states, dtype=torch.complex128)
    history, start = [], time.perf_counter()
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        phi = circuit(train_t, theta).reshape(-1, 2, DIM // 2)
        loss = 1 - phi[:, :, 0].abs().square().sum(dim=1).mean()
        loss.backward(); optimizer.step()
        history.append(float(loss.detach()))
    wall = time.perf_counter() - start
    theta_np = theta.detach().numpy()
    path = OUT / tag; path.mkdir(parents=True, exist_ok=False)
    np.save(path / 'theta.npy', theta_np, allow_pickle=False)
    (path / 'history.json').write_text(json.dumps(history) + '\n')
    return theta_np, {'tag': tag, 'depth': depth, 'parameter_count': int(theta_np.size), 'final_train_loss': history[-1], 'train_wall_s': wall, 'theta_sha256': hashlib.sha256((path / 'theta.npy').read_bytes()).hexdigest(), 'npy_bytes': (path / 'theta.npy').stat().st_size}


def bootstrap_mean(values, seed, alpha=0.05, reps=5000):
    rng = np.random.default_rng(seed); s, n = values.shape; out = np.empty(reps)
    for b in range(reps):
        selected = rng.integers(s, size=s)
        out[b] = np.mean([values[i, rng.integers(n, size=n)].mean() for i in selected])
    return {'mean': float(values.mean()), 'ci95': [float(x) for x in np.quantile(out, [0.025, 0.975])], 'lower_one_sided': float(np.quantile(out, alpha))}


def bootstrap_paired_difference(a, b, seed, alpha=0.05, reps=5000):
    rng = np.random.default_rng(seed); s, families, n = a.shape; out = np.empty(reps)
    for r in range(reps):
        selected = rng.integers(s, size=s); seed_diffs = []
        for i in selected:
            family_diffs = []
            for j in range(families):
                ix = rng.integers(n, size=n)
                family_diffs.append((a[i, j, ix] - b[i, j, ix]).mean())
            seed_diffs.append(np.mean(family_diffs))
        out[r] = np.mean(seed_diffs)
    return {'mean_difference': float((a - b).mean()), 'ci95': [float(x) for x in np.quantile(out, [0.025, 0.975])], 'lower_one_sided': float(np.quantile(out, alpha))}


def main():
    global MODELS_FROM
    parser = argparse.ArgumentParser(); parser.add_argument('--preflight', action='store_true'); parser.add_argument('--models-from', type=Path); args = parser.parse_args()
    MODELS_FROM = args.models_from
    if args.preflight:
        preflight(); return
    if (OUT / 'result.json').exists():
        raise RuntimeError(f'{OUT / "result.json"} already exists; preserve prior run and use a new attempt directory')
    start_all = time.perf_counter(); source_params, unitaries, train, test = get_data()
    contract = source_contract(unitaries, train, test)
    OUT.mkdir(parents=True, exist_ok=True)
    data_hash = hashlib.sha256(source_params.tobytes() + train.tobytes() + test.tobytes()).hexdigest()
    np.savez_compressed(OUT / 'data.npz', source_params=source_params, source_unitaries=unitaries, train=train, test=test, source_seeds=SOURCE_SEEDS, train_seeds=TRAIN_SEEDS, test_seeds=TEST_SEEDS)
    frozen_hash = hashlib.sha256((HERE / 'QD_H5_FREEZE.md').read_bytes()).hexdigest()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = {'experiment': 'QD-H5', 'metric': 'reconstruction fidelity after trace-reset-inverse', 'models_from': str(MODELS_FROM) if MODELS_FROM else None, 'freeze_sha256': frozen_hash, 'script_sha256': script_hash, 'data_sha256': data_hash, 'source_contract': contract, 'seeds': {'source': SOURCE_SEEDS, 'train': TRAIN_SEEDS, 'test': TEST_SEEDS, 'optimizer': OPT_SEEDS}, 'design': {'n': N, 'k': K, 'labels': LABELS, 'label_bits': 2, 'train_per_label': TRAIN_PER_LABEL, 'test_per_label': TEST_PER_LABEL, 'steps': STEPS, 'learning_rate': LEARNING_RATE, 'classical_bound': CLASSICAL_BOUND}, 'runs': {}, 'train_state_circuit_examples_per_arm_seed': 4 * TRAIN_PER_LABEL * STEPS, 'train_qnode_steps_total': len(OPT_SEEDS) * STEPS * (LABELS + 2)}
    conditional = np.empty((len(OPT_SEEDS), LABELS, TEST_PER_LABEL)); global_d2 = np.empty_like(conditional); global_d8 = np.empty_like(conditional)
    all_train = train.reshape(-1, DIM)
    for si, seed in enumerate(OPT_SEEDS):
        for j in range(LABELS):
            tag = f'conditional_seed{seed}_label{j}'
            theta, meta = fit(train[j], 2, seed, tag)
            conditional[si, j] = evaluate(theta, test[j])
            np.save(OUT / tag / 'test_fidelity.npy', conditional[si, j], allow_pickle=False)
            meta['test_mean'] = float(conditional[si, j].mean()); meta['test_q10'] = float(np.quantile(conditional[si, j], .1)); result['runs'][tag] = meta
        for depth, array in ((2, global_d2), (8, global_d8)):
            tag = f'global_d{depth}_seed{seed}'
            theta, meta = fit(all_train, depth, seed, tag)
            for j in range(LABELS): array[si, j] = evaluate(theta, test[j])
            np.save(OUT / tag / 'test_fidelity_by_label.npy', array[si], allow_pickle=False)
            meta['test_mean'] = float(array[si].mean()); meta['test_q10'] = float(np.quantile(array[si], .1)); meta['test_label_means'] = [float(v.mean()) for v in array[si]]; result['runs'][tag] = meta
        print(f'seed={seed} conditional={conditional[si].mean():.6f} global_d2={global_d2[si].mean():.6f} global_d8={global_d8[si].mean():.6f}', flush=True)
    per_family = {}
    gate_alpha = 0.05 / LABELS
    for j in range(LABELS):
        c = bootstrap_mean(conditional[:, j, :], 19091 + j, alpha=gate_alpha)
        g2 = bootstrap_mean(global_d2[:, j, :], 19101 + j)
        g8 = bootstrap_mean(global_d8[:, j, :], 19111 + j)
        per_family[str(j)] = {'conditional': c, 'global_d2': g2, 'global_d8': g8, 'conditional_q10': float(np.quantile(conditional[:, j, :], .1)), 'conditional_lower_margin_over_classical': c['lower_one_sided'] - CLASSICAL_BOUND}
    diff_d2 = bootstrap_paired_difference(conditional, global_d2, 19201)
    diff_d8 = bootstrap_paired_difference(conditional, global_d8, 19202)
    result['summary'] = {'conditional_mean': float(conditional.mean()), 'global_d2_mean': float(global_d2.mean()), 'global_d8_mean': float(global_d8.mean()), 'per_family': per_family, 'conditional_minus_global_d2': diff_d2, 'conditional_minus_global_d8': diff_d8, 'primary_familywise_gate_alpha_per_family': gate_alpha, 'primary_gate_pass': bool(all(v['conditional']['lower_one_sided'] > CLASSICAL_BOUND + .05 for v in per_family.values())), 'label_utility_gate_pass': bool(diff_d8['lower_one_sided'] > .05), 'classical_bound_margin': .05}
    bank_bytes = {}
    for seed in OPT_SEEDS:
        bank_bytes[str(seed)] = {'conditional_bank_theta_npy_bytes': sum((OUT / f'conditional_seed{seed}_label{j}' / 'theta.npy').stat().st_size for j in range(LABELS)), 'conditional_bank_float64_payload_bytes': LABELS * 16 * 8, 'conditional_bank_parameter_count': LABELS * 16, 'global_d8_theta_npy_bytes': (OUT / f'global_d8_seed{seed}' / 'theta.npy').stat().st_size, 'global_d8_float64_payload_bytes': 64 * 8, 'global_d8_parameter_count': 64, 'global_d2_theta_npy_bytes': (OUT / f'global_d2_seed{seed}' / 'theta.npy').stat().st_size, 'global_d2_float64_payload_bytes': 16 * 8, 'global_d2_parameter_count': 16}
    result['model_storage'] = {'by_optimizer_seed': bank_bytes, 'scope': 'theta arrays only; excludes shared circuit implementation, runtime, training data, and any finite-rate archive'}
    result['evaluation_state_circuit_examples'] = int(len(OPT_SEEDS) * LABELS * TEST_PER_LABEL * 3)
    result['wall_s'] = time.perf_counter() - start_all
    result['peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == 'darwin' else 1024)
    result['environment'] = {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__, 'pennylane': qml.__version__, 'platform': platform.platform()}
    np.savez_compressed(OUT / 'fidelities.npz', conditional=conditional, global_d2=global_d2, global_d8=global_d8)
    (OUT / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['summary'], indent=2)); print(json.dumps({'wall_s': result['wall_s'], 'peak_rss_bytes': result['peak_rss_bytes'], 'evaluation_state_circuit_examples': result['evaluation_state_circuit_examples']}))


if __name__ == '__main__':
    main()
