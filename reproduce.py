import argparse, hashlib, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FI = Path('experiments/clock_finance')
QRAC = Path('experiments/classical_qrac_etth2')
H5 = Path('experiments/qd_label_rate')
QD = Path('experiments/qd_cross_mechanism')
X22 = Path('experiments/qd_family_matched')
ARCHIVE = Path('data/external/fi2010/BenchmarkDatasets.zip')
ARCHIVE_SHA = 'cea93692a270724fa91e8f124da641db727d757e5e0f0bb85067709e9932f664'
FI_CODE = ['fi2010_helix_predict.py', 'fi2010_helix_confirm_cf8.py', 'fi_q3_direct_phase.py', 'fi_q5_zz_readout.py', 'fi_q6_period_scale.py', 'fi_q6_confirm_cf9.py']
FI_DOCS = ['FI2010_HELIX_CONFIRM_CF8_FREEZE.md', 'FI_Q6_FREEZE.md', 'FI_Q6_CONFIRM_CF9_FREEZE.md', 'FI_Q6_CONFIRM_CF9_AMENDMENT_1.md']
QD_CODE = ['run.py', 'train.py', 'end_to_end.py']
QD_INPUTS = ['source_matrices_x3.npz', 'confirm_result.json', 'opt_projective_noise_result.json']
EXPERIMENTS = ('qrac', 'h5', 'x3', 'x22', 'fi_m1c', 'fi_q6')

def copy(root, out, paths):
    for path in paths:
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / path, target)

def check_archive():
    path = ROOT / ARCHIVE
    expected = ARCHIVE_SHA
    if not path.is_file():
        path = path.with_name("fi2010_subset.zip")
        expected = "a17d68de9a14879bce75db16c54d7abbcf92328492770aab0b886d83e30afabb"
    if not path.is_file():
        raise FileNotFoundError(f'FI-2010 archive missing: {path}\nSee README.md')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != expected:
        raise ValueError(f'FI-2010 SHA-256 mismatch: {digest}')
    return path

def stage(name, out):
    if out.exists():
        raise FileExistsError(f'run directory already exists: {out}')
    out.mkdir(parents=True)
    if name.startswith('fi_'):
        copy(ROOT, out, [FI / f for f in FI_CODE + FI_DOCS])
        if name == 'fi_q6':
            copy(ROOT, out, [FI / 'results_fi_q6/result.json', FI / 'results_fi_q6/predictions_c0.25.npz'])
        source = check_archive()
        path = out / source.relative_to(ROOT)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(source)
    elif name == 'qrac':
        copy(ROOT, out, [QRAC / 'run.py', QRAC / 'CRA_R2_FREEZE.md', Path('data/raw/d10_etth1/ETTh2.csv')])
    elif name == 'h5':
        copy(ROOT, out, [H5 / 'qd_h5.py', H5 / 'QD_H5_FREEZE.md'])
    elif name == 'x3':
        copy(ROOT, out, [QD / f for f in QD_CODE[:2] + ['confirm.py', 'opt_projective.py', 'opt_projective_noise.py', 'CONFIRM_FREEZE.md', 'OPT_PROJECTIVE_FREEZE.md', 'OPT_PROJECTIVE_NOISE_FREEZE.md']])
    elif name == 'x22':
        copy(ROOT, out, [QD / f for f in QD_CODE + QD_INPUTS] + [X22 / f for f in ('run_qd_x22.py', 'QD_X22_FREEZE.md', 'QD_X22_AMENDMENT_1.md')])
        copy(ROOT, out, [QD / 'models_x3' / f'{kind}_seed{seed}.npy' for kind in ('ring', 'star', 'brickwork', 'alternating_cz') for seed in (911, 923, 927)])

def run(name, out):
    stage(name, out)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    commands = {
        'fi_m1c': [[FI / 'fi2010_helix_confirm_cf8.py']],
        'fi_q6': [[FI / 'fi_q6_confirm_cf9.py']],
        'qrac': [[QRAC / 'run.py', '--stage', 'dev'], [QRAC / 'run.py', '--stage', 'test']],
        'h5': [[H5 / 'qd_h5.py']],
        'x3': [[QD / 'confirm.py'], [QD / 'opt_projective.py'], [QD / 'opt_projective_noise.py']],
        'x22': [[X22 / 'run_qd_x22.py']]
    }
    for args in commands[name]:
        print(f'{name}: {args[0]}', flush=True)
        subprocess.run([sys.executable, *map(str, args)], cwd=out, env=env, check=True)
    result_paths = {'fi_m1c': FI / 'results_helix_confirm_cf8/result.json', 'fi_q6': FI / 'results_fi_q6_confirm_cf9/result.json', 'qrac': QRAC / 'result.json', 'h5': H5 / 'results_h5/result.json', 'x3': QD / 'confirm_result.json', 'x22': X22 / 'results_x22/result.json'}
    result = out / result_paths[name]
    if not result.is_file():
        raise FileNotFoundError(result)
    print(f'{name}: {result}', flush=True)

def main():
    parser = argparse.ArgumentParser(description='Reproduce the article experiments')
    parser.add_argument('experiment', choices=(*EXPERIMENTS, 'all'))
    parser.add_argument('--out', type=Path, default=ROOT / 'runs')
    args = parser.parse_args()
    names = EXPERIMENTS if args.experiment == 'all' else (args.experiment,)
    if any(name.startswith('fi_') for name in names):
        check_archive()
    for name in names:
        run(name, args.out.resolve() / name)

if __name__ == '__main__':
    main()
