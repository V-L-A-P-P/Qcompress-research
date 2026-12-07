import hashlib, json, math, platform, resource, sys, time
from pathlib import Path
import numpy as np
import pennylane as qml
import torch
import run, train

D=Path(__file__).resolve().parent;SOURCE_SEEDS=(8701,8702,8703,8704);OPT_SEEDS=(911,923,927);STEPS=500
def main():
    start=time.perf_counter();torch.set_num_threads(1);parameters=[];unitaries=[]
    for j,kind in enumerate(run.NAMES):
        layers=2 if j<2 else 3;t=np.random.default_rng(SOURCE_SEEDS[j]).uniform(0,2*math.pi,(layers,4,2));U=qml.matrix(run.source,wire_order=range(4))(t,kind)
        assert np.max(abs(U.conj().T@U-np.eye(16)))<1e-10;parameters.append(t);unitaries.append(U)
    bases=np.stack([U[:,[0,8]] for U in unitaries]);rank=int(np.linalg.matrix_rank(np.column_stack([bases[j] for j in range(4)]),tol=1e-10));assert rank==8
    source_path=D/'source_matrices_x3.npz'
    with source_path.open('xb') as f:np.savez_compressed(f,bases=bases,unitaries=np.stack(unitaries),seeds=np.array(SOURCE_SEEDS),mechanisms=np.array(run.NAMES))
    train_states=np.stack([train.samples(bases[j],32,8811+j) for j in range(4)]);val_states=np.stack([train.samples(bases[j],128,8821+j) for j in range(4)])
    q0=train.circuit_for(run.NAMES[0]);probe=torch.nn.Parameter(torch.tensor(np.random.default_rng(7900).normal(0,.1,(2,4,2)),dtype=torch.float64));phi=q0(torch.tensor(train_states[0,:2],dtype=torch.complex128),probe).reshape(-1,2,8)
    loss=1-phi[:,:,0].abs().square().sum(dim=1).mean();loss.backward();gradient=float(probe.grad.norm());delta=abs(float(1-loss.detach())-float(train.trash_score(train_states[0,:2],train.matrix_for(run.NAMES[0],probe.detach().numpy())).mean()))
    assert np.isfinite(gradient) and gradient>0 and delta<1e-10
    model_dir=D/'models_x3';model_dir.mkdir(exist_ok=False);runs=[];selected=[]
    for j,kind in enumerate(run.NAMES):
        qnode=train.circuit_for(kind);data=torch.tensor(train_states[j],dtype=torch.complex128);family=[]
        for seed in OPT_SEEDS:
            initial=np.random.default_rng(seed+100*j).normal(0,.1,(2 if j<2 else 3,4,2));weights=torch.nn.Parameter(torch.tensor(initial,dtype=torch.float64));opt=torch.optim.Adam([weights],lr=.05);curve=[];t=time.perf_counter()
            for step in range(STEPS):
                opt.zero_grad(set_to_none=True);encoded=qnode(data,weights).reshape(-1,2,8);objective=1-encoded[:,:,0].abs().square().sum(dim=1).mean();objective.backward();opt.step()
                if step in (0,49,99,199,299,399,499):curve.append([step,float(objective.detach())])
            angles=weights.detach().numpy();path=model_dir/f'{kind}_seed{seed}.npy';np.save(path,angles,allow_pickle=False);encoder=train.matrix_for(kind,angles)
            fit=dict(family=kind,seed=seed,train_wall_s=time.perf_counter()-t,validation_trash_score=float(train.trash_score(val_states[j],encoder).mean()),train_curve=curve,parameter_count=int(angles.size),npy_bytes=path.stat().st_size,model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            runs.append(fit);family.append((fit,encoder))
        chosen=max(family,key=lambda x:x[0]['validation_trash_score']);selected.append(dict(family=kind,seed=chosen[0]['seed'],validation_trash_score=chosen[0]['validation_trash_score'],encoder=chosen[1]))
    test_states=np.stack([train.samples(bases[j],512,8831+j) for j in range(4)])
    state_path=D/'states_x3.npz';np.savez_compressed(state_path,train=train_states,validation=val_states,test=test_states)
    wrong=np.array([[train.reconstruction(test_states[j],selected[k]['encoder']).mean() for k in range(4)] for j in range(4)])
    confusion,pgm_checks=run.gram_pgm(bases,3);calibrated=np.sum(confusion*wrong,axis=1)
    rho=sum(V@V.conj().T/2 for V in bases)/4;e=np.linalg.eigvalsh(rho);blind_upper=float(e[-2:].sum());blind_three=float(e[-8:].sum())
    gates=dict(correct_family=bool(np.min(np.diag(wrong))>=.95),calibrated_worst=bool(np.min(calibrated)>=.95),vs_blind=bool(np.mean(calibrated)-blind_upper>=.20),vs_classical=bool(np.mean(calibrated)-2/3>=.20))
    result=dict(source_seeds=SOURCE_SEEDS,source_parameter_sha256=[hashlib.sha256(t.tobytes()).hexdigest() for t in parameters],union_rank=rank,preflight=dict(gradient_norm=gradient,qnode_matrix_delta=delta),runs=runs,selected=[{k:v for k,v in s.items() if k!='encoder'} for s in selected],test_reconstruction_matrix=wrong.tolist(),pgm_m3_confusion=confusion.tolist(),pgm_checks=pgm_checks,calibrated_m3_fidelity_by_family=calibrated.tolist(),calibrated_m3_mean=float(calibrated.mean()),calibrated_m3_worst=float(calibrated.min()),blind_one_qubit_qae_projector_bound=blind_upper,blind_three_qubit_span_probability=blind_three,classical_one_copy_haar_bound=2/3,gates=gates,selected_model_parameter_count=sum(next(r['parameter_count'] for r in runs if r['family']==s['family'] and r['seed']==s['seed']) for s in selected),selected_model_npy_bytes=sum(next(r['npy_bytes'] for r in runs if r['family']==s['family'] and r['seed']==s['seed']) for s in selected),source_npz_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),states_npz_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(),wall_s=time.perf_counter()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,pennylane=qml.__version__,freeze_sha256=hashlib.sha256((D/'CONFIRM_FREEZE.md').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (D/'confirm_result.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(correct=np.diag(wrong).tolist(),calibrated_mean=result['calibrated_m3_mean'],calibrated_worst=result['calibrated_m3_worst'],blind_upper=blind_upper,gates=gates,wall_s=result['wall_s']),indent=2))
if __name__=='__main__':main()
