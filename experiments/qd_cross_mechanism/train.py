import hashlib, json, platform, resource, sys, time
from pathlib import Path
import numpy as np
import pennylane as qml
import torch
import run

D=Path(__file__).resolve().parent;SEEDS=(811,823,827);TRAIN=32;VAL=128;TEST=512;STEPS=500
def samples(basis,count,seed):
    g=np.random.default_rng(seed);a=g.normal(size=(count,2))+1j*g.normal(size=(count,2));a/=np.linalg.norm(a,axis=1,keepdims=True)
    return a@basis.T
def circuit_for(kind):
    dev=qml.device('default.qubit',wires=4)
    @qml.qnode(dev,interface='torch',diff_method='backprop')
    def circuit(states,theta):
        qml.StatePrep(states,wires=range(4),normalize=False);qml.adjoint(run.source)(theta,kind)
        return qml.state()
    return circuit
def matrix_for(kind,theta):return qml.matrix(lambda t:qml.adjoint(run.source)(t,kind),wire_order=range(4))(theta)
def trash_score(states,encoder):
    blocks=(states@encoder.T).reshape(-1,2,8)
    return np.sum(abs(blocks[:,:,0])**2,axis=1)
def reconstruction(states,encoder):
    blocks=(states@encoder.T).reshape(-1,2,8);latent=blocks@blocks.conj().transpose(0,2,1);v0=blocks[:,:,0]
    return np.einsum('ni,nij,nj->n',v0.conj(),latent,v0).real
def main():
    start=time.perf_counter();torch.set_num_threads(1);frozen=json.loads((D/'result.json').read_text())
    with np.load(D/'source_matrices.npz') as f:bases=f['bases']
    train=np.stack([samples(bases[j],TRAIN,7811+j) for j in range(4)]);validation=np.stack([samples(bases[j],VAL,7821+j) for j in range(4)])
    test_preflight=circuit_for(run.NAMES[0]);theta=torch.nn.Parameter(torch.tensor(np.random.default_rng(700).normal(0,.1,(2,4,2)),dtype=torch.float64));two=torch.tensor(train[0,:2],dtype=torch.complex128)
    state=test_preflight(two,theta).reshape(-1,2,8);loss=1-state[:,:,0].abs().square().sum(dim=1).mean();loss.backward()
    gradient=float(theta.grad.norm());matrix_delta=abs(float(1-loss.detach())-float(trash_score(train[0,:2],matrix_for(run.NAMES[0],theta.detach().numpy())).mean()))
    assert np.isfinite(gradient) and gradient>0 and matrix_delta<1e-10
    model_dir=D/'models';model_dir.mkdir(exist_ok=False);runs=[];selected=[]
    for j,kind in enumerate(run.NAMES):
        qnode=circuit_for(kind);train_t=torch.tensor(train[j],dtype=torch.complex128);family=[]
        for seed in SEEDS:
            initial=np.random.default_rng(seed+100*j).normal(0,.1,(2 if j<2 else 3,4,2));weights=torch.nn.Parameter(torch.tensor(initial,dtype=torch.float64));optimizer=torch.optim.Adam([weights],lr=.05);history=[];t=time.perf_counter()
            for step in range(STEPS):
                optimizer.zero_grad(set_to_none=True);encoded=qnode(train_t,weights).reshape(-1,2,8)
                objective=1-encoded[:,:,0].abs().square().sum(dim=1).mean();objective.backward();optimizer.step()
                if step in (0,49,99,199,299,399,499):history.append([step,float(objective.detach())])
            theta_np=weights.detach().numpy();path=model_dir/f'{kind}_seed{seed}.npy';np.save(path,theta_np,allow_pickle=False)
            encoder=matrix_for(kind,theta_np);val=float(trash_score(validation[j],encoder).mean());fit=dict(family=kind,seed=seed,train_wall_s=time.perf_counter()-t,validation_trash_score=val,train_curve=history,parameters=int(theta_np.size),npy_bytes=path.stat().st_size,model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            family.append((fit,encoder));runs.append(fit)
        chosen=max(family,key=lambda x:x[0]['validation_trash_score']);selected.append(dict(family=kind,seed=chosen[0]['seed'],validation_trash_score=chosen[0]['validation_trash_score'],encoder=chosen[1]))
    test=np.stack([samples(bases[j],TEST,7831+j) for j in range(4)]);np.savez_compressed(D/'states.npz',train=train,validation=validation,test=test)
    wrong=np.array([[reconstruction(test[j],selected[k]['encoder']).mean() for k in range(4)] for j in range(4)])
    correct=np.diag(wrong);trash=np.array([trash_score(test[j],selected[j]['encoder']).mean() for j in range(4)])
    calibrated=[]
    for r in frozen['rows']:
        C=np.array(r['confusion']);f=np.sum(C*wrong,axis=1)
        calibrated.append(dict(calibration_states=r['calibration_states'],expected_fidelity_by_family=f.tolist(),expected_fidelity_mean=float(f.mean()),worst_family=float(f.min()),pgm_label_success=r['equal_prior_success']))
    result=dict(preflight=dict(gradient_norm=gradient,qnode_matrix_delta=matrix_delta),runs=runs,selected=[{k:v for k,v in s.items() if k!='encoder'} for s in selected],test_correct_reconstruction_fidelity=correct.tolist(),test_correct_trash_score=trash.tolist(),test_wrong_code_reconstruction_matrix=wrong.tolist(),calibrated=calibrated,gate=dict(each_family_correct_above_095=bool(np.min(correct)>=.95),m3_mean_above_095=bool(calibrated[2]['expected_fidelity_mean']>=.95)),selected_parameter_count=sum(next(r['parameters'] for r in runs if r['family']==s['family'] and r['seed']==s['seed']) for s in selected),selected_model_npy_bytes=sum(next(r['npy_bytes'] for r in runs if r['family']==s['family'] and r['seed']==s['seed']) for s in selected),state_npz_sha256=hashlib.sha256((D/'states.npz').read_bytes()).hexdigest(),wall_s=time.perf_counter()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,pennylane=qml.__version__,freeze_sha256=hashlib.sha256((D/'TRAIN_FREEZE.md').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),x0_result_sha256=hashlib.sha256((D/'result.json').read_bytes()).hexdigest())
    with (D/'train_result.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(selected=result['selected'],test_fidelity=result['test_correct_reconstruction_fidelity'],m3=result['calibrated'][2],gate=result['gate'],wall_s=result['wall_s']),indent=2))
if __name__=='__main__':main()
