import hashlib, json, math, platform, time
from pathlib import Path
import numpy as np
import psutil
from scipy.optimize import minimize
from scipy.special import logsumexp

D=Path(__file__).resolve().parent;GRID=(3,5,8,12,16,24,32);N=100000
def probabilities(rho,angles):
    B=np.array([[1.+0j]])
    for q in range(4):
        theta,phi=angles[2*q:2*q+2];c=math.cos(theta/2);s=math.sin(theta/2);ry=np.array([[c,-s],[s,c]]);rz=np.diag([np.exp(-.5j*phi),np.exp(.5j*phi)]);B=np.kron(B,(rz@ry).conj().T)
    p=np.array([np.diag(B@r@B.conj().T).real for r in rho]);p=np.maximum(p,0);p/=p.sum(axis=1,keepdims=True)
    return p
def distances(p):return np.array([-math.log(max(float(np.sqrt(p[i]*p[j]).sum()),1e-300)) for i in range(4) for j in range(i+1,4)])
def main():
    t=time.perf_counter();source=D/'source_matrices_x3.npz';reference=D/'confirm_result.json'
    with np.load(source) as f:bases=f['bases']
    rho=np.array([v@v.conj().T/2 for v in bases]);wrong=np.array(json.loads(reference.read_text())['test_reconstruction_matrix']);runs=[];bounds=[(0,math.pi),(0,2*math.pi)]*4
    def objective(a):
        d=distances(probabilities(rho,a));return .02*logsumexp(-d/.02)
    for seed in range(14001,14013):
        g=np.random.default_rng(seed);initial=np.array([g.uniform(*b) for b in bounds]);res=minimize(objective,initial,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=250,ftol=1e-11));p=probabilities(rho,res.x);ds=distances(p)
        runs.append(dict(seed=seed,angles=res.x.tolist(),objective=float(res.fun),minimum_pair_distance=float(ds.min()),distances=ds.tolist(),iterations=int(res.nit),success=bool(res.success),message=str(res.message)))
    best=max(runs,key=lambda x:x['minimum_pair_distance']);p=probabilities(rho,best['angles']);by_m={m:[] for m in GRID}
    for j in range(4):
        rng=np.random.default_rng(14100+j);loglike=np.zeros((4,N))
        for step in range(1,max(GRID)+1):
            y=rng.choice(16,size=N,p=p[j]);loglike+=np.log(np.maximum(p[:,y],1e-300))
            if step in by_m:
                pred=loglike.argmax(axis=0);score=wrong[j,pred];by_m[step].append(dict(confusion=(np.bincount(pred,minlength=4)/N).tolist(),fidelity=float(score.mean()),se=float(score.std(ddof=1)/math.sqrt(N))))
    rows=[]
    for m in GRID:
        C=np.array([x['confusion'] for x in by_m[m]]);f=np.array([x['fidelity'] for x in by_m[m]]);se=np.array([x['se'] for x in by_m[m]]);rows.append(dict(copies=m,confusion=C.tolist(),label_success_mean=float(np.trace(C)/4),fidelity_by_family=f.tolist(),fidelity_se_by_family=se.tolist(),fidelity_worst=float(f.min()),conservative_lower_worst=float(np.min(f-1.96*se))))
    first=next((r['copies'] for r in rows if r['conservative_lower_worst']>=.99),None)
    result=dict(runs=runs,selected_seed=best['seed'],selected_angles=best['angles'],selected_outcome_probabilities=p.tolist(),rows=rows,first_m_conservative_lower_099=first,streams_per_family=N,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),wall_s=time.perf_counter()-t,process_rss_bytes=psutil.Process().memory_info().rss,python=platform.python_version(),numpy=np.__version__,freeze_sha256=hashlib.sha256((D/'OPT_PROJECTIVE_FREEZE.md').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (D/'opt_projective_result.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(selected_seed=best['seed'],minimum_distance=best['minimum_pair_distance'],first_m=first,rows=[(r['copies'],r['fidelity_worst'],r['conservative_lower_worst']) for r in rows],wall_s=result['wall_s']),indent=2))
if __name__=='__main__':main()
