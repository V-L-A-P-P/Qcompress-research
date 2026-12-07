import hashlib, json, math, platform, time
from pathlib import Path
import numpy as np
import psutil

D=Path(__file__).resolve().parent;N=100000;GRID=(8,12,16,24,32,48);LAMBDAS=(0,.005,.01,.02,.05,.1)
def outcome_channel(e):return np.array([[e**((a^b).bit_count())*(1-e)**(4-(a^b).bit_count()) for b in range(16)] for a in range(16)])
def main():
    t=time.perf_counter();source=D/'opt_projective_result.json';reference=D/'confirm_result.json';d=json.loads(source.read_text());base=json.loads(reference.read_text());p0=np.array(d['selected_outcome_probabilities']);wrong=np.array(base['test_reconstruction_matrix']);results=[]
    for ni,lam in enumerate(LAMBDAS):
        p=p0@outcome_channel(lam/2);assert np.max(abs(p.sum(axis=1)-1))<1e-12;by_m={m:[] for m in GRID};naive={12:[],24:[]}
        for j in range(4):
            rng=np.random.default_rng(15100+100*ni+j);known=np.zeros((4,N));unknown=np.zeros((4,N))
            for step in range(1,max(GRID)+1):
                y=rng.choice(16,size=N,p=p[j]);known+=np.log(np.maximum(p[:,y],1e-300));unknown+=np.log(np.maximum(p0[:,y],1e-300))
                if step in by_m:
                    pred=known.argmax(axis=0);score=wrong[j,pred];by_m[step].append(dict(confusion=(np.bincount(pred,minlength=4)/N).tolist(),fidelity=float(score.mean()),se=float(score.std(ddof=1)/math.sqrt(N))))
                    if step in naive:
                        pred0=unknown.argmax(axis=0);score0=wrong[j,pred0];naive[step].append(dict(fidelity=float(score0.mean()),se=float(score0.std(ddof=1)/math.sqrt(N))))
        rows=[]
        for m in GRID:
            C=np.array([x['confusion'] for x in by_m[m]]);f=np.array([x['fidelity'] for x in by_m[m]]);se=np.array([x['se'] for x in by_m[m]]);rows.append(dict(copies=m,confusion=C.tolist(),label_success_mean=float(np.trace(C)/4),fidelity_worst=float(f.min()),conservative_lower_worst=float(np.min(f-1.96*se)),fidelity_mean=float(f.mean())))
        first=next((r['copies'] for r in rows if r['conservative_lower_worst']>=.99),None);ignorance={m:dict(fidelity_worst=min(x['fidelity'] for x in entries),conservative_lower_worst=min(x['fidelity']-1.96*x['se'] for x in entries)) for m,entries in naive.items()}
        results.append(dict(depolarizing_lambda=lam,rows=rows,first_m_conservative_lower_099=first,noise_ignorance=ignorance));print(lam,first,flush=True)
    assert abs(results[0]['rows'][1]['fidelity_worst']-next(r for r in d['rows'] if r['copies']==12)['fidelity_worst'])<.01
    out=dict(results=results,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),wall_s=time.perf_counter()-t,process_rss_bytes=psutil.Process().memory_info().rss,python=platform.python_version(),numpy=np.__version__,freeze_sha256=hashlib.sha256((D/'OPT_PROJECTIVE_NOISE_FREEZE.md').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (D/'opt_projective_noise_result.json').open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps(dict(rows=[dict(lam=r['depolarizing_lambda'],first_m=r['first_m_conservative_lower_099'],m12_worst=r['rows'][1]['fidelity_worst']) for r in results],wall_s=out['wall_s']),indent=2))
if __name__=='__main__':main()
