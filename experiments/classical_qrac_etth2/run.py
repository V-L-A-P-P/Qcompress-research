import argparse, csv, hashlib, itertools, json, platform, resource, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent; SOURCE=ROOT/'data/raw/d10_etth1/ETTh2.csv'
SPLITS={'train':(0,10452),'validation':(10452,13936),'test':(13936,17420)}
PRIORS=(.5,.6,.75,.9); ETAS=(1.,.95,.9,.8,.7); BLOCK=168; BOOT=10000

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_rows(start,stop):
    rows=[]
    with SOURCE.open(newline='') as f:
        rd=csv.DictReader(f)
        for i,row in enumerate(rd):
            if i>=stop:break
            if i>=start:rows.append((float(row['HUFL']),float(row['OT'])))
    if len(rows)!=stop-start:raise ValueError('unexpected row count')
    return np.asarray(rows,dtype=np.float64)
def bits(rows):
    d=np.diff(rows,axis=0);return np.column_stack((d[:,0]>0,d[:,1]>0)).astype(np.int8)
def dist(x):
    ids=x[:,0]*2+x[:,1];return np.bincount(ids,minlength=4).astype(float)/len(ids)
def c_success(p,w,enc,dec):
    return sum(p[s]*(w*(dec[0][enc[s]]==s//2)+(1-w)*(dec[1][enc[s]]==s%2)) for s in range(4))
def fit_classical(p,w):
    best=None
    for enc in itertools.product((0,1),repeat=4):
        for d0 in itertools.product((0,1),repeat=2):
            for d1 in itertools.product((0,1),repeat=2):
                score=c_success(p,w,enc,(d0,d1))
                row=(score,enc,d0,d1)
                if best is None or score>best[0]+1e-15:best=row
    return {'train_expected_accuracy':float(best[0]),'encoder':list(best[1]),'decoder_hufl':list(best[2]),'decoder_ot':list(best[3])}
def q_vectors(p,w,theta):
    n0=np.array([1.,0.,0.]);n1=np.array([np.cos(theta),np.sin(theta),0.]);vec=[]
    for s in range(4):
        x,y=s//2,s%2;v=w*(2*x-1)*n0+(1-w)*(2*y-1)*n1
        vec.append(v/np.linalg.norm(v) if np.linalg.norm(v)>1e-14 else np.array([0.,0.,1.]))
    return np.asarray(vec),n0,n1
def q_objective(p,w,theta):
    v,n0,n1=q_vectors(p,w,theta);return .5+.5*sum(p[s]*(w*(2*(s//2)-1)*np.dot(v[s],n0)+(1-w)*(2*(s%2)-1)*np.dot(v[s],n1)) for s in range(4))
def fit_quantum(p,w):
    grid=np.linspace(0,np.pi,4097);scores=np.array([q_objective(p,w,t) for t in grid]);j=int(scores.argmax());lo=grid[max(0,j-1)];hi=grid[min(len(grid)-1,j+1)]
    if hi>lo:
        opt=minimize_scalar(lambda t:-q_objective(p,w,t),bounds=(lo,hi),method='bounded',options={'xatol':1e-14});theta=float(opt.x)
    else:theta=float(grid[j])
    v,n0,n1=q_vectors(p,w,theta)
    return {'theta_rad':theta,'bloch_vectors':v.tolist(),'axis_hufl':n0.tolist(),'axis_ot':n1.tolist(),'train_expected_accuracy':float(q_objective(p,w,theta))}
def expected_q(bits_,model,w,eta):
    v=np.asarray(model['bloch_vectors'])*eta;n0=np.asarray(model['axis_hufl']);n1=np.asarray(model['axis_ot']);ids=bits_[:,0]*2+bits_[:,1]
    p1_0=np.clip((1+v[ids]@n0)/2,0,1);p1_1=np.clip((1+v[ids]@n1)/2,0,1)
    return w*np.where(bits_[:,0]==1,p1_0,1-p1_0)+(1-w)*np.where(bits_[:,1]==1,p1_1,1-p1_1)
def expected_c(bits_,model,w):
    ids=bits_[:,0]*2+bits_[:,1];enc=np.asarray(model['encoder']);d0=np.asarray(model['decoder_hufl']);d1=np.asarray(model['decoder_ot']);m=enc[ids]
    return w*(d0[m]==bits_[:,0])+(1-w)*(d1[m]==bits_[:,1])
def block_ci(delta,seed):
    n=len(delta);starts=np.arange(0,n,BLOCK);blocks=[delta[i:min(i+BLOCK,n)] for i in starts];rng=np.random.default_rng(seed);means=np.empty(BOOT)
    for b in range(BOOT):
        ix=rng.integers(0,len(blocks),size=len(blocks));sample=np.concatenate([blocks[j] for j in ix]);means[b]=sample.mean()
    return [float(x) for x in np.quantile(means,[.025,.975])]
def run_dev():
    t=time.perf_counter();tr=bits(read_rows(*SPLITS['train']));va=bits(read_rows(*SPLITS['validation']));p=dist(tr);pv=dist(va);rows=[];models={}
    for w in PRIORS:
        c=fit_classical(p,w);q=fit_quantum(p,w);models[str(w)]={'classical':c,'quantum':q}
        cv=float(expected_c(va,c,w).mean());qv=float(expected_q(va,q,w,1.).mean())
        rows.append({'query_hufl_prior':w,'train_symbol_probs':p.tolist(),'validation_symbol_probs':pv.tolist(),'classical_train':c['train_expected_accuracy'],'quantum_train':q['train_expected_accuracy'],'classical_validation':cv,'quantum_validation':qv,'validation_delta':qv-cv,'quantum_theta_rad':q['theta_rad']})
    out={'experiment_id':'CRA-R2','stage':'development','source_sha256':sha(SOURCE),'source_bytes':SOURCE.stat().st_size,'script_sha256':sha(__file__),'freeze_sha256':sha(OUT/'CRA_R2_FREEZE.md'),'split_rows':{k:list(v) for k,v in SPLITS.items()},'fixed_channels':['HUFL','OT'],'event_definition':'positive within-split one-step difference','train_n':len(tr),'validation_n':len(va),'block_rows':BLOCK,'bootstrap_reps':BOOT,'rows':rows,'models':models,'wall_s':time.perf_counter()-t,'cpu_s':time.process_time(),'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),'python':platform.python_version(),'numpy':np.__version__}
    path=OUT/'dev.json'
    with path.open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps({'rows':rows,'wall_s':out['wall_s'],'peak_rss_bytes':out['peak_rss_bytes']},indent=2))
def run_test():
    devp=OUT/'dev.json';respath=OUT/'result.json'
    if not devp.exists() or respath.exists():raise FileExistsError('development result missing or confirm result already exists')
    dev=json.loads(devp.read_text())
    if dev['source_sha256']!=sha(SOURCE) or dev['freeze_sha256']!=sha(OUT/'CRA_R2_FREEZE.md'):raise ValueError('source/freeze hash mismatch')
    t=time.perf_counter();test=bits(read_rows(*SPLITS['test']));rows=[];pred={}
    for w in PRIORS:
        m=dev['models'][str(w)];c=expected_c(test,m['classical'],w);pred[f'c_{w}_eta1']=c
        for eta in ETAS:
            q=expected_q(test,m['quantum'],w,eta);pred[f'q_{w}_eta{eta}']=q;delta=q-c
            rows.append({'query_hufl_prior':w,'eta':eta,'n':len(test),'classical_expected_accuracy':float(c.mean()),'quantum_expected_accuracy':float(q.mean()),'delta':float(delta.mean()),'paired_block_ci95':block_ci(delta,120500+int(w*1000)+int(eta*100)),'qubit_symbols_per_pair':1,'classical_symbols_per_pair':1,'shots_per_query':1})
    result={'experiment_id':'CRA-R2','stage':'one-time confirmation','source_sha256':sha(SOURCE),'source_bytes':SOURCE.stat().st_size,'script_sha256':sha(__file__),'freeze_sha256':sha(OUT/'CRA_R2_FREEZE.md'),'dev_sha256':sha(devp),'test_rows':len(test),'test_seeds':['fixed source; analytic Born expectation plus one-shot measurement noise model'],'rows':rows,'primary':next(r for r in rows if r['query_hufl_prior']==.5 and r['eta']==1.),'resource_notes':{'quantum':'one physical qubit prepared and consumed per pair/query','classical':'one classical bit per pair; exact reference is 2 bits','measurement':'one shot/query; analytic probabilities used for primary expected accuracy','qpu':False},'wall_s':time.perf_counter()-t,'cpu_s':time.process_time(),'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),'python':platform.python_version(),'numpy':np.__version__}
    np.savez_compressed(OUT/'predictions.npz',**pred)
    with respath.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({'primary':result['primary'],'eta08':[r for r in rows if r['query_hufl_prior']==.5 and r['eta']==.8][0],'wall_s':result['wall_s'],'peak_rss_bytes':result['peak_rss_bytes']},indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--stage',choices=('dev','test'),required=True);arg=a.parse_args()
    run_dev() if arg.stage=='dev' else run_test()
