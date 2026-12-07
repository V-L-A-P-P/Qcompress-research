import hashlib, json, platform, resource, sys, time
from pathlib import Path
import numpy as np
import pennylane as qml
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;SRC=ROOT/'experiments/qd_cross_mechanism';OUT=HERE/'results_x22'
sys.path.insert(0,str(SRC));import run,train,end_to_end as e
LAM_MEM=(0.,.001,.005,.01,.025);LAM2=(0.,.0001,.0005,.001);LAM1=.0001;NTEST=256;BOOT=10000;PRIMARY=((.01,.001),(.025,.001));N_AMORTIZE=(1,16,256,4096)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def strat_boot(delta,seed):
 rng=np.random.default_rng(seed);n=delta.shape[1];z=np.empty(BOOT)
 for b in range(BOOT):z[b]=np.mean([delta[j,rng.integers(0,n,n)].mean() for j in range(4)])
 return {'ci95':[float(v) for v in np.quantile(z,[.025,.975])],'lower_simultaneous_primary':float(np.quantile(z,.025)),'bootstrap_reps':BOOT,'seed':seed}
def raw_fidelity(psi,lam,cache):
 rho=np.outer(psi,psi.conj())
 for wire in range(4):rho=e.depol(rho,lam,wire,cache)
 return float(np.vdot(psi,rho@psi).real)
def main():
 if OUT.exists():raise FileExistsError(f'refusing to overwrite {OUT}')
 wall0,cpu0=time.perf_counter(),time.process_time();torch_threads=False
 import torch;torch.set_num_threads(1);torch_threads=True
 srcfile=SRC/'source_matrices_x3.npz';confirmfile=SRC/'confirm_result.json';calfile=SRC/'opt_projective_noise_result.json'
 with np.load(srcfile) as f:bases=f['bases']
 confirmed=json.loads(confirmfile.read_text());cal=json.loads(calfile.read_text());kinds=tuple(run.NAMES)
 if sha(srcfile) != confirmed['source_npz_sha256']:raise ValueError('source hash mismatch')
 cache4,cache3=e.pauli_cache(4),e.pauli_cache(3);bank=[];gatecounts=[];model_hashes=[];model_bytes=0;params=0
 for j,kind in enumerate(kinds):
  chosen=confirmed['selected'][j];path=SRC/'models_x3'/f"{kind}_seed{chosen['seed']}.npy";theta=np.load(path,allow_pickle=False)
  fit=next(x for x in confirmed['runs'] if x['family']==kind and x['seed']==chosen['seed'])
  if sha(path)!=fit['model_sha256']:raise ValueError(f'model hash mismatch: {path.name}')
  model_hashes.append({'file':path.name,'sha256':sha(path),'bytes':path.stat().st_size});model_bytes+=path.stat().st_size;params+=theta.size
  forward=e.source_ops(theta,kind);encoder=[(G.conj().T,w,n) for G,w,n in reversed(forward)];decoder=forward;E=train.matrix_for(kind,theta);assert np.max(abs(E.conj().T@E-np.eye(16)))<1e-10
  bank.append((encoder,decoder,E));gatecounts.append({'family':kind,'model_seed':chosen['seed'],'parameters':int(theta.size),'encode_1q':sum(len(w)==1 for _,w,_ in encoder),'encode_2q':sum(len(w)==2 for _,w,_ in encoder),'encode_depth':e.depth(encoder),'decode_1q':sum(len(w)==1 for _,w,_ in decoder),'decode_2q':sum(len(w)==2 for _,w,_ in decoder),'decode_depth':e.depth(decoder)})
 rowcal=next(r for r in cal['results'] if abs(r['depolarizing_lambda']-.01)<1e-15)['rows'][1];C=np.asarray(rowcal['confusion'],float)@e.label_channel(.01,3);assert C.shape==(4,4) and np.allclose(C.sum(axis=1),1,atol=1e-10)
 Q,_=np.linalg.qr(np.column_stack([bases[j] for j in range(4)]));pre=np.stack([train.samples(bases[j],4,30201+j) for j in range(4)])
 err=[]
 for j in range(4):
  _,_,E=bank[j];fast=e.fast_fidelity(pre[j],E,0.)
  full=np.asarray([e.full_fidelity(x,*bank[j][:2],0.,0.,0.,cache4) for x in pre[j]])
  err.append(float(np.max(np.abs(fast-full))))
 if max(err)>1e-10:raise AssertionError(f'noiseless full/fast mismatch {max(err)}')
 states=np.stack([train.samples(bases[j],NTEST,30101+j) for j in range(4)]);states_path=OUT/'test_states.npz';OUT.mkdir(parents=True,exist_ok=False)
 with states_path.open('xb') as f:np.savez_compressed(f,states=states)
 cond=np.empty((len(LAM_MEM),len(LAM2),4,NTEST));raw=np.empty((len(LAM_MEM),4,NTEST));ideal3=np.empty_like(raw);rows=[]
 for mi,mem in enumerate(LAM_MEM):
  for j in range(4):raw[mi,j]=[raw_fidelity(x,mem,cache4) for x in states[j]];ideal3[mi,j]=e.blind_fidelity(states[j],Q,mem,cache3)
  for gi,lam2 in enumerate(LAM2):
   raw_code=np.empty((4,4,NTEST))
   for true in range(4):
    for code in range(4):
     encoder,decoder,_=bank[code];raw_code[true,code]=[e.full_fidelity(x,encoder,decoder,LAM1,lam2,mem,cache4) for x in states[true]]
   cond[mi,gi]=np.einsum('jk,jkn->jn',C,raw_code)
   delta=cond[mi,gi]-raw[mi];boot=strat_boot(delta,122200+mi*10+gi)
   famc=cond[mi,gi].mean(axis=1);famr=raw[mi].mean(axis=1);fam3=ideal3[mi].mean(axis=1)
   rows.append({'lambda_mem':mem,'lambda_1q':LAM1,'lambda_2q':lam2,'conditional_mean':float(famc.mean()),'conditional_worst_family':float(famc.min()),'conditional_by_family':famc.tolist(),'raw4q_mean':float(famr.mean()),'raw4q_worst_family':float(famr.min()),'raw4q_by_family':famr.tolist(),'paired_delta_mean':float(delta.mean()),'paired_delta_by_family':delta.mean(axis=1).tolist(),'paired_bootstrap':boot,'ideal3q_span_mean':float(fam3.mean()),'ideal3q_span_worst_family':float(fam3.min()),'stored_qubits':{'conditional':1,'raw':4,'ideal_span_reference':3}})
   print(f'λmem={mem:g}, λ2={lam2:g}: conditional={famc.mean():.6f}, raw4q={famr.mean():.6f}, Δ={delta.mean():+.6f}, worst_cond={famc.min():.6f}',flush=True)
 pri=[]
 for mem,lam2 in PRIMARY:
  rr=next(r for r in rows if r['lambda_mem']==mem and r['lambda_2q']==lam2);boot=rr['paired_bootstrap'];pri.append({'lambda_mem':mem,'lambda_2q':lam2,'delta':rr['paired_delta_mean'],'ci95':boot['ci95'],'simultaneous_lower':boot['lower_simultaneous_primary'],'conditional_worst':rr['conditional_worst_family'],'passes_resource_gate':boot['lower_simultaneous_primary']>-.005 and rr['conditional_worst_family']>=.95})
 am=[]
 for n in N_AMORTIZE:am.append({'stored_states':n,'conditional_model_bytes_per_state':model_bytes/n,'model_package_lower_bound_bytes_per_state':(model_bytes+192)/n,'calibration_states_per_state':12/n,'protected_label_bits_per_state':6/n,'conditional_storage_qubits_per_state':1,'raw_storage_qubits_per_state':4,'model_training_wall_s_amortized':sum(fit['train_wall_s'] for fit in confirmed['runs'])/n})
 modelmeta={'source_sha256':sha(srcfile),'confirm_sha256':sha(confirmfile),'calibration_sha256':sha(calfile),'models':model_hashes,'model_bank_bytes':model_bytes,'model_bank_parameters':int(params)}
 result={'experiment_id':'QD-X22','status':'one-time fresh-state confirmation','hypothesis':'conditional 4q-to-1q source-labelled QAE is non-inferior to storing all four qubits at the two pre-registered noisy-memory conditions, with a smaller storage footprint','source_families':list(kinds),'frozen_inputs':modelmeta,'new_state_seeds':[30101+j for j in range(4)],'new_states_per_family':NTEST,'new_states_sha256':sha(states_path),'label_confusion':C.tolist(),'calibration_states_charged':12,'protected_label_bits_per_stream':6,'native_gate_counts':gatecounts,'noise_grid':{'lambda_mem':list(LAM_MEM),'lambda_1q':LAM1,'lambda_2q':list(LAM2),'conditional_gates_noisy':True,'raw_memory_encode_decode_gates':0},'rows':rows,'primary':pri,'resource_gate_pass':all(x['passes_resource_gate'] for x in pri),'stronger_fidelity_advantage_points':[{'lambda_mem':x['lambda_mem'],'lambda_2q':x['lambda_2q'],'ci_lower_positive':x['ci95'][0]>0} for x in pri],'amortization':am,'ideal_span_reference_is_not_primary_control':True,'shots':0,'qpu':False,'preflight_noiseless_fast_full_max_abs_delta':max(err),'wall_s':time.perf_counter()-wall0,'cpu_s':time.process_time()-cpu0,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),'python':platform.python_version(),'numpy':np.__version__,'pennylane':qml.__version__,'torch':torch.__version__,'freeze_sha256':sha(HERE/'QD_X22_FREEZE.md'),'amendment_sha256':sha(HERE/'QD_X22_AMENDMENT_1.md'),'script_sha256':sha(__file__)}
 np.savez_compressed(OUT/'predictions.npz',conditional=cond,raw4q=raw,ideal3q=ideal3,delta=cond-raw[:,None])
 with (OUT/'result.json').open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps({'primary':pri,'resource_gate_pass':result['resource_gate_pass'],'stronger_fidelity_advantage_points':result['stronger_fidelity_advantage_points'],'wall_s':result['wall_s'],'cpu_s':result['cpu_s'],'peak_rss_bytes':result['peak_rss_bytes']},indent=2))
if __name__=='__main__':main()
