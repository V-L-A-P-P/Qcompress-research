import hashlib, json, math, platform, time
from pathlib import Path
import numpy as np
import pennylane as qml
import psutil
from scipy.linalg import null_space
import run, train

D=Path(__file__).resolve().parent;PROFILES=((0,0,0,0),(.0001,.001,.001,.01),(.0005,.005,.005,.01),(.001,.01,.01,.01))
I2=np.eye(2,dtype=complex);PAULI=(np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]],complex),np.diag([1.,-1.]))
def pauli_cache(n):return {(wire,k):np.kron(np.kron(np.eye(1<<wire),P),np.eye(1<<(n-wire-1))) for wire in range(n) for k,P in enumerate(PAULI)}
def depol(rho,lam,wire,cache):
    if lam==0:return rho
    out=(1-.75*lam)*rho
    for k in range(3):
        P=cache[wire,k];out=out+(.25*lam)*(P@rho@P)
    return out
def source_ops(theta,kind):
    ops=[]
    def rotations(layer):
        for q in range(4):ops.append((qml.matrix(qml.RY(theta[layer,q,0],wires=q),wire_order=range(4)),(q,),'RY'));ops.append((qml.matrix(qml.RZ(theta[layer,q,1],wires=q),wire_order=range(4)),(q,),'RZ'))
    def ent(name,a,b):ops.append((qml.matrix(qml.CNOT(wires=(a,b)) if name=='CNOT' else qml.CZ(wires=(a,b)),wire_order=range(4)),(a,b),name))
    rotations(0)
    if kind=='ring':
        for q in range(4):ent('CNOT',q,(q+1)%4)
        rotations(1)
    elif kind=='star':
        for q in (1,2,3):ent('CNOT',0,q)
        rotations(1)
    elif kind=='brickwork':
        ent('CNOT',0,1);ent('CNOT',2,3);rotations(1);ent('CNOT',1,2);rotations(2)
    else:
        ent('CZ',0,2);ent('CZ',1,3);rotations(1);ent('CZ',0,1);ent('CZ',2,3);rotations(2)
    return ops
def depth(ops):
    t=[0]*4
    for _,wires,_ in ops:
        d=1+max(t[w] for w in wires)
        for w in wires:t[w]=d
    return max(t)
def run_gates(rho,ops,lam1,lam2,cache):
    for G,wires,_ in ops:
        rho=G@rho@G.conj().T;noise=lam1 if len(wires)==1 else lam2
        for wire in wires:rho=depol(rho,noise,wire,cache)
    return rho
def full_fidelity(psi,encoder,decoder,lam1,lam2,lam_mem,cache):
    rho=run_gates(np.outer(psi,psi.conj()),encoder,lam1,lam2,cache);latent=np.einsum('atbt->ab',rho.reshape(2,8,2,8));latent=(1-lam_mem)*latent+lam_mem*I2/2;reset=np.zeros((8,8),complex);reset[0,0]=1
    rho=run_gates(np.kron(latent,reset),decoder,lam1,lam2,cache)
    return float(np.vdot(psi,rho@psi).real)
def fast_fidelity(states,E,lam):
    A=(states@E.T).reshape(-1,2,8);latent=A@A.conj().transpose(0,2,1);v=A[:,:,0];latent=(1-lam)*latent+lam*np.eye(2)/2
    return np.einsum('ni,nij,nj->n',v.conj(),latent,v).real
def blind_fidelity(states,Q,lam,cache):
    phi=states@Q.conj();out=[]
    for v in phi:
        rho=np.outer(v,v.conj())
        for wire in range(3):rho=depol(rho,lam,wire,cache)
        out.append(float(np.vdot(v,rho@v).real))
    return np.array(out)
def label_channel(p,r):
    e=sum(math.comb(r,k)*p**k*(1-p)**(r-k) for k in range((r+1)//2,r+1))
    return np.array([[e**((a^b).bit_count())*(1-e)**(2-(a^b).bit_count()) for b in range(4)] for a in range(4)])
def main():
    t=time.perf_counter();source=D/'source_matrices_x3.npz';confirmed=json.loads((D/'confirm_result.json').read_text());cal=json.loads((D/'opt_projective_result.json').read_text());noisycal=json.loads((D/'opt_projective_noise_result.json').read_text())
    with np.load(source) as f:bases=f['bases']
    states=np.stack([train.samples(bases[j],256,17001+j) for j in range(4)]);state_path=D/'end_to_end_states.npz'
    with state_path.open('xb') as f:np.savez_compressed(f,evaluation=states)
    model=[];ops=[];counts=[];cache4=pauli_cache(4);cache3=pauli_cache(3)
    for j,kind in enumerate(run.NAMES):
        seed=confirmed['selected'][j]['seed'];theta=np.load(D/'models_x3'/f'{kind}_seed{seed}.npy',allow_pickle=False);forward=source_ops(theta,kind);reverse=[(G.conj().T,wires,name) for G,wires,name in reversed(forward)];E=train.matrix_for(kind,theta);check=np.eye(16,dtype=complex)
        for G,_,_ in reverse:check=G@check
        assert np.max(abs(check-E))<1e-12
        model.append(E);ops.append((reverse,forward));counts.append(dict(family=kind,encoder_single_gates=sum(len(w)==1 for _,w,_ in reverse),encoder_two_gates=sum(len(w)==2 for _,w,_ in reverse),encoder_depth=depth(reverse),decoder_single_gates=sum(len(w)==1 for _,w,_ in forward),decoder_two_gates=sum(len(w)==2 for _,w,_ in forward),decoder_depth=depth(forward),selected_model_seed=seed,model_parameter_count=int(theta.size)))
    Q,_=np.linalg.qr(np.column_stack([bases[j] for j in range(4)]));assert Q.shape==(16,8);U=np.column_stack([Q,null_space(Q.conj().T)]);assert np.max(abs(U.conj().T@U-np.eye(16)))<1e-10
    conf0=np.array(next(r for r in cal['rows'] if r['copies']==12)['confusion']);conf1=np.array(next(r for r in noisycal['results'] if r['depolarizing_lambda']==.01)['rows'][1]['confusion']);T=label_channel(.01,3);rows=[];audit=[]
    for lam1,lam2,lam_mem,lamcal in PROFILES:
        C=(conf0 if lamcal==0 else conf1)@T;fast=np.array([[fast_fidelity(states[j],model[k],lam_mem).mean() for k in range(4)] for j in range(4)]);small=np.array([[np.mean([full_fidelity(psi,*ops[k],lam1,lam2,lam_mem,cache4) for psi in states[j,:32]]) for k in range(4)] for j in range(4)]);fastsmall=np.array([[fast_fidelity(states[j,:32],model[k],lam_mem).mean() for k in range(4)] for j in range(4)])
        if lam1==lam2==0:audit.append(float(np.max(abs(small-fastsmall))));assert audit[-1]<1e-11
        conditional=(C*small).sum(axis=1);blind=np.array([blind_fidelity(states[j,:32],Q,lam_mem,cache3).mean() for j in range(4)]);blind256=np.array([blind_fidelity(states[j],Q,lam_mem,cache3).mean() for j in range(4)])
        rows.append(dict(noise=dict(single_gate_lambda=lam1,two_gate_lambda=lam2,memory_lambda=lam_mem,calibration_lambda=lamcal,label_bit_flip_p=.01,label_repetitions=3),effective_label_confusion=C.tolist(),conditional_fidelity_matrix_32=small.tolist(),conditional_fidelity_by_family_32=conditional.tolist(),conditional_mean_32=float(conditional.mean()),conditional_worst_32=float(conditional.min()),conditional_memory_only_matrix_256=fast.tolist(),blind_three_qubit_fidelity_by_family_32=blind.tolist(),blind_three_qubit_mean_32=float(blind.mean()),blind_three_qubit_worst_32=float(blind.min()),blind_three_qubit_fidelity_by_family_256=blind256.tolist(),conditional_beats_blind_32=bool(conditional.mean()>blind.mean()),conditional_worst_meets_099=bool(conditional.min()>=.99)))
        print(f'profile {lam1}/{lam2}/{lam_mem}/{lamcal}: conditional {conditional.mean():.6f}, blind {blind.mean():.6f}',flush=True)
    out=dict(rows=rows,native_counts=counts,calibration_spent_states=12,calibration_product_measurements=48,calibration_single_qubit_basis_rotations=96,transmitted_label_bits=6,selected_model_parameters=sum(c['model_parameter_count'] for c in counts),selected_model_payload_bytes=8*sum(c['model_parameter_count'] for c in counts),product_basis_angles=8,product_basis_payload_bytes=64,stored_qubits_per_state=1,blind_stored_qubits_per_state=3,unit_weight_N16_conditional=16+12+6,unit_weight_N16_blind=48,zero_gate_noise_full_vs_fast_max_error=max(audit),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),states_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(),wall_s=time.perf_counter()-t,process_rss_bytes=psutil.Process().memory_info().rss,python=platform.python_version(),numpy=np.__version__,pennylane=qml.__version__,freeze_sha256=hashlib.sha256((D/'END_TO_END_FREEZE.md').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (D/'end_to_end_result.json').open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps(dict(rows=[dict(noise=r['noise'],conditional=r['conditional_mean_32'],blind=r['blind_three_qubit_mean_32'],worst=r['conditional_worst_32']) for r in rows],wall_s=out['wall_s']),indent=2))
if __name__=='__main__':main()
