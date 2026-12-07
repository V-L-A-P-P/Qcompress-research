import hashlib, json, math, platform, resource, sys, time
from pathlib import Path
import numpy as np
import pennylane as qml

D=Path(__file__).resolve().parent;SEEDS=(7701,7702,7703,7704);NAMES=('ring','star','brickwork','alternating_cz')
def rotations(t,layer):
    for q in range(4):qml.RY(t[layer,q,0],wires=q);qml.RZ(t[layer,q,1],wires=q)
def source(t,kind):
    rotations(t,0)
    if kind=='ring':
        for q in range(4):qml.CNOT(wires=(q,(q+1)%4))
        rotations(t,1)
    elif kind=='star':
        for q in (1,2,3):qml.CNOT(wires=(0,q))
        rotations(t,1)
    elif kind=='brickwork':
        qml.CNOT(wires=(0,1));qml.CNOT(wires=(2,3));rotations(t,1);qml.CNOT(wires=(1,2));rotations(t,2)
    else:
        qml.CZ(wires=(0,2));qml.CZ(wires=(1,3));rotations(t,1);qml.CZ(wires=(0,1));qml.CZ(wires=(2,3));rotations(t,2)
def gram_pgm(bases,m):
    R=1<<m;G=np.empty((4*R,4*R),complex)
    for i in range(4):
        for j in range(4):
            O=bases[i].conj().T@bases[j];block=np.array([[1.+0j]])
            for _ in range(m):block=np.kron(block,O)
            G[i*R:(i+1)*R,j*R:(j+1)*R]=block/(4*R)
    eig,U=np.linalg.eigh(G);assert eig.min()>-1e-11
    S=(U*np.sqrt(np.maximum(eig,0)))@U.conj().T
    C=np.array([[4*np.sum(abs(S[i*R:(i+1)*R,j*R:(j+1)*R])**2) for j in range(4)] for i in range(4)])
    assert np.max(abs(C.sum(axis=1)-1))<1e-10
    return C,dict(gram_min_eigenvalue=float(eig.min()),row_sum_max_error=float(np.max(abs(C.sum(axis=1)-1))))
def main():
    start=time.perf_counter();parameters=[];unitaries=[]
    for kind,seed in zip(NAMES,SEEDS):
        layers=2 if kind in ('ring','star') else 3;t=np.random.default_rng(seed).uniform(0,2*math.pi,(layers,4,2));U=qml.matrix(source,wire_order=range(4))(t,kind)
        assert np.max(abs(U.conj().T@U-np.eye(16)))<1e-10;parameters.append(t);unitaries.append(U)
    bases=np.stack([U[:,[0,8]] for U in unitaries]);rank=int(np.linalg.matrix_rank(np.column_stack([bases[j] for j in range(4)]),tol=1e-10));assert rank==8
    overlap=np.array([[float(np.linalg.norm(bases[i].conj().T@bases[j],'fro')**2/2) for j in range(4)] for i in range(4)])
    rows=[]
    for m in range(1,7):
        C,checks=gram_pgm(bases,m);rows.append(dict(calibration_states=m,confusion=C.tolist(),equal_prior_success=float(np.trace(C)/4),worst_family_success=float(np.diag(C).min()),checks=checks))
    npz=D/'source_matrices.npz'
    with npz.open('xb') as f:np.savez_compressed(f,unitaries=np.stack(unitaries),bases=bases,seeds=np.array(SEEDS),mechanisms=np.array(NAMES))
    result=dict(source_mechanisms=list(NAMES),source_seeds=list(SEEDS),source_parameter_sha256=[hashlib.sha256(t.tobytes()).hexdigest() for t in parameters],union_support_rank=rank,pairwise_subspace_overlap=overlap.tolist(),rows=rows,wall_s=time.perf_counter()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),python=platform.python_version(),numpy=np.__version__,pennylane=qml.__version__,freeze_sha256=hashlib.sha256((D/'FREEZE.md').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_matrices_sha256=hashlib.sha256(npz.read_bytes()).hexdigest())
    with (D/'result.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(rank=rank,rows=[dict(m=r['calibration_states'],mean=r['equal_prior_success'],worst=r['worst_family_success']) for r in rows],wall_s=result['wall_s']),indent=2))
if __name__=='__main__':main()
