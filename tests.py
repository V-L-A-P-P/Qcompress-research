import importlib.util
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent

def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, ROOT / path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

class CodingChecks(unittest.TestCase):
    def test_h5_reconstruction(self):
        h = module(Path('experiments/qd_label_rate/qd_h5.py'))
        theta = np.random.default_rng(1).normal(size=(2, 4, 2))
        states = h.get_data()[3][0, :12]
        encoder = h.qml.matrix(h.qae_ansatz, wire_order=range(4))(theta)
        expected = []
        for psi in states:
            phi = encoder @ psi
            rho = np.outer(phi, phi.conj()).reshape(2, 8, 2, 8)
            latent = np.trace(rho, axis1=1, axis2=3)
            reset = np.zeros((8, 8)); reset[0, 0] = 1
            decoded = encoder.conj().T @ np.kron(latent, reset) @ encoder
            expected.append(np.vdot(psi, decoded @ psi).real)
        np.testing.assert_allclose(h.evaluate(theta, states), expected, atol=1e-12)
        trash = np.abs((states @ encoder.T).reshape(-1, 2, 8)[:, :, 0]) ** 2
        self.assertGreater(np.max(np.abs(trash.sum(axis=1) - expected)), 0.01)

    def test_uniform_random_access(self):
        q = module(Path('experiments/classical_qrac_etth2/run.py'))
        p = np.full(4, .25)
        self.assertAlmostEqual(q.fit_classical(p, .5)['train_expected_accuracy'], .75)
        self.assertAlmostEqual(q.q_objective(p, .5, np.pi/2), (1 + 1/np.sqrt(2))/2)
        bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        model = q.fit_quantum(p, .5)
        np.testing.assert_allclose(q.expected_q(bits, model, .5, 0), .5)

    def test_memory_channel(self):
        sys.path.insert(0, str(ROOT / 'experiments/qd_cross_mechanism'))
        import end_to_end as e
        rho = np.array([[.7, .2j], [-.2j, .3]])
        np.testing.assert_allclose(e.depol(rho, .1, 0, e.pauli_cache(1)), .9*rho+.1*np.eye(2)/2)
        self.assertAlmostEqual(np.trace(e.depol(rho, 1, 0, e.pauli_cache(1))).real, 1)

if __name__ == '__main__':
    unittest.main()
