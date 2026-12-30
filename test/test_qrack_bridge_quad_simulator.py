# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.

import random
import unittest

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector

from qiskit.providers.qrack import QrackBridgeQuadSimulator, QrackProvider
from qiskit.providers.qrack.qrackerror import QrackError


def random_circuit(n, depth, seed):
    r = random.Random(seed)
    qc = QuantumCircuit(n, n)
    for _ in range(depth):
        for q in range(n):
            qc.u(r.uniform(-3, 3), r.uniform(-3, 3), r.uniform(-3, 3), q)
        o = r.sample(range(n), n)
        for a, b in zip(o[::2], o[1::2]):
            g = r.randrange(7)
            if g < 2:
                qc.cz(a, b)
            if g == 0:
                qc.swap(a, b)
            elif g == 1:
                qc.iswap(a, b)
            elif g == 2:
                qc.rzz(r.uniform(-3, 3), a, b)
            elif g == 3:
                qc.cx(a, b, ctrl_state=0)
            elif g == 4:
                qc.cy(a, b)
            elif g == 5:
                qc.cswap(a, b, r.choice([q for q in range(n) if q not in (a, b)]))
            else:
                qc.swap(a, b)
    return qc


class TestQrackBridgeQuadSimulator(unittest.TestCase):
    def backend(self, **kw):
        return QrackBridgeQuadSimulator(is_gpu=False, seed=7, **{"n_qubits": 8, "max_bonds": 6, "patch_qubits": 20, **kw})

    def test_default_size(self):
        b = QrackBridgeQuadSimulator()
        self.assertEqual(b.num_qubits, 80)
        self.assertEqual([len(p) for p in b.partition], [20] * 4)
        b.set_options(max_bonds=3)
        self.assertEqual(b.num_qubits, 88)
        with self.assertRaises(QrackError):
            QrackBridgeQuadSimulator(n_qubits=81)

    def test_lazy_bonds_and_fit(self):
        self.assertEqual(QrackBridgeQuadSimulator(lazy_bonds=1).num_qubits, 72)
        qc = random_circuit(16, 6, 2)
        f = [
            self.backend(n_qubits=16, max_bonds=2, lazy_bonds=2, wrap=False, fit_sweeps=s).run(qc, shots=0).result()
            .results[0].metadata["fidelity_estimate"] for s in (0, 4)
        ]
        self.assertGreater(f[1], 0)
        self.assertLessEqual(f[1], 1)

    def test_provider(self):
        self.assertIn("qrack_bridge_quad_simulator", [b.name for b in QrackProvider().backends()])

    def test_mapped_distribution(self):
        shots, n = 20000, 8
        for seed in range(6):
            for wrap in (True, False):
                qc = random_circuit(n, 4, seed)
                p = Statevector(qc).probabilities()
                qc.measure(range(n), range(n))
                b = self.backend(wrap=wrap)
                result = b.run(transpile(qc, b, optimization_level=1) if seed % 2 else qc, shots=shots).result()
                self.assertEqual(result.results[0].metadata["truncations"], 0)
                e = np.zeros(1 << n)
                for k, v in result.get_counts().items():
                    e[int(k, 2)] = v / shots
                self.assertLess(e[p < 1e-7].sum(), 1e-3)
                on = p >= 1e-7
                self.assertLess(np.sum((e - p)[on] ** 2 / p[on]) * shots / (1 << n), 1.6)

    def test_seam_code_distribution(self):
        shots, n = 20000, 8
        qc = random_circuit(n, 2, 1)
        p = Statevector(qc).probabilities()
        qc.measure(range(n), range(n))
        result = self.backend(patch_qubits=30, wrap=False, seam_code="four").run(qc, shots=shots).result()
        self.assertEqual(result.results[0].metadata["truncations"], 0)
        self.assertGreater(result.results[0].metadata["seam_couplers"], 0)
        e = np.zeros(1 << n)
        for k, v in result.get_counts().items():
            e[int(k, 2)] = v / shots
        on = p >= 1e-7
        self.assertLess(np.sum((e - p)[on] ** 2 / p[on]) * shots / (1 << n), 1.6)

    def test_seam_code_corrects_guests(self):
        from pyqrack import Pauli, QrackBridge
        from qiskit.circuit.library import CXGate, HGate
        from qiskit.providers.qrack.backends.qrack_bridge_seam_code import SeamCodedBridge
        for damage in ("m", "x", "y", "z"):
            width = 2 + SeamCodedBridge.overhead("four", 2, False)
            bridge = QrackBridge(2 * width, max_bonds=6, patches=2, seed=5, is_gpu=False)
            coded = SeamCodedBridge(bridge, [range(0, 2), range(2, 4)], width, 2, False, "four")
            coded.apply(HGate(), [0])
            coded.apply(CXGate(), [0, 3])
            for block in coded.blocks.values():
                getattr(bridge, damage)(block[3])
            coded.correct(0, 1)
            for basis in (Pauli.PauliX, Pauli.PauliZ):
                self.assertAlmostEqual(coded.pauli_expectation([0, 3], [basis] * 2), 1, places=3)

    def test_seam_codes_are_valid(self):
        from qiskit.providers.qrack.backends.qrack_bridge_seam_code import SEAM_CODES
        for name, c in SEAM_CODES.items():
            with self.subTest(code=name):
                # Stabilizers commute, and leave 1 logical qubit. (No code here has redundant checks.)
                for x in c["x_checks"]:
                    for z in c["z_checks"]:
                        self.assertEqual(len(set(x) & set(z)) % 2, 0)
                self.assertEqual(c["n"] - len(c["x_checks"]) - len(c["z_checks"]), 1)
                # The fold stays in the block's own patch, and the operators that it takes to Z0 and X0 are logical.
                x, z = {0}, {0}
                for control, target in c["fold"][::-1]:
                    self.assertFalse({control, target} & set(c["guests"]))
                    x ^= {target} if control in x else set()
                    z ^= {control} if target in z else set()
                self.assertTrue(all(len(x & set(s)) % 2 == 0 for s in c["z_checks"]))
                self.assertTrue(all(len(z & set(s)) % 2 == 0 for s in c["x_checks"]))

    def test_all_seam_codes_correct_guests(self):
        from itertools import product
        from pyqrack import Pauli, QrackBridge
        from qiskit.circuit.library import CXGate, HGate
        from qiskit.providers.qrack.backends.qrack_bridge_seam_code import SEAM_CODES, SeamCodedBridge
        for name, c in SEAM_CODES.items():
            for damage in product("mxyz", repeat=len(c["guests"])):
                with self.subTest(code=name, damage=damage):
                    width = 2 + SeamCodedBridge.overhead(name, 2, False)
                    bridge = QrackBridge(2 * width, max_bonds=8, patches=2, seed=5, is_gpu=False)
                    coded = SeamCodedBridge(bridge, [range(0, 2), range(2, 4)], width, 2, False, name)
                    coded.apply(HGate(), [0])
                    coded.apply(CXGate(), [0, 3])
                    self.assertEqual(coded.corrections, 0)
                    for block in coded.blocks.values():
                        for g, d in zip(c["guests"], damage):
                            getattr(bridge, d)(block[g])
                    coded.correct(0, 1)
                    for basis in (Pauli.PauliX, Pauli.PauliZ):
                        self.assertAlmostEqual(coded.pauli_expectation([0, 3], [basis] * 2), 1, places=3)

    def test_measured_subset_and_registers(self):
        qc = QuantumCircuit(8, 3)
        qc.x(5)
        qc.swap(5, 0)
        qc.cx(0, 7)
        qc.measure(7, 2)
        qc.measure(0, 0)
        self.assertEqual(self.backend().run(qc, shots=10).result().get_counts(), {"101": 10})

    def test_mid_circuit_measurement(self):
        qc = QuantumCircuit(8, 2)
        qc.h(0)
        qc.measure(0, 0)
        qc.cx(0, 7)
        qc.measure(7, 1)
        self.assertLessEqual(set(self.backend().run(qc, shots=40).result().get_counts()), {"00", "11"})

    def test_mapping_saves_fidelity(self):
        # Neighbors on a line, scattered over the patches
        n, order = 16, random.Random(3).sample(range(16), 16)
        r, qc = random.Random(4), QuantumCircuit(16)
        for d in range(6):
            for q in range(n):
                qc.u(r.uniform(-3, 3), r.uniform(-3, 3), r.uniform(-3, 3), q)
            for i in range(d % 2, n - 1, 2):
                qc.cz(order[i], order[i + 1])
        f = [
            self.backend(n_qubits=n, max_bonds=2, auto_map=m).run(qc, shots=0).result().results[0]
            .metadata["fidelity_estimate"] for m in (True, False)
        ]
        self.assertGreater(f[0], 0.99)
        self.assertLess(f[1], 0.8)


if __name__ == "__main__":
    unittest.main()
