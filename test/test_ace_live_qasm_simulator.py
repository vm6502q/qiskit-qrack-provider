# Tests for AceLiveQasmSimulator
#
# By (Anthropic) Claude and Dan Strano
import math
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import (
    CHGate, CPhaseGate, CRXGate, CRYGate, CRZGate, CXGate, CYGate, CZGate, DCXGate, PhaseGate, RGate, RXGate, RYGate,
    RZGate, RZZGate, SGate, SXGate, SXdgGate, SdgGate, SwapGate, TGate, TdgGate, UGate, iSwapGate,
)
from qiskit.primitives import BackendEstimatorV2, BackendSamplerV2
from qiskit.quantum_info import SparsePauliOp, Statevector

from qiskit.providers.qrack import AceQasmSimulator, QasmSimulator, Qrack as QrackProvider

AceLiveQasmSimulator = pytest.importorskip("qiskit.providers.qrack").AceLiveQasmSimulator
if AceLiveQasmSimulator is None:
    pytest.skip("pyqrack doesn't have QrackAceLiveBackend", allow_module_level=True)


def small(**kwargs):
    """2 patches of 3 qubits: [0, 1, 2] and [3, 4, 5]"""
    opts = dict(n_qubits=6, row_length=6, long_range_columns=2, max_bonds=6, is_gpu=False)
    opts.update(kwargs)
    return AceLiveQasmSimulator(**opts)


def tvd(counts, qc, shots):
    p = Statevector(qc.remove_final_measurements(inplace=False)).probabilities_dict()
    return sum(abs(counts.get(k, 0) / shots - p.get(k, 0)) for k in set(counts) | set(p)) / 2


def random_circuit(n, depth, seed):
    rng = random.Random(seed)
    qc = QuantumCircuit(n)
    for _ in range(depth):
        for i in range(n):
            qc.u(*(rng.uniform(0, 2 * math.pi) for _ in range(3)), i)
        x = list(range(n))
        rng.shuffle(x)
        for a, b in zip(x[::2], x[1::2]):
            t = rng.uniform(0, 2 * math.pi)
            qc.append(rng.choice([CXGate(), CZGate(), CPhaseGate(t), RZZGate(t), CRYGate(t), iSwapGate()]), [a, b])
    return qc


def test_provider_and_topology():
    assert "ace_live_qasm_simulator" in [b.name for b in QrackProvider.backends()]
    be = AceLiveQasmSimulator()
    assert be.num_qubits == be.target.num_qubits == 40
    assert [len(p) for p in be.get_patches()] == [20, 20]
    assert small().get_patches() == [[0, 1, 2], [3, 4, 5]]
    assert set(small(coupling_map=[(0, 1), (1, 0)]).target["cx"]) == {(0, 1), (1, 0)}


@pytest.mark.parametrize("pair", [(0, 1), (0, 5), (5, 0)])
@pytest.mark.parametrize("gate", [
    CXGate(), CYGate(), CZGate(), CHGate(), SwapGate(), iSwapGate(), DCXGate(), CPhaseGate(0.7), CRXGate(0.7),
    CRYGate(0.7), CRZGate(0.7), RZZGate(0.7), SGate(), SdgGate(), SXGate(), SXdgGate(), TGate(), TdgGate(),
    PhaseGate(0.7), RGate(0.7, 0.4), RXGate(0.7), RYGate(0.7), RZGate(0.7), UGate(0.7, 0.4, 0.3),
], ids=lambda g: g.name)
def test_gates_against_statevector(gate, pair):
    # Check expectation values of every Pauli string on the pair, on an entangled input state
    be = small()
    qc = QuantumCircuit(6)
    for i in range(6):
        qc.u(0.4 + i, 0.3 * i, 0.9, i)
    qc.cx(1, 0)
    qc.cx(4, 5)
    qc.append(gate, pair[: gate.num_qubits])
    be.run(qc, shots=1)
    sv = Statevector(qc)
    assert be._sim.truncations == 0
    for a in range(4):
        for b in range(4):
            if a or b:
                label = ["I"] * 6
                label[5 - pair[0]], label[5 - pair[1]] = "IXYZ"[a], "IXYZ"[b]
                expected = sv.expectation_value(SparsePauliOp("".join(label))).real
                # Pauli enum values of pyqrack: I=0, X=1, Z=2, Y=3
                got = be._sim.pauli_expectation(list(pair), [(0, 1, 3, 2)[a], (0, 1, 3, 2)[b]])
                assert abs(got - expected) < 2e-3, "".join(label)


@pytest.mark.parametrize("seed", range(6))
def test_random_circuits_sample_correctly(seed):
    be = small()
    qc = random_circuit(6, 2, seed)
    qc.measure_all()
    shots = 20000
    result = be.run(transpile(qc, be), shots=shots).result()
    counts = result.get_counts()
    assert sum(counts.values()) == shots
    assert result.results[0].header["truncations"] == 0
    # (The statistical floor is about 0.02, for 64 outcomes.)
    assert tvd(counts, qc, shots) < 0.05


def test_transpile_keeps_native_diagonal_gates():
    be = small()
    qc = QuantumCircuit(6)
    for i in range(6):
        qc.h(i)
        for j in range(i + 1, 6):
            qc.cp(math.pi / (1 << (j - i)), i, j)
    ops = transpile(qc, be).count_ops()
    assert ops["cp"] == 15 and "cx" not in ops


@pytest.mark.parametrize("level", range(4))
def test_transpile_keeps_qubits_in_their_patches(level):
    be = small()
    for seed in range(5):
        qc = QuantumCircuit(6)
        for a, b in ((0, 1), (3, 4), (1, 2), (4, 5), (2, 3)):
            qc.u(0.3 + seed, 0.2, 0.1, a)
            qc.append(CXGate() if seed % 2 else iSwapGate(), [a, b])
        t = transpile(qc, be, optimization_level=level, seed_transpiler=seed)
        assert t.layout is None or t.layout.initial_index_layout(filter_ancillas=True) == list(range(6))


def test_ghz_across_many_crossings():
    # In this order, the circuit crosses the seam 11 times, but it only ever needs 1 bond.
    n = 24
    be = AceLiveQasmSimulator(n_qubits=n, row_length=4, long_range_columns=1, long_range_rows=5, is_gpu=False)
    assert len(be.get_patches()) == 2
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure_all()
    shots = 2000
    result = be.run(transpile(qc, be), shots=shots).result()
    counts = result.get_counts()
    assert set(counts) == {"0" * n, "1" * n}
    # (6 standard deviations are about 134, for independent shots.)
    assert abs(counts["0" * n] - shots / 2) < 200
    assert result.results[0].header["truncations"] == 0


@pytest.mark.parametrize("cls", [AceLiveQasmSimulator, AceQasmSimulator, QasmSimulator])
def test_memory_format(cls):
    be = small() if cls is AceLiveQasmSimulator else cls()
    qc = QuantumCircuit(2, 2)
    qc.x(1)
    qc.measure([0, 1], [0, 1])
    assert be.run(qc, shots=3, is_gpu=False).result().get_memory() == ["10"] * 3


def test_truncation_is_reported():
    be = small(max_bonds=1)
    result = be.run(random_circuit(6, 4, 1).measure_all(inplace=False), shots=16).result()
    assert result.results[0].header["truncations"] > 0


def test_mid_circuit_measurement_and_reset():
    be = small()
    qc = QuantumCircuit(6, 3)
    qc.h(0)
    qc.cx(0, 5)
    qc.measure(0, 0)
    qc.reset(0)
    qc.cx(5, 1)
    qc.measure([5, 0, 1], [1, 2, 2])
    assert set(be.run(qc, shots=64).result().get_counts()) == {"000", "111"}


def test_smaller_circuits_batches_and_partial_measurement():
    be = small()
    a = QuantumCircuit(2, 1)
    a.x(1)
    a.measure(1, 0)
    b = QuantumCircuit(3, 3)
    b.x(2)
    b.measure([0, 1, 2], [2, 1, 0])
    result = be.run([a, b], shots=10).result()
    assert result.get_counts(0) == {"1": 10}
    assert result.get_counts(1) == {"001": 10}
    assert be.num_qubits == be.target.num_qubits == 6


def test_primitives():
    be = small()
    bell = QuantumCircuit(6)
    bell.h(0)
    bell.cx(0, 5)
    ops = [SparsePauliOp(s) for s in ("XIIIIX", "ZIIIIZ", "YIIIIY")]
    values = BackendEstimatorV2(backend=be).run([(bell, ops)], precision=0.03).result()[0].data.evs
    assert np.allclose(values, [1, 1, -1], atol=1e-6)
    bell.measure_all()
    counts = BackendSamplerV2(backend=be).run([bell], shots=500).result()[0].data.meas.get_counts()
    assert set(counts) == {"000000", "100001"}


def test_rejects_bad_input():
    with pytest.raises(AttributeError):
        small(is_torus=True)
    with pytest.raises(Exception):
        small().run(QuantumCircuit(7), shots=1)
    with pytest.raises(Exception):
        small().run(QuantumCircuit(6), n_qubits=8)


def test_ace_target_survives_smaller_circuit():
    be = AceQasmSimulator(n_qubits=6, long_range_columns=2, long_range_rows=1, is_gpu=False)
    qc = QuantumCircuit(2, 1)
    qc.x(0)
    qc.measure(0, 0)
    assert be.run(qc, shots=4).result().get_counts() == {"1": 4}
    assert be.target.num_qubits == 6
