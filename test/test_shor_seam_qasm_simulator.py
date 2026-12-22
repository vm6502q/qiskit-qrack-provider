# Tests for ShorSeamQasmSimulator (and a shot-loop regression shared with AceQasmSimulator)
#
# By (Anthropic) Claude and Dan Strano
import math

import pytest
from qiskit import QuantumCircuit, transpile
from pyqrack.qrack_system import Qrack

from qiskit.providers.qrack import AceQasmSimulator, Qrack as QrackProvider
from qiskit.providers.qrack import ShorSeamQasmSimulator, size_bulk_qubits

GIB = 1 << 30


def test_default_sizing_16gb_4_patches():
    bulk, q, nbytes = size_bulk_qubits()
    amp = 2 * (1 << Qrack.fppow) // 8
    assert nbytes == amp << q
    # one patch strictly inside a ~4 GB allocation segment; 4 patches x (original + per-shot clone) inside 16 GB
    assert nbytes < 4 * GIB and 4 * 2 * nbytes < 16 * GIB
    # ...and one more qubit would break a limit
    assert not ((amp << (q + 1)) < 4 * GIB and 4 * 2 * (amp << (q + 1)) < 16 * GIB)
    assert bulk == q - 18  # 2x2 grid: each patch holds 2 seams x 9 code qubits
    be = ShorSeamQasmSimulator(is_gpu=False)
    assert be.get_bulk_qubits() == bulk
    assert be.num_qubits == 4 * bulk + 4
    if Qrack.fppow == 5:
        assert (bulk, be.num_qubits) == (9, 40)


def test_coupling_map_excludes_shadow_only_couplers():
    be = ShorSeamQasmSimulator(is_gpu=False)
    b = be.get_bulk_qubits()
    nb = 4 * b
    cm = set(be.get_logical_coupling_map())
    seams = be.get_seams()
    for x, y in cm:
        px = {x // b} if x < nb else set(seams[x - nb][:2])
        py = {y // b} if y < nb else set(seams[y - nb][:2])
        assert px & py  # every coupler shares a patch (a real gate exists there)
    for x in range(nb):
        for y in range(nb):
            if x != y:
                assert ((x, y) in cm) == (x // b == y // b)
    # user-supplied map: shadow-only pairs are dropped
    u = ShorSeamQasmSimulator(is_gpu=False, coupling_map=[(0, 1), (0, b), (0, nb), (nb, nb + 1)])
    kept = set(u.get_logical_coupling_map())
    assert (0, 1) in kept and (0, b) not in kept
    tgt = u.target
    assert set(tgt["cx"].keys()) == kept


def test_provider_lists_backend():
    assert "shor_seam_qasm_simulator" in [b.name for b in QrackProvider.backends()]


def test_routed_transfer_to_diagonal_patch():
    be = ShorSeamQasmSimulator(is_gpu=False)
    b = be.get_bulk_qubits()
    far = 3 * b  # first bulk qubit of patch 3, diagonal to patch 0 (no corner seam exists)
    qc = QuantumCircuit(be.num_qubits, 2)
    qc.x(0)
    qc.ry(1.2, 1)
    qc.swap(0, far)
    qc.swap(1, far + 1)
    qc.measure([far, far + 1], [0, 1])
    t = transpile(qc, target=be.target, optimization_level=1, seed_transpiler=1)
    counts = be.run(t, shots=256).result().get_counts()
    assert all(k[1] == "1" for k in counts)
    p1 = sum(v for k, v in counts.items() if k[0] == "1") / 256
    assert abs(p1 - math.sin(0.6) ** 2) < 0.12


def test_mid_circuit_measurement_keeps_first_instruction():
    small = ShorSeamQasmSimulator(patch_grid=(2,), bulk_qubits=2, is_gpu=False)
    qc = QuantumCircuit(5, 3)
    qc.h(0)
    qc.measure(0, 0)
    qc.cx(0, 4)
    qc.cx(4, 2)  # bit 0 crosses the seam into patch 1
    qc.measure(2, 1)
    qc.x(3)
    qc.measure(3, 2)
    counts = small.run(qc, shots=64).result().get_counts()
    assert set(counts) == {"100", "111"}


def test_ace_mid_circuit_and_noise_keep_first_instruction():
    be = AceQasmSimulator(n_qubits=6, long_range_columns=2, long_range_rows=1, is_gpu=False)
    qc = QuantumCircuit(6, 2)
    qc.h(0)
    qc.measure(0, 0)
    qc.x(1)
    qc.measure(1, 1)
    assert set(be.run(qc, shots=64).result().get_counts()) == {"10", "11"}
    qc = QuantumCircuit(6, 1)
    qc.x(0)
    qc.measure(0, 0)
    assert be.run(qc, shots=8, noise=0.0001).result().get_counts() == {"1": 8}


def test_rejects_too_many_qubits_and_bad_option():
    small = ShorSeamQasmSimulator(patch_grid=(2,), bulk_qubits=1, is_gpu=False)
    with pytest.raises(Exception):
        small.run(QuantumCircuit(small.num_qubits + 1), shots=1).result()
    with pytest.raises(AttributeError):
        ShorSeamQasmSimulator(long_range_rows=3)
