# Tests for if_test / if_else classical control flow on QStabilizerQasmSimulator (issue #14).
import math

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.classical import expr
from qiskit.providers.qrack import QrackError
from qiskit.providers.qrack.backends import QStabilizerQasmSimulator

SHOTS = 256


def counts(qc, shots=SHOTS):
    return QStabilizerQasmSimulator(shots=shots).run(qc).result().get_counts()


def test_clbit_feed_forward_copies_random_bit():
    # Measure |+>, then flip qubit 1 iff the outcome was 1: clbits must always agree.
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    qc.measure(1, 1)
    c = counts(qc)
    assert set(c) <= {"00", "11"}
    assert len(c) == 2  # both branches occur (p(miss) = 2 * 2**-256)
    assert sum(c.values()) == SHOTS


def test_active_reset_by_feed_forward():
    qc = QuantumCircuit(1, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], True)):
        qc.x(0)
    qc.measure(0, 1)
    c = counts(qc)
    assert all(k[0] == "0" for k in c)  # clbit 1 (leftmost) is always 0


def test_else_branch():
    qc = QuantumCircuit(3, 3)
    qc.measure(0, 0)  # deterministically 0
    with qc.if_test((qc.clbits[0], 1)) as else_:
        qc.x(1)
    with else_:
        qc.x(2)
    qc.measure([1, 2], [1, 2])
    assert counts(qc) == {"100": SHOTS}


def test_register_conditions_tuple_and_expr():
    qr = QuantumRegister(3)
    cr = ClassicalRegister(2, "c")
    out = ClassicalRegister(2, "out")
    qc = QuantumCircuit(qr, cr, out)
    qc.x(0)  # cr = 0b01 = 1
    qc.measure([0, 1], cr)
    with qc.if_test((cr, 1)):
        qc.x(2)
    with qc.if_test(expr.equal(cr, 3)):
        qc.x(1)  # not taken
    qc.measure([2, 1], out)
    # Qiskit prints registers high-to-low: "out c"
    assert counts(qc) == {"01 01": SHOTS}


def test_nested_and_expression_operators():
    cr = ClassicalRegister(3, "c")
    flag = ClassicalRegister(4, "f")
    qc = QuantumCircuit(QuantumRegister(7), cr, flag)
    qc.x(0)
    qc.x(2)
    qc.measure([0, 1, 2], cr)  # c = 0b101 = 5
    with qc.if_test(expr.logic_and(cr[0], expr.logic_not(cr[1]))):
        with qc.if_test(expr.less(cr, 6)):
            qc.x(3)  # taken
    with qc.if_test(expr.equal(expr.bit_and(cr, 4), 4)):
        qc.x(4)  # taken
    with qc.if_test(expr.not_equal(expr.bit_not(cr), 2)):
        qc.x(5)  # ~5 & 7 = 2 -> not taken
    with qc.if_test(expr.logic_or(cr[1], expr.greater_equal(cr, 5))):
        qc.x(6)  # taken
    qc.measure([3, 4, 5, 6], flag)
    assert counts(qc) == {"1011 101": SHOTS}


def test_body_qubits_and_clbits_are_positional():
    # The body acts on qubit 3 and writes clbit 3 of the outer circuit, and the
    # condition reads a clbit written earlier in the same shot.
    qc = QuantumCircuit(4, 4)
    qc.x(1)
    qc.measure(1, 1)
    with qc.if_test((qc.clbits[1], 1)):
        qc.h(3)
        qc.s(3)
        qc.s(3)
        qc.h(3)  # H Z H = X
        qc.measure(3, 3)
    assert counts(qc) == {"1010": SHOTS}


def test_measurement_inside_branch_drives_later_branch():
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.measure(0, 1)  # writes clbit 1 = 1 inside the branch
    with qc.if_test((qc.clbits[1], 1)):
        qc.x(0)
    qc.measure(0, 0)  # qubit 0 flipped back to 0
    assert counts(qc) == {"10": SHOTS}


def test_non_clifford_body_runs():
    # rz(pi) is Clifford-exact; t*t = s is the stochastic path. Body: H S S H = X.
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.h(1)
        qc.rz(math.pi, 1)
        qc.h(1)
    qc.measure(1, 1)
    assert counts(qc) == {"11": SHOTS}


def test_transpile_to_backend_target_keeps_if_else():
    be = QStabilizerQasmSimulator(shots=SHOTS)
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.cx(0, 1)
        qc.x(0)
    qc.measure([0, 1], [0, 1])
    tqc = transpile(qc, be, optimization_level=0)
    assert "if_else" in tqc.count_ops()
    c = be.run(tqc).result().get_counts()
    # Outcome 1 on qubit 0 -> cx flips qubit 1, then x resets qubit 0: "10".
    assert set(c) == {"00", "10"}


def test_unsupported_control_flow_raises():
    qc = QuantumCircuit(1, 1)
    with qc.for_loop(range(2)):
        qc.x(0)
    qc.measure(0, 0)
    with pytest.raises(QrackError, match="for_loop"):
        counts(qc)
