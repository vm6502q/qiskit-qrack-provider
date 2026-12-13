# Based on and adapted from the AceQasmSimulator pattern in this same
# provider (itself adapted from
# https://github.com/Qiskit/qiskit-qcgpu-provider/blob/master/qiskit_qcgpu_provider/qasm_simulator.py).
#
# Unlike AceQasmSimulator, this backend has NO sample-measure shortcut:
# every shot rebuilds a fresh QrackStabilizer and re-runs the ENTIRE
# circuit from the top, because the stochastic rounding decisions inside
# every t/tdg/rz gate are what make weak simulation statistically valid
# in the first place -- reusing a single execution's state across
# multiple "shots" would silently collapse that into one fixed stochastic
# trajectory sampled repeatedly, not independent draws.

import uuid
import time
import math
from datetime import datetime
from collections import Counter

from ..version import __version__
from ..qrackjob import QrackJob
from ..qrackerror import QrackError
from pyqrack import QrackStabilizer, Pauli

from qiskit.providers.backend import BackendV2
from qiskit.result import Result
from qiskit.result.models import ExperimentResult, ExperimentResultData
from qiskit.providers.options import Options
from qiskit.transpiler import Target, InstructionProperties
from qiskit.circuit.quantumcircuit import QuantumCircuit
from qiskit.circuit import Clbit, ClassicalRegister, Parameter, IfElseOp
from qiskit.circuit.classical import expr, types

from qiskit.circuit.library import (
    IGate, RZGate,
    XGate, YGate, ZGate, HGate,
    SGate, SdgGate, TGate, TdgGate, SXGate, SXdgGate,
    CXGate, CYGate, CZGate, SwapGate, iSwapGate,
    Measure, Reset,
)

from .qstabilizer_noise import create_noise_model, insert_rz_errors, T_ERROR_PROBABILITY, TDG_ERROR_PROBABILITY


# Control-flow ops other than if_else (and box, which is inlined) are not
# supported yet; they get a clear error rather than "unrecognized operation".
_UNSUPPORTED_CONTROL_FLOW = frozenset(
    ("while_loop", "for_loop", "switch_case", "break_loop", "continue_loop")
)


def _uint_mask(ty):
    return (1 << ty.width) - 1 if isinstance(ty, types.Uint) else None


def _compile_expr(circuit, node, cmap):
    """Compile a classical Expr into a closure of the outer classical memory
    (an int, bit i = outer clbit i). Bool-typed nodes return bool; Uint-typed
    nodes return a non-negative int masked to their width."""
    if isinstance(node, expr.Value):
        value = node.value
        return lambda mem: value

    if isinstance(node, expr.Var):
        var = node.var
        if isinstance(var, Clbit):
            idx = cmap[circuit.find_bit(var).index]
            return lambda mem: bool((mem >> idx) & 1)
        if isinstance(var, ClassicalRegister):
            idxs = [cmap[circuit.find_bit(b).index] for b in var]

            def reg_value(mem):
                v = 0
                for i, idx in enumerate(idxs):
                    v |= ((mem >> idx) & 1) << i
                return v

            return reg_value
        raise QrackError(
            "qstabilizer_qasm_simulator supports if_test conditions on clbits and "
            "classical registers only, not standalone classical variables (%r)." % (var,)
        )

    if isinstance(node, expr.Index):
        target = _compile_expr(circuit, node.target, cmap)
        index = _compile_expr(circuit, node.index, cmap)
        return lambda mem: bool((target(mem) >> index(mem)) & 1)

    if isinstance(node, expr.Cast):
        operand = _compile_expr(circuit, node.operand, cmap)
        if isinstance(node.type, types.Bool):
            return lambda mem: bool(operand(mem))
        mask = _uint_mask(node.type)
        if mask is not None:
            return lambda mem: int(operand(mem)) & mask
        raise QrackError("Unsupported cast target type in if_test condition: %r" % (node.type,))

    if isinstance(node, expr.Unary):
        operand = _compile_expr(circuit, node.operand, cmap)
        op = node.op
        if op == expr.Unary.Op.LOGIC_NOT:
            return lambda mem: not operand(mem)
        if op == expr.Unary.Op.BIT_NOT:
            if isinstance(node.type, types.Bool):
                return lambda mem: not operand(mem)
            mask = _uint_mask(node.type)
            return lambda mem: (~operand(mem)) & mask
        raise QrackError("Unsupported unary operator in if_test condition: %s" % op.name)

    if isinstance(node, expr.Binary):
        left = _compile_expr(circuit, node.left, cmap)
        right = _compile_expr(circuit, node.right, cmap)
        Op = expr.Binary.Op
        op = node.op
        if op == Op.LOGIC_AND:
            return lambda mem: bool(left(mem)) and bool(right(mem))
        if op == Op.LOGIC_OR:
            return lambda mem: bool(left(mem)) or bool(right(mem))
        comparisons = {
            Op.EQUAL: lambda a, b: a == b,
            Op.NOT_EQUAL: lambda a, b: a != b,
            Op.LESS: lambda a, b: a < b,
            Op.LESS_EQUAL: lambda a, b: a <= b,
            Op.GREATER: lambda a, b: a > b,
            Op.GREATER_EQUAL: lambda a, b: a >= b,
        }
        if op in comparisons:
            fn = comparisons[op]
            return lambda mem: fn(int(left(mem)), int(right(mem)))
        bitwise = {
            Op.BIT_AND: lambda a, b: a & b,
            Op.BIT_OR: lambda a, b: a | b,
            Op.BIT_XOR: lambda a, b: a ^ b,
            Op.SHIFT_LEFT: lambda a, b: a << b,
            Op.SHIFT_RIGHT: lambda a, b: a >> b,
        }
        if op in bitwise:
            fn = bitwise[op]
            if isinstance(node.type, types.Bool):
                return lambda mem: bool(fn(int(left(mem)), int(right(mem))))
            mask = _uint_mask(node.type)
            return lambda mem: fn(int(left(mem)), int(right(mem))) & mask
        raise QrackError("Unsupported binary operator in if_test condition: %s" % op.name)

    raise QrackError("Unsupported expression in if_test condition: %r" % (node,))


def _compile_condition(circuit, condition, cmap):
    """Compile an if_else (or legacy c_if) condition -- a (Clbit, value) or
    (ClassicalRegister, value) tuple, or a Bool-typed classical Expr -- into a
    predicate on the outer classical memory. Register values are
    little-endian over the register's bits, as in Qiskit."""
    if isinstance(condition, expr.Expr):
        fn = _compile_expr(circuit, condition, cmap)
        return lambda mem: bool(fn(mem))

    target, value = condition
    if isinstance(target, Clbit):
        idx = cmap[circuit.find_bit(target).index]
        want = int(bool(value))
        return lambda mem: ((mem >> idx) & 1) == want
    if isinstance(target, ClassicalRegister):
        reg = _compile_expr(circuit, expr.Var(target, types.Uint(target.size)), cmap)
        want = int(value)
        return lambda mem: reg(mem) == want
    raise QrackError("Unrecognized condition target: %r" % (target,))


class QStabilizerQasmSimulator(BackendV2):
    """
    Near-Clifford weak-simulation backend on QrackStabilizer.

    Every qubit has an identical error profile on every non-Clifford gate
    (t/tdg: p=0.5 exactly; generic rz(theta): p=2*|reduced angle|/pi),
    and connectivity is full -- there is no boundary/bulk asymmetry the
    way there is for QrackAceBackend, so the Target and noise model here
    are considerably simpler.
    """

    DEFAULT_OPTIONS = {
        'method': 'stabilizer',
        "n_qubits": 32,
        "shots": 1024,
    }

    # Matches QrackStabilizer.get_qiskit_basis_gates()
    BASIS_GATES = [
        "id", "rz", "t", "tdg",
        "h", "x", "y", "z", "s", "sdg", "sx", "sxdg",
        "cx", "cy", "cz", "swap", "iswap", "reset", "measure",
        "if_else",
    ]

    max_circuits = None

    def __init__(self, provider=None, **fields):
        for field in fields:
            if field not in self.DEFAULT_OPTIONS:
                raise AttributeError(
                    "Options field %s is not valid for this backend" % field
                )

        super().__init__(
            provider=provider,
            name="qstabilizer_qasm_simulator",
            description="Near-Clifford weak-simulation qasm simulator on QrackStabilizer",
            backend_version=__version__,
        )

        self._options = self._default_options()
        if fields:
            self._options.update_options(**fields)

        self._number_of_qubits = self._options.get("n_qubits")
        self._target = None
        self._noise_model = create_noise_model(self._number_of_qubits)

    @classmethod
    def _default_options(cls):
        opts = Options()
        opts.update_options(**cls.DEFAULT_OPTIONS)
        return opts

    def get_noise_model(self):
        """Aer NoiseModel for t/tdg (fixed-angle gates). For circuits
        containing generic rz(theta), use insert_rz_errors(circuit)
        directly instead of (or alongside) this noise model -- rz's
        continuously angle-dependent error can't be expressed via Aer's
        per-(gate name, qubit) dispatch. Build/run any circuit using this
        noise model with optimization_level=0: standard transpiler
        optimization will otherwise remove t/tdg/rz instances it judges
        redundant, silently dropping the very gates the noise model
        depends on."""
        return self._noise_model

    @property
    def coupling_map(self):
        return None  # full connectivity

    @property
    def target(self):
        if self._target is not None:
            return self._target

        n = self._number_of_qubits
        tgt = Target(num_qubits=n, description=self.description)
        theta = Parameter("theta")

        # Uniform, zero-error single-qubit Clifford gates (exact
        # stabilizer operations; verified 2-qubit Cliffords are exact
        # too -- see below).
        all_1q = {(q,): InstructionProperties(error=0.0) for q in range(n)}
        tgt.add_instruction(IGate(), all_1q)
        tgt.add_instruction(HGate(), all_1q)
        tgt.add_instruction(XGate(), all_1q)
        tgt.add_instruction(YGate(), all_1q)
        tgt.add_instruction(ZGate(), all_1q)
        tgt.add_instruction(SGate(), all_1q)
        tgt.add_instruction(SdgGate(), all_1q)
        tgt.add_instruction(SXGate(), all_1q)
        tgt.add_instruction(SXdgGate(), all_1q)

        # Non-Clifford, uniform error: t/tdg fixed at p=0.5 exactly
        # (both sit exactly at the quadrant boundary). rz(theta) has no
        # single closed-form error here since InstructionProperties
        # can't carry a per-instance angle parameter -- report the
        # WORST-CASE rate (0.5, same boundary case as t/tdg) as a
        # conservative hint; use rz_error_probability(theta) from
        # qstabilizer_noise directly for the exact, angle-specific rate.
        t_props = {(q,): InstructionProperties(error=T_ERROR_PROBABILITY) for q in range(n)}
        tdg_props = {(q,): InstructionProperties(error=TDG_ERROR_PROBABILITY) for q in range(n)}
        rz_props = {(q,): InstructionProperties(error=0.5) for q in range(n)}
        tgt.add_instruction(TGate(), t_props)
        tgt.add_instruction(TdgGate(), tdg_props)
        tgt.add_instruction(RZGate(theta), rz_props)

        # Two-qubit gates: full connectivity, zero error (verified: 0/300
        # mismatches against an exact reference for a Bell-pair cx --
        # cx/cy/cz/swap/iswap never touch the stochastic buffer at all).
        pair_props = {
            (a, b): InstructionProperties(error=0.0)
            for a in range(n) for b in range(n) if a != b
        }
        tgt.add_instruction(CXGate(), pair_props)
        tgt.add_instruction(CYGate(), pair_props)
        tgt.add_instruction(CZGate(), pair_props)
        tgt.add_instruction(SwapGate(), pair_props)
        tgt.add_instruction(iSwapGate(), pair_props)

        tgt.add_instruction(Measure(), {(q,): InstructionProperties() for q in range(n)})
        tgt.add_instruction(Reset(), {(q,): InstructionProperties() for q in range(n)})

        # Classical control flow: if_test/if_else (nested, with or without an
        # else branch; conditions on clbits, registers, or classical Exprs).
        tgt.add_instruction(IfElseOp, name="if_else")

        self._target = tgt
        return self._target

    def run(self, run_input, **options):
        opts = dict(self._options._fields)
        opts.update(options)
        self._shots = opts.get("shots", 1024)

        job_id = str(uuid.uuid4())
        job = QrackJob(
            self, job_id,
            self._run_job(job_id, run_input),
            run_input,
        )
        return job

    def _run_job(self, job_id, run_input):
        if isinstance(run_input, QuantumCircuit):
            experiments = [run_input]
        elif isinstance(run_input, list):
            experiments = run_input
        else:
            raise QrackError("Unrecognized run_input type: %s" % type(run_input))

        results = [self._run_experiment(experiment) for experiment in experiments]

        return Result(
            backend_name=self.name,
            backend_version=self.backend_version,
            job_id=job_id,
            success=True,
            results=results,
            date=datetime.now(),
            status="COMPLETED",
            header={},
        )

    def _run_experiment(self, experiment):
        """Run one QuantumCircuit. Every shot is a fresh, independent,
        full top-to-bottom execution -- see the module-level note on why
        this is mandatory for QrackStabilizer specifically, unlike
        QrackAceBackend's sample-measure shortcut."""
        if not isinstance(experiment, QuantumCircuit):
            raise QrackError("run_input must be a QuantumCircuit.")

        self._number_of_qubits = len(experiment.qubits)
        self._number_of_clbits = len(experiment.clbits)

        instructions = self._compile(
            experiment, experiment.data,
            list(range(self._number_of_qubits)),
            list(range(self._number_of_clbits)),
        )

        data = []
        for _ in range(self._shots):
            self._sim = QrackStabilizer(self._number_of_qubits)
            self._classical_memory = 0
            for op in instructions:
                self._apply_op(op)
            data.append(bin(self._classical_memory)[2:].zfill(self._number_of_clbits))

        counts = dict(Counter(data))
        hex_counts = {"0x%x" % int(k, 2): v for k, v in counts.items()}

        return ExperimentResult(
            shots=self._shots,
            success=True,
            data=ExperimentResultData(counts=hex_counts, memory=data),
            status="DONE",
            header={"name": experiment.name,
                    "n_qubits": self._number_of_qubits,
                    "creg_sizes": [[r.name, r.size] for r in experiment.cregs],
                    "memory_slots": self._number_of_clbits},
        )

    def _compile(self, circuit, data, qmap, cmap):
        """Flatten `data` (instructions of `circuit`) into op dicts over the
        OUTER circuit's qubit and clbit indices. qmap/cmap map `circuit`'s own
        indices to outer ones; a control-flow block's qubits and clbits are
        positional over its instruction's qubits and clbits, so recursion
        just passes those down. if_else bodies are compiled once here and
        branched on per shot, against that shot's classical memory."""
        instructions = []
        for datum in data:
            op = datum.operation
            name = op.name
            qubits = [qmap[circuit.find_bit(q).index] for q in datum.qubits]
            clbits = [cmap[circuit.find_bit(c).index] for c in datum.clbits]

            if name == "if_else":
                blocks = op.blocks
                instructions.append({
                    "name": "if_else",
                    "predicate": _compile_condition(circuit, op.condition, cmap),
                    "true_body": self._compile(blocks[0], blocks[0].data, qubits, clbits),
                    "false_body": (
                        self._compile(blocks[1], blocks[1].data, qubits, clbits)
                        if len(blocks) > 1 and blocks[1] is not None else []
                    ),
                })
                continue

            if name == "box":
                body = op.blocks[0]
                instructions.extend(self._compile(body, body.data, qubits, clbits))
                continue

            if name in _UNSUPPORTED_CONTROL_FLOW:
                raise QrackError(
                    '%s supports if_test/if_else control flow, but not "%s".' % (self.name, name)
                )

            # Legacy c_if (Qiskit < 2.0 only; the attribute no longer exists
            # on Qiskit 2.x instructions).
            predicate = None
            try:
                condition = getattr(op, "condition", None)
            except Exception:
                condition = None
            if condition is not None:
                predicate = _compile_condition(circuit, condition, cmap)

            instructions.append({
                "name": name,
                "qubits": qubits,
                "memory": clbits,
                "predicate": predicate,
                "params": list(op.params),
            })

        return instructions

    def _apply_op(self, operation):
        name = operation["name"]

        if name in ("id", "barrier", "delay"):
            return

        if name == "if_else":
            taken = operation["predicate"](self._classical_memory)
            for op in operation["true_body"] if taken else operation["false_body"]:
                self._apply_op(op)
            return

        predicate = operation.get("predicate")
        if predicate is not None and not predicate(self._classical_memory):
            return

        qubits = operation["qubits"]
        params = operation["params"]

        if name == "rz":
            self._sim.r(Pauli.PauliZ, float(params[0]), qubits[0])
        elif name == "h":
            self._sim.h(qubits[0])
        elif name == "x":
            self._sim.x(qubits[0])
        elif name == "y":
            self._sim.y(qubits[0])
        elif name == "z":
            self._sim.z(qubits[0])
        elif name == "s":
            self._sim.s(qubits[0])
        elif name == "sdg":
            self._sim.adjs(qubits[0])
        elif name == "sx":
            self._sim.sx(qubits[0])
        elif name == "sxdg":
            self._sim.adjsx(qubits[0])
        elif name == "t":
            self._sim.t(qubits[0])
        elif name == "tdg":
            self._sim.adjt(qubits[0])
        elif name == "cx":
            self._sim.mcx([qubits[0]], qubits[1])
        elif name == "cy":
            self._sim.mcy([qubits[0]], qubits[1])
        elif name == "cz":
            self._sim.mcz([qubits[0]], qubits[1])
        elif name == "swap":
            self._sim.swap(qubits[0], qubits[1])
        elif name == "iswap":
            self._sim.iswap(qubits[0], qubits[1])
        elif name == "reset":
            for q in qubits:
                if self._sim.m(q):
                    self._sim.x(q)
        elif name == "measure":
            clbits = operation["memory"]
            for idx in range(len(qubits)):
                outcome = self._sim.m(qubits[idx])
                clbit = clbits[idx]
                clmask = 1 << clbit
                self._classical_memory = (
                    (self._classical_memory & ~clmask) | (int(outcome) << clbit)
                )
        else:
            raise QrackError(
                '%s encountered unrecognized operation "%s"' % (self.name, name)
            )
