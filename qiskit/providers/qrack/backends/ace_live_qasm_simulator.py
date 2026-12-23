# Qiskit BackendV2 wrapper for pyqrack's QrackAceLiveBackend.
#
# By (Anthropic) Claude and Dan Strano, following AceQasmSimulator (ace_qasm_simulator.py), which is based on and
# adapted from https://github.com/Qiskit/qiskit-qcgpu-provider/blob/master/qiskit_qcgpu_provider/qasm_simulator.py
# (many thanks to Adam Kelly for pioneering a third-party Qiskit provider).
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

import cmath
import math
import uuid

from pyqrack import QrackAceLiveBackend

from qiskit.circuit import Parameter
from qiskit.circuit.library import (
    IGate, UGate, U3Gate, U2Gate, U1Gate, PhaseGate,
    XGate, YGate, ZGate, HGate, SXGate, SXdgGate,
    RXGate, RYGate, RZGate, RGate,
    SGate, SdgGate, TGate, TdgGate,
    CXGate, CYGate, CZGate, CHGate, SwapGate, iSwapGate,
    CPhaseGate, CRXGate, CRYGate, CRZGate, RZZGate,
    Measure, Reset,
)
from qiskit.transpiler import Target, CouplingMap, InstructionProperties

from ..qrackerror import QrackError
from ..qrackjob import QrackJob
from ..version import __version__
from .ace_qasm_simulator import AceQasmSimulator


def _phase(t):
    return [1, 0, 0, cmath.exp(1j * t)]


def _rx(t):
    return [math.cos(t / 2), -1j * math.sin(t / 2), -1j * math.sin(t / 2), math.cos(t / 2)]


def _ry(t):
    return [math.cos(t / 2), -math.sin(t / 2), math.sin(t / 2), math.cos(t / 2)]


def _rz(t):
    return [cmath.exp(-0.5j * t), 0, 0, cmath.exp(0.5j * t)]


_SQRT1_2 = math.sqrt(0.5)

# Controlled gates with a direct QrackAceLiveBackend equivalent, by the 2x2 matrix on the target
_CONTROLLED = {
    "ch": lambda: [_SQRT1_2, _SQRT1_2, _SQRT1_2, -_SQRT1_2],
    "cp": _phase,
    "crx": _rx,
    "cry": _ry,
    "crz": _rz,
}


class AceLiveQasmSimulator(AceQasmSimulator):
    """Qiskit back end for QrackAceLiveBackend: ACE patches, with coherent ("live") seams.

    Entanglement between patches is carried by up to max_bonds replica/bond qubits per patch. As long as a circuit
    fits in that budget, simulation is exact; beyond it, the least harmful bond is truncated. After each run, the
    header of each experiment result says which case it was:

        header["truncations"]: number of lossy truncations (0 means none: no approximation from the seams)
        header["peak_bonds"]: most replica/bond qubits that any patch needed at once

    (If a circuit has to be repeated for every shot, because of mid-circuit measurement or reset, then these are for
    the last shot.)

    By default, 40 qubits in 2 patches of 20, plus (max_bonds + 3) = 7 spare qubits per patch. In the worst case of 27
    fully entangled qubits per patch, that is 1 GiB per patch in single precision, or 4 GiB total with the clones made
    for sampling. For less memory, reduce n_qubits or max_bonds.

    Every pair of qubits has a real coupler, and SWAP is only a relabeling, so connectivity is all-to-all unless
    coupling_map is given. However, couplers between patches (see get_patches()) are what consumes bonds, so it helps
    to keep the qubits that interact most in the same patch. Diagonal couplers, like CZ, CP and RZZ, consume the least,
    so the target includes these natively.

    With more than 2 patches, bonds might form a loop of patches. That is supported, but every shot is then sampled
    one qubit at a time, which is much slower than usual.
    """

    DEFAULT_OPTIONS = {
        # This isn't MPS, but Qiskit won't let us allocate many qubits otherwise.
        "method": "matrix_product_state",
        "shots": 1024,
        # Topology, as for QrackAceLiveBackend
        "n_qubits": 40,  # 8-by-5
        "long_range_columns": 3,  # 4 columns per patch, with boundary
        "long_range_rows": 4,  # All 5 rows in the same patch
        "row_length": None,
        # Bond budget per patch, and how to pick the outcome of a truncation ("greedy" or "born")
        "max_bonds": 4,
        "truncation": "greedy",
        # QrackSimulator options
        "is_schmidt_decompose_multi": False,
        "is_stabilizer_hybrid": False,
        "is_binary_decision_tree": False,
        "is_gpu": True,
        "is_host_pointer": False,
        "sdrp": 0.0,
        "patch_device_ids": [-1],
        "coupling_map": None,
        "noise_model": None,
    }

    # These determine the target, so they can't change after construction.
    _FIXED_OPTIONS = ("n_qubits", "long_range_columns", "long_range_rows", "row_length", "coupling_map")

    BASIS_GATES = AceQasmSimulator.BASIS_GATES + ["p", "r", "ch", "cp", "crx", "cry", "crz", "rzz"]

    def __init__(self, provider=None, **fields):
        for field in fields:
            if field not in self.DEFAULT_OPTIONS:
                raise AttributeError("Options field %s is not valid for this backend" % field)

        # (AceQasmSimulator.__init__ builds a QrackAceBackend; go straight to BackendV2.)
        super(AceQasmSimulator, self).__init__(
            provider=provider,
            name="ace_live_qasm_simulator",
            description="ACE patches with coherent seams, exact up to a bond budget",
            backend_version=__version__,
        )

        self._options = self._default_options()
        if fields:
            self._options.update_options(**fields)
        opts = dict(self._options._fields)

        self._number_of_qubits = opts["n_qubits"]
        self._sdrp = opts["sdrp"]
        self._coupling_map = opts["coupling_map"]
        self._noise_model = opts["noise_model"]
        self._patch_device_ids = opts["patch_device_ids"]
        self._target = None

        dummy = QrackAceLiveBackend(self._number_of_qubits, **dict(self._sim_options(opts), is_gpu=False))
        self._patches = [[] for _ in dummy.sim]
        for q, (p, _) in enumerate(dummy.loc):
            self._patches[p].append(q)

    @staticmethod
    def _sim_options(opts):
        return {
            k: opts[k] for k in (
                "long_range_columns", "long_range_rows", "row_length", "max_bonds", "truncation",
                "is_schmidt_decompose_multi", "is_stabilizer_hybrid", "is_binary_decision_tree", "is_gpu",
                "is_host_pointer",
            )
        }

    @property
    def num_qubits(self):
        return self._number_of_qubits

    def get_patches(self):
        """List of the qubits in each patch. (Couplers within a patch never consume bonds.)"""
        return [list(p) for p in self._patches]

    @property
    def coupling_map(self):
        return CouplingMap(self._coupling_map) if self._coupling_map else None

    @property
    def target(self):
        if self._target is not None:
            return self._target

        n = self._number_of_qubits
        tgt = Target(num_qubits=n, description=self.description)
        theta, phi, lam = Parameter("theta"), Parameter("phi"), Parameter("lam")

        for g in (
            IGate(), UGate(theta, phi, lam), U3Gate(theta, phi, lam), U2Gate(phi, lam), U1Gate(lam), PhaseGate(theta),
            RXGate(theta), RYGate(theta), RZGate(theta), RGate(theta, phi), HGate(), XGate(), YGate(), ZGate(),
            SGate(), SdgGate(), SXGate(), SXdgGate(), TGate(), TdgGate(), Measure(), Reset(),
        ):
            tgt.add_instruction(g, {(q,): InstructionProperties() for q in range(n)})

        # Without a coupling map, these are "global" instructions, (with None for properties,) instead of a list of all
        # pairs. Otherwise, the transpiler sees every layout as equally good, and shuffles qubits between patches.
        props = None
        if self._coupling_map:
            props = {(a, b): InstructionProperties() for a, b in sorted(set(self._coupling_map)) if a != b}
        if n > 1:
            for g in (
                CXGate(), CYGate(), CZGate(), CHGate(), SwapGate(), iSwapGate(),
                CPhaseGate(theta), CRXGate(theta), CRYGate(theta), CRZGate(theta), RZZGate(theta),
            ):
                tgt.add_instruction(g, props)

        self._target = tgt
        return tgt

    def run(self, run_input, **options):
        """Run a QuantumCircuit (or list) on this backend."""
        opts = dict(self._options._fields)
        for k in self._FIXED_OPTIONS:
            if (k in options) and (options[k] != opts[k]):
                raise QrackError("Option %s can only be set when constructing AceLiveQasmSimulator." % k)
        opts.update(options)

        self._shots = opts["shots"]
        self._sdrp = opts["sdrp"]
        self._patch_device_ids = opts["patch_device_ids"] or [-1]

        job_id = str(uuid.uuid4())
        return QrackJob(self, job_id, self._run_job(job_id, run_input, **self._sim_options(opts)), run_input)

    def _set_devices(self):
        for i, sim in enumerate(self._sim.sim):
            did = self._patch_device_ids[i % len(self._patch_device_ids)]
            if did > -1:
                sim.set_device(did)

    def _new_sim(self, n_qubits, **options):
        # The topology is that of the whole back end, for any size of circuit, so that qubits stay in the patches that
        # get_patches() says. (Unused qubits are separable, so they cost next to nothing.)
        if n_qubits > self._number_of_qubits:
            raise QrackError("Circuit has %d qubits; this back end has %d." % (n_qubits, self._number_of_qubits))
        self._sim = QrackAceLiveBackend(self._number_of_qubits, **options)
        self._set_devices()
        if self._sdrp > 0.0:
            self._sim.set_sdrp(self._sdrp)
        return self._sim

    def _run_experiment(self, experiment, **options):
        self._sim = None
        result = super()._run_experiment(experiment, **options)
        result.header["truncations"] = self._sim.truncations
        result.header["peak_bonds"] = self._sim.peak_bonds
        return result

    def _apply_op(self, operation):
        name, q, params = operation["name"], operation["qubits"], operation["params"]
        if operation.get("conditional") is None:
            if name in _CONTROLLED:
                return self._sim.mcmtrx([q[0]], _CONTROLLED[name](*(float(p) for p in params)), q[1])
            if name == "rzz":
                # Up to global phase
                t = float(params[0])
                self._sim.mtrx(_phase(t), q[0])
                self._sim.mtrx(_phase(t), q[1])
                return self._sim.mcmtrx([q[0]], _phase(-2 * t), q[1])
        return super()._apply_op(operation)
