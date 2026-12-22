# Qiskit BackendV2 wrapper for pyqrack's QrackShorSeamBackend.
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

import uuid
from collections import Counter
from datetime import datetime

from pyqrack import QrackShorSeamBackend
from pyqrack.qrack_system import Qrack

from qiskit.circuit import Clbit, Parameter
from qiskit.circuit.library import (
    IGate, UGate, U3Gate, U2Gate, U1Gate,
    XGate, YGate, ZGate, HGate,
    RXGate, RYGate, RZGate,
    SGate, SdgGate, TGate, TdgGate,
    CXGate, CYGate, CZGate, SwapGate, iSwapGate,
    Measure, Reset,
)
from qiskit.circuit.quantumcircuit import QuantumCircuit
from qiskit.result import Result
from qiskit.result.models import ExperimentResult, ExperimentResultData
from qiskit.transpiler import Target, CouplingMap, InstructionProperties

from ..qrackerror import QrackError
from ..qrackjob import QrackJob
from ..version import __version__
from .ace_qasm_simulator import AceQasmSimulator, QrackQasmQobjInstructionConditional


_GIB = 1 << 30

# Constructor options of QrackShorSeamBackend that are passed straight through
_TOPOLOGY_KEYS = (
    "patch_grid", "is_torus", "is_error_detection", "is_boundary_repetition_code", "use_crossbars",
    "is_full_seam_replica",
)


def _topology_kwargs(opts):
    return {k: (tuple(opts[k]) if k == "patch_grid" else opts[k]) for k in _TOPOLOGY_KEYS}


def size_bulk_qubits(
    patch_grid=(2, 2),
    is_torus=True,
    is_error_detection=True,
    is_boundary_repetition_code=True,
    use_crossbars=True,
    is_full_seam_replica=True,
    max_alloc_bytes=4 * _GIB,
    device_memory_bytes=16 * _GIB,
    patches_per_device=None,
    shot_clone_factor=2,
    fppow=None,
):
    """Largest bulk_qubits per patch for which every patch fits one device allocation segment.

    Worst case, a patch simulator's qubits are all entangled in one dense ket of 2**q amplitudes, each two floats of
    2**fppow bits (Qrack's build precision). q = bulk_qubits + the seams' code qubits held in that patch (9 per
    adjacent seam with full seam replicas) + the per-patch detection ancilla when it can entangle (only with
    is_error_detection and without the boundary repetition code). Two limits apply:

    * one ket must be STRICTLY smaller than max_alloc_bytes (an OpenCL/CUDA maximum allocation: on NVIDIA consumer
      GPUs about a quarter of device memory, slightly less than a full power-of-two increment), and
    * the patches sharing one device, each times shot_clone_factor, must fit strictly within device_memory_bytes:
      measure_shots() clones the whole back end once per shot, so an original and a clone coexist (factor 2).

    Defaults: 4 patches (2x2) on one "16 GB" consumer GPU with ~4 GB allocation segments. In single precision
    (8-byte amplitudes) that gives q = 27, i.e. 1 GiB per patch (2 GiB per patch with the shot clone, 8 GiB total;
    q = 28 would need exactly the full 16 GiB with clones), and bulk_qubits = 27 - 18 = 9: 40 user qubits.

    Returns (bulk_qubits, q, bytes_per_patch). Raises ValueError if even 0 bulk qubits do not fit.
    """
    if fppow is None:
        fppow = Qrack.fppow
    amp_bytes = 2 * (1 << fppow) // 8
    # Code qubits per patch, read off the real topology (bulk_qubits=0): sim.num_qubits() counts the code-qubit
    # replicas plus the allocated detection ancilla.
    probe = QrackShorSeamBackend(
        tuple(patch_grid), bulk_qubits=0, is_torus=is_torus, is_error_detection=is_error_detection,
        is_boundary_repetition_code=is_boundary_repetition_code, use_crossbars=use_crossbars,
        is_full_seam_replica=is_full_seam_replica, is_gpu=False,
    )
    n_patches = probe.num_patches()
    allocated_anc = 1 if is_error_detection else 0
    live_anc = 1 if (is_error_detection and not is_boundary_repetition_code) else 0
    code_q = max(probe.sim[p].num_qubits() - allocated_anc for p in range(n_patches))
    probe = None
    if patches_per_device is None:
        patches_per_device = n_patches

    q = 0
    while ((amp_bytes << (q + 1)) < max_alloc_bytes) and (
        patches_per_device * shot_clone_factor * (amp_bytes << (q + 1)) < device_memory_bytes
    ):
        q += 1
    bulk = q - code_q - live_anc
    if bulk < 0:
        raise ValueError(
            "QrackShorSeamBackend: the seams alone (%d code qubits in one patch) exceed the memory budget."
            % (code_q + live_anc)
        )
    return bulk, q, amp_bytes << q


class ShorSeamQasmSimulator(AceQasmSimulator):
    """Qiskit back end for QrackShorSeamBackend: tiled patches joined across each seam by one Shor 9-qubit code.

    By default, 4 patches (patch_grid=(2, 2)) sized for one "16 GB" consumer GPU (see size_bulk_qubits): 9 bulk
    qubits per patch plus 4 seam qubits, 40 qubits in all. Qubits 0..35 are bulk (patch p holds 9p..9p+8); 36..39
    are the seams, in QrackShorSeamBackend.get_seams() order.

    The coupling map holds only couplers that have a REAL gate in some patch simulator: bulk-bulk within a patch,
    seam-bulk on either side of the seam, and seam-seam where two seams meet at a patch. Cross-patch pairs that
    would be carried purely by classical gate shadows (e.g. bulk qubits of different patches, or seams that share
    no patch) are always excluded, including from a user-supplied coupling_map (which is intersected with this
    set).

    No noise model is attached by default: QrackAceBackend's measured coupler channels describe its old seams, and
    the Shor seams have not been characterised. A user-supplied Qiskit Aer noise_model is returned as given.
    """

    DEFAULT_OPTIONS = {
        # This isn't MPS, but Qiskit won't let us allocate many qubits otherwise.
        "method": "matrix_product_state",
        "shots": 1024,
        # Topology
        "patch_grid": (2, 2),
        "bulk_qubits": None,  # None: size_bulk_qubits() from the memory budget below
        "is_torus": True,
        "is_full_seam_replica": True,
        # Memory budget for automatic sizing (per device; one patch per allocation segment)
        "max_alloc_bytes": 4 * _GIB,
        "device_memory_bytes": 16 * _GIB,
        "shot_clone_factor": 2,
        # QrackSimulator / QrackAceBackend options
        "is_schmidt_decompose_multi": False,
        "is_stabilizer_hybrid": False,
        "is_binary_decision_tree": False,
        "is_near_clifford_cpu": False,
        "is_gpu": True,
        "is_host_pointer": False,
        "is_error_detection": True,
        "is_boundary_repetition_code": True,
        "use_crossbars": True,
        "shadow_condition_depth": 3,
        "noise": 0,
        "sdrp": 0.0,
        "patch_device_ids": [-1],
        "crossbar_device_id": -1,
        "coupling_map": None,
        "noise_model": None,
    }

    BASIS_GATES = AceQasmSimulator.BASIS_GATES

    def __init__(self, provider=None, **fields):
        for field in fields:
            if field not in self.DEFAULT_OPTIONS:
                raise AttributeError("Options field %s is not valid for this backend" % field)

        # (AceQasmSimulator.__init__ builds a QrackAceBackend; go straight to BackendV2.)
        super(AceQasmSimulator, self).__init__(
            provider=provider,
            name="shor_seam_qasm_simulator",
            description="Tiled patches joined by one Shor 9-qubit code per seam, over Qrack's ACE machinery",
            backend_version=__version__,
        )

        self._options = self._default_options()
        if fields:
            self._options.update_options(**fields)
        opts = dict(self._options._fields)

        topo = _topology_kwargs(opts)
        bulk = opts.get("bulk_qubits")
        if bulk is None:
            bulk, _, _ = size_bulk_qubits(
                max_alloc_bytes=opts["max_alloc_bytes"],
                device_memory_bytes=opts["device_memory_bytes"],
                patches_per_device=self._patches_per_device(opts),
                shot_clone_factor=opts["shot_clone_factor"],
                **topo,
            )
        self._bulk_qubits = bulk
        self._sdrp = opts.get("sdrp", 0.0)
        self._noise_model = opts.get("noise_model")
        self._target = None

        dummy = QrackShorSeamBackend(bulk_qubits=bulk, is_gpu=False, **topo)
        self._number_of_qubits = dummy.num_qubits()
        self._patches_of = [dummy.patches_of(q) for q in range(self._number_of_qubits)]
        self._seams = dummy.get_seams()
        self._num_patches = dummy.num_patches()
        dummy = None

        real = set(self._real_couplers())
        user = opts.get("coupling_map")
        if user is None:
            self._coupling_map = sorted(real)
        else:
            self._coupling_map = sorted({(a, b) for a, b in user if (a, b) in real})

    @staticmethod
    def _patches_per_device(opts):
        ids = list(opts.get("patch_device_ids") or [-1])
        if len(ids) <= 1:
            return None  # all patches on one device
        grid = opts["patch_grid"]
        n = 1
        for d in (grid if not isinstance(grid, int) else (grid,)):
            n *= d
        return max(sum(1 for p in range(n) if ids[p % len(ids)] == d) for d in set(ids))

    def _real_couplers(self):
        """Pairs with a real gate in some patch simulator: their qubits share a patch. (Seam crossbars are per seam,
        so two different seams never share one; every other cross-patch pair is shadow-only.)"""
        n = self._number_of_qubits
        out = []
        for a in range(n):
            pa = set(self._patches_of[a])
            for b in range(n):
                if (a != b) and (pa & set(self._patches_of[b])):
                    out.append((a, b))
        return out

    @property
    def num_qubits(self):
        return self._number_of_qubits

    def get_bulk_qubits(self):
        return self._bulk_qubits

    def get_seams(self):
        return list(self._seams)

    def get_logical_coupling_map(self):
        return self._coupling_map

    def get_noise_model(self):
        return self._noise_model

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

        def one():
            return {(q,): InstructionProperties() for q in range(n)}

        for g in (
            IGate(), UGate(theta, phi, lam), U3Gate(theta, phi, lam), U2Gate(phi, lam), U1Gate(lam),
            RXGate(theta), RYGate(theta), RZGate(theta), HGate(), XGate(), YGate(), ZGate(),
            SGate(), SdgGate(), TGate(), TdgGate(),
        ):
            tgt.add_instruction(g, one())
        pairs = {pr: InstructionProperties() for pr in self._coupling_map}
        for g in (CXGate(), CYGate(), CZGate(), SwapGate(), iSwapGate()):
            tgt.add_instruction(g, dict(pairs))
        tgt.add_instruction(Measure(), one())
        tgt.add_instruction(Reset(), one())
        self._target = tgt
        return tgt

    def run(self, run_input, **options):
        opts = dict(self._options._fields)
        opts.update(options)
        qrack_options = dict(
            _topology_kwargs(opts),
            bulk_qubits=self._bulk_qubits,
            is_schmidt_decompose_multi=opts.get("is_schmidt_decompose_multi"),
            is_stabilizer_hybrid=opts.get("is_stabilizer_hybrid"),
            is_binary_decision_tree=opts.get("is_binary_decision_tree"),
            is_gpu=opts.get("is_gpu"),
            is_near_clifford_tableau_writer=opts.get("is_near_clifford_cpu"),
            is_host_pointer=opts.get("is_host_pointer"),
            noise=opts.get("noise"),
            shadow_condition_depth=opts.get("shadow_condition_depth"),
        )
        self._shots = opts.get("shots", 1024)
        self._sdrp = opts.get("sdrp", 0.0)
        self._patch_device_ids = opts.get("patch_device_ids", [-1])
        self._crossbar_device_id = opts.get("crossbar_device_id", -1)

        job_id = str(uuid.uuid4())
        return QrackJob(self, job_id, self._run_job(job_id, run_input, **qrack_options), run_input)

    def _new_sim(self, **options):
        sim = QrackShorSeamBackend(**options)
        if sim.num_qubits() != self._number_of_qubits:
            raise QrackError("ShorSeamQasmSimulator: run-time topology options changed the qubit count.")
        self._sim = sim
        self._set_devices()
        if self._sdrp > 0.0:
            sim.set_sdrp(self._sdrp)
        return sim

    def _set_devices(self):
        # Patch simulators cycle through patch_device_ids. Each seam's crossbar simulator goes to
        # crossbar_device_id if given, else to its home patch's device.
        sims = self._sim.sim
        ids = list(self._patch_device_ids or [-1])
        n_p = self._num_patches
        patch_dev = [ids[p % len(ids)] for p in range(n_p)]
        for p in range(n_p):
            if patch_dev[p] > -1:
                sims[p].set_device(patch_dev[p])
        for k, (home, _, _) in enumerate(self._seams):
            i = n_p + k
            if i >= len(sims) or not self._sim._engine.use_crossbars:
                break
            did = self._crossbar_device_id if self._crossbar_device_id > -1 else patch_dev[home]
            if did > -1:
                sims[i].set_device(did)

    def _run_experiment(self, experiment, **options):
        """As AceQasmSimulator._run_experiment, with this back end's fixed topology: a circuit may use at most
        num_qubits qubits, acting on back-end qubits 0..k-1 (transpile against .target to place it)."""
        if not isinstance(experiment, QuantumCircuit):
            raise QrackError("run_input must be a QuantumCircuit.")
        if len(experiment.qubits) > self._number_of_qubits:
            raise QrackError(
                "Circuit has %d qubits; this back end has %d." % (len(experiment.qubits), self._number_of_qubits)
            )
        self._number_of_clbits = len(experiment.clbits)

        instructions = []
        for datum in experiment.data:
            op = datum.operation
            qubits = [experiment.find_bit(q).index for q in datum.qubits]
            clbits = [experiment.find_bit(c).index for c in datum.clbits]
            conditional = None
            condition = getattr(op, "condition", None)
            if condition is not None:
                if isinstance(condition[0], Clbit):
                    conditional = experiment.find_bit(condition[0]).index
                else:
                    creg_index = experiment.cregs.index(condition[0])
                    size = experiment.cregs[creg_index].size
                    offset = sum(len(experiment.cregs[i]) for i in range(creg_index))
                    mask = ((1 << offset) - 1) ^ ((1 << (offset + size)) - 1)
                    conditional = offset if size == 1 else QrackQasmQobjInstructionConditional(mask, condition[1])
            instructions.append({
                "name": op.name, "qubits": qubits, "memory": clbits,
                "condition": condition, "conditional": conditional, "params": list(op.params),
            })

        self._sample_qubits = []
        self._sample_clbits = []
        self._sample_cregbits = []
        self._data = []
        self._sample_measure = True
        shot_loop_max = 1
        is_initializing = True
        boundary_start = -1

        if options.get("noise", 0) > 0:
            boundary_start = 1
            shot_loop_max = self._shots
            self._sample_measure = False
        else:
            for opcount, op in enumerate(instructions):
                name = op["name"]
                if name in ("id", "barrier"):
                    continue
                if is_initializing and name in ("measure", "reset"):
                    continue
                is_initializing = False
                if name in ("measure", "reset") and boundary_start == -1:
                    boundary_start = opcount
                if boundary_start != -1 and name != "measure":
                    shot_loop_max = self._shots
                    self._sample_measure = False
                    break

        if self._sample_measure or boundary_start <= 0:
            boundary_start = 0
            self._sample_measure = True
            shot_loop_max = 1

        preamble_memory = 0
        preamble_register = 0
        preamble_sim = None
        if boundary_start > 1:
            self._new_sim(**options)
            self._classical_memory = 0
            self._classical_register = 0
            for op in instructions[:boundary_start]:
                self._apply_op(op)
            preamble_memory = self._classical_memory
            preamble_register = self._classical_register
            preamble_sim = self._sim

        for _ in range(shot_loop_max):
            if preamble_sim is None:
                self._new_sim(**options)
                self._classical_memory = 0
                self._classical_register = 0
            else:
                self._sim = preamble_sim.clone()
                self._classical_memory = preamble_memory
                self._classical_register = preamble_register
            # Without a preamble (boundary_start <= 1, or noise > 0), every shot starts from the first instruction.
            for op in instructions[(boundary_start if preamble_sim is not None else 0):]:
                self._apply_op(op)
            if not self._sample_measure and len(self._sample_qubits) > 0:
                self._data += [bin(self._classical_memory)[2:].zfill(self._number_of_clbits)]
                self._sample_qubits = []
                self._sample_clbits = []
                self._sample_cregbits = []

        if self._sample_measure and len(self._sample_qubits) > 0:
            self._data = self._add_sample_measure(self._sample_qubits, self._sample_clbits, self._shots)

        counts = dict(Counter(self._data))
        hex_counts = {"0x%x" % int(k, 2): v for k, v in counts.items()}
        return ExperimentResult(
            shots=self._shots,
            success=True,
            data=ExperimentResultData(counts=hex_counts, memory=self._data),
            status="DONE",
            header={
                "name": experiment.name,
                "n_qubits": len(experiment.qubits),
                "creg_sizes": [[r.name, r.size] for r in experiment.cregs],
                "memory_slots": self._number_of_clbits,
            },
        )

    def _run_job(self, job_id, run_input, **options):
        if isinstance(run_input, QuantumCircuit):
            experiments = [run_input]
        elif isinstance(run_input, list):
            experiments = run_input
        else:
            raise QrackError("Unrecognized run_input type: %s" % type(run_input))
        results = [self._run_experiment(e, **options) for e in experiments]
        return Result(
            backend_name=self.name, backend_version=self.backend_version, job_id=job_id, success=True,
            results=results, date=datetime.now(), status="COMPLETED", header={},
        )
