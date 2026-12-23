# This code is based on and adapted from https://github.com/Qiskit/qiskit-qcgpu-provider/blob/master/qiskit_qcgpu_provider/qasm_simulator.py
#
# Adapted by Daniel Strano. Many thanks to Adam Kelly for pioneering a third-party Qiskit provider.
# Anthropic Claude adapted this back-end wrapper for Qiskit v2.4.2.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

# Updated for Qiskit v2 (2.x) compatibility:
#   - BackendV2.__init__ signature: name/description as kwargs
#   - CircuitInstruction API: .operation / .qubits / .clbits (not tuple indexing)
#   - Target built via add_instruction + InstructionProperties (not from_configuration)
#   - Result: qobj_id removed
#   - name is a str attribute, not a @staticmethod
#   - ExperimentResult uses qiskit.result.models.ExperimentResult/ExperimentResultData

import uuid
import time
import math
import numpy as np
from datetime import datetime
from collections import Counter

from ..version import __version__
from ..qrackjob import QrackJob
from ..qrackerror import QrackError
from pyqrack import QrackAceBackend, Pauli

from qiskit.providers.backend import BackendV2
from qiskit.result import Result
from qiskit.result.models import ExperimentResult, ExperimentResultData
from qiskit.providers.options import Options
from qiskit.transpiler import Target, CouplingMap, InstructionProperties
from qiskit.circuit.quantumcircuit import QuantumCircuit
from qiskit.circuit import Clbit, Parameter

from qiskit.circuit.library import (
    IGate, UGate, U3Gate, U2Gate, U1Gate,
    XGate, YGate, ZGate, HGate,
    RXGate, RYGate, RZGate,
    SGate, SdgGate, TGate, TdgGate,
    CXGate, CYGate, CZGate, SwapGate, iSwapGate,
    Measure, Reset
)

from qiskit_aer.noise import NoiseModel, depolarizing_error


class QrackQasmQobjInstructionConditional:
    def __init__(self, mask, val):
        self.mask = mask
        self.val = val

    def to_dict(self):
        return vars(self)


class AceQasmSimulator(BackendV2):
    """
    Contains a fundamentally-optimized, approximate, nearest-neighbor backend.
    Updated for Qiskit v2.
    """

    DEFAULT_OPTIONS = {
        # This isn't MPS, but Qiskit won't let us allocate many qubits otherwise.
        'method': 'matrix_product_state',
        'n_qubits': 72, # 12-by-6
        'shots': 1024,
        'is_schmidt_decompose_multi': False,
        'is_stabilizer_hybrid': False,
        'is_binary_decision_tree': False,
        'is_near_clifford_cpu': False,
        'is_gpu': True,
        'is_host_pointer': False,
        'is_1d_chain': False,
        'is_error_detection': True,
        'is_boundary_repetition_code': True,
        'noise': 0,
        'sdrp': 0.0,
        'long_range_columns': 2, # 3 columns per patch, with boundary
        'long_range_rows': 6, # Full wrap-around, 3 patches total
        'is_transpose': False,
        # Deprecated, ignored: the noise model is now measured per coupler
        # class (QrackAceBackend.create_noise_model); kept so existing
        # option dictionaries remain valid.
        'noise_model_infidelity': None,
        'noise_model_damping': None,
        # Scale of the measured seam-coupler channels (None: pyqrack's
        # QrackAceBackend.NOISE_MODEL_STRENGTH, calibrated to ACE's average
        # error in shallow random circuits; it rises slowly with depth).
        'noise_model_strength': None,
        'is_torus': True,
        'use_crossbars': True,
        'patch_device_ids': [-1],
        'crossbar_device_id': -1,
        'coupling_map': None,
        'noise_model': None,
    }

    # Gates supported by QrackAceBackend
    BASIS_GATES = [
        'id', 'u', 'rx', 'ry', 'rz',
        'h', 'x', 'y', 'z', 's', 'sdg', 'sx', 'sxdg', 't', 'tdg',
        'cx', 'cy', 'cz', 'swap', 'iswap', 'reset', 'measure'
    ]

    max_circuits = None

    def __init__(self, provider=None, **fields):
        """Initialize AceQasmSimulator backend (Qiskit v2 compatible).

        Args:
            provider: Optional provider object.
            fields: kwargs for option overrides.
        """
        # Validate fields against known options
        for field in fields:
            if field not in self.DEFAULT_OPTIONS:
                raise AttributeError(
                    "Options field %s is not valid for this backend" % field
                )

        # BackendV2.__init__ takes name/description/backend_version as kwargs
        super().__init__(
            provider=provider,
            name='ace_qasm_simulator',
            description='A fundamentally-optimized, approximate, nearest-neighbor qasm simulator',
            backend_version=__version__,
        )

        self._options = self._default_options()
        if fields:
            self._options.update_options(**fields)

        self._number_of_qubits = self._options.get('n_qubits')
        self._sdrp  = self._options.get('sdrp', 0.0)
        self._is_error_detection = self._options.get('is_error_detection')
        self._is_boundary_repetition_code = self._options.get('is_boundary_repetition_code')
        self._noise_model_strength = self._options.get('noise_model_strength')
        self._coupling_map = self._options.get('coupling_map')
        self._noise_model = self._options.get('noise_model')
        self._target = None

        # Build coupling map and noise model from a dummy backend instance
        long_range_columns = self._options.get('long_range_columns')
        long_range_rows = self._options.get('long_range_rows')
        is_torus = self._options.get('is_torus')
        use_crossbars = self._options.get('use_crossbars')

        # The noise model depends on is_error_detection and
        # is_boundary_repetition_code, so the dummy must be built with the
        # same values the real simulator will use.
        dummy = QrackAceBackend(
            self._number_of_qubits,
            long_range_columns=long_range_columns,
            long_range_rows=long_range_rows,
            is_torus=is_torus,
            use_crossbars=use_crossbars,
            is_error_detection=self._is_error_detection,
            is_boundary_repetition_code=self._is_boundary_repetition_code,
            is_gpu=False,
        )
        if self._sdrp > 0.0:
            dummy.set_sdrp(self._sdrp)
        if self._coupling_map is None:
            self._coupling_map = dummy.get_logical_coupling_map()
        if self._noise_model is None:
            if self._noise_model_strength is None:
                self._noise_model = dummy.create_noise_model()
            else:
                self._noise_model = dummy.create_noise_model(strength=self._noise_model_strength)
        # Per-coupler, per-gate error rates for the transpiler Target, from
        # the same measured channels as the noise model.
        self._coupler_errors = {}
        if hasattr(dummy, 'coupler_error'):
            for a, b in self._coupling_map:
                if a == b:
                    continue
                for gate in ('cx', 'cy', 'cz', 'swap', 'iswap'):
                    self._coupler_errors[(a, b, gate)] = dummy.coupler_error(
                        a, b, gate, strength=self._noise_model_strength
                    )
        self._boundary_qb = {}
        self._bulk_sim_id = {}
        for q in range(self._number_of_qubits):
            hq = dummy._unpack(q)
            if len(hq) == 1:
                self._bulk_sim_id[q] = hq[0][0]
                continue
            s = set()
            for h in hq:
                s.add(h[0])
            self._boundary_qb[q] = s
        self._row_length = dummy._row_length
        self._col_length = dummy._col_length
        dummy = None

    @classmethod
    def _default_options(cls):
        opts = Options()
        opts.update_options(**cls.DEFAULT_OPTIONS)
        return opts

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

        # Parameters for parameterised gates
        theta = Parameter("theta")
        phi = Parameter("phi")
        lam = Parameter("lam")

        # --- single-qubit gates: all qubits ---
        def _1q_props():
            return {
                (q,): InstructionProperties()
                for q in range(n)
            }

        tgt.add_instruction(IGate(), _1q_props())
        tgt.add_instruction(UGate(theta, phi, lam), _1q_props())
        tgt.add_instruction(U3Gate(theta, phi, lam), _1q_props())
        tgt.add_instruction(U2Gate(phi, lam), _1q_props())
        tgt.add_instruction(U1Gate(lam), _1q_props())
        tgt.add_instruction(RXGate(theta), _1q_props())
        tgt.add_instruction(RYGate(theta), _1q_props())
        tgt.add_instruction(RZGate(theta), _1q_props())
        tgt.add_instruction(HGate(), _1q_props())
        tgt.add_instruction(XGate(), _1q_props())
        tgt.add_instruction(YGate(), _1q_props())
        tgt.add_instruction(ZGate(), _1q_props())
        tgt.add_instruction(SGate(), _1q_props())
        tgt.add_instruction(SdgGate(), _1q_props())
        tgt.add_instruction(TGate(), _1q_props())
        tgt.add_instruction(TdgGate(), _1q_props())

        # --- two-qubit gates: coupled pairs (includes boundary-crossing
        # pairs -- those are supported, via the noisy-coupler mechanism) ---
        coupling_map = self.get_logical_coupling_map()

        def _pair_props(gate):
            if not coupling_map:
                return {
                    (a, b): InstructionProperties()
                    for a in range(n)
                    for b in range(n)
                    if a != b
                }
            props = {}
            for a, b in coupling_map:
                if a == b:
                    continue
                err = self._coupler_errors.get((a, b, gate), 0.0)
                props[(a, b)] = InstructionProperties(error=err) if err > 0 else InstructionProperties()
            return props

        tgt.add_instruction(CXGate(), _pair_props('cx'))
        tgt.add_instruction(CYGate(), _pair_props('cy'))
        tgt.add_instruction(CZGate(), _pair_props('cz'))
        tgt.add_instruction(SwapGate(), _pair_props('swap'))
        tgt.add_instruction(iSwapGate(), _pair_props('iswap'))

        # --- measure / reset: all qubits ---
        tgt.add_instruction(Measure(), {(q,): InstructionProperties() for q in range(n)})
        tgt.add_instruction(Reset(), {(q,): InstructionProperties() for q in range(n)})

        return tgt

    def run(self, run_input, **options):
        """Run a QuantumCircuit (or list) on this backend."""
        # Merge run-time options over defaults
        opts = dict(self._options._fields)  # copy defaults
        opts.update(options)

        qrack_options = {
            'is_schmidt_decompose_multi':      opts.get('is_schmidt_decompose_multi'),
            'is_stabilizer_hybrid':            opts.get('is_stabilizer_hybrid'),
            'is_binary_decision_tree':         opts.get('is_binary_decision_tree'),
            'is_gpu':                          opts.get('is_gpu'),
            'is_near_clifford_tableau_writer': opts.get('is_near_clifford_cpu'),
            'is_host_pointer':                 opts.get('is_host_pointer'),
            'noise':                           opts.get('noise'),
            'long_range_columns':              opts.get('long_range_columns'),
            'long_range_rows':                 opts.get('long_range_rows'),
            'is_transpose':                    opts.get('is_transpose'),
            'is_1d_chain':                     opts.get('is_1d_chain'),
            'is_torus':                        opts.get('is_torus'),
            'is_error_detection':              opts.get('is_error_detection'),
            'is_boundary_repetition_code':     opts.get('is_boundary_repetition_code'),
            'use_crossbars':                   opts.get('use_crossbars'),
        }

        self._shots = opts.get('shots', 1024)
        self._sdrp  = opts.get('sdrp', 0.0)
        self._patch_device_ids = opts.get('patch_device_ids', [-1])
        self._crossbar_device_id = opts.get('crossbar_device_id', -1)
        self._is_error_detection = opts.get('is_error_detection', True)

        job_id = str(uuid.uuid4())
        job = QrackJob(
            self, job_id,
            self._run_job(job_id, run_input, **qrack_options),
            run_input,
        )
        return job

    def _run_job(self, job_id, run_input, **options):
        start = time.time()

        if isinstance(run_input, QuantumCircuit):
            experiments = [run_input]
        elif isinstance(run_input, list):
            experiments = run_input
        else:
            raise QrackError('Unrecognized run_input type: %s' % type(run_input))

        results = []
        for experiment in experiments:
            results.append(self._run_experiment(experiment, **options))

        return Result(
            backend_name=self.name,
            backend_version=self.backend_version,
            job_id=job_id,
            success=True,
            results=results,
            date=datetime.now(),
            status='COMPLETED',
            header={},
        )

    def _set_devices(self):
        if self._crossbar_device_id > -1:
            self._sim.sim[self._sim._boundary_sim_id].set_device(self._crossbar_device_id)
        lid = len(self._patch_device_ids)
        for i, sim in enumerate(self._sim.sim):
            did = self._patch_device_ids[i % lid]
            if did > -1:
               sim.set_device(did)

    def _new_sim(self, n_qubits, **options):
        """Simulator for one circuit of n_qubits qubits (a hook for subclasses)"""
        self._sim = QrackAceBackend(n_qubits, **options)
        self._set_devices()
        if self._sdrp > 0.0:
            self._sim.set_sdrp(self._sdrp)
        return self._sim

    def _run_experiment(self, experiment, **options):
        """Run a single QuantumCircuit and return an ExperimentResult."""
        start = time.time()

        if not isinstance(experiment, QuantumCircuit):
            raise QrackError('run_input must be a QuantumCircuit.')

        # (Don't overwrite self._number_of_qubits: that is the size of the back end, for its target.)
        n_qubits = len(experiment.qubits)
        self._number_of_clbits  = len(experiment.clbits)

        # --- Build instruction list using Qiskit v2 CircuitInstruction API ---
        instructions = []
        for datum in experiment.data:
            # Use .operation / .qubits / .clbits (tuple indexing is deprecated in v2)
            op     = datum.operation
            qubits = [experiment.find_bit(q).index for q in datum.qubits]
            clbits = [experiment.find_bit(c).index for c in datum.clbits]

            conditional = None
            condition = getattr(op, 'condition', None)
            if condition is not None:
                if isinstance(condition[0], Clbit):
                    conditional = experiment.find_bit(condition[0]).index
                else:
                    creg_index = experiment.cregs.index(condition[0])
                    size   = experiment.cregs[creg_index].size
                    offset = sum(len(experiment.cregs[i]) for i in range(creg_index))
                    mask   = ((1 << offset) - 1) ^ ((1 << (offset + size)) - 1)
                    val    = condition[1]
                    conditional = (
                        offset
                        if size == 1
                        else QrackQasmQobjInstructionConditional(mask, val)
                    )

            instructions.append({
                'name':        op.name,
                'qubits':      qubits,
                'memory':      clbits,
                'condition':   condition,
                'conditional': conditional,
                'params':      list(op.params),
            })

        # --- Determine shot / sample strategy ---
        self._sample_qubits   = []
        self._sample_clbits   = []
        self._sample_cregbits = []
        self._data            = []
        self._sample_measure  = True
        shotsPerLoop = self._shots
        shotLoopMax  = 1

        is_initializing = True
        boundary_start  = -1

        if options.get('noise', 0) > 0:
            boundary_start = 1
            shotsPerLoop   = 1
            shotLoopMax    = self._shots
            self._sample_measure = False
        else:
            for opcount, op in enumerate(instructions):
                name = op['name']
                if name in ('id', 'barrier'):
                    continue
                if is_initializing and name in ('measure', 'reset'):
                    continue
                is_initializing = False
                if name in ('measure', 'reset') and boundary_start == -1:
                    boundary_start = opcount
                if boundary_start != -1 and name != 'measure':
                    shotsPerLoop = 1
                    shotLoopMax  = self._shots
                    self._sample_measure = False
                    break

        if self._sample_measure or boundary_start <= 0:
            boundary_start = 0
            self._sample_measure = True
            shotsPerLoop = self._shots
            shotLoopMax  = 1

        # --- Preamble (instructions before first mid-circuit measurement) ---
        preamble_memory   = 0
        preamble_register = 0
        preamble_sim      = None

        if boundary_start > 1:
            self._sim = self._new_sim(n_qubits, **options)
            self._classical_memory   = 0
            self._classical_register = 0
            for op in instructions[:boundary_start]:
                self._apply_op(op)
            preamble_memory   = self._classical_memory
            preamble_register = self._classical_register
            preamble_sim      = self._sim

        # --- Shot loop ---
        for _ in range(shotLoopMax):
            if preamble_sim is None:
                self._sim = self._new_sim(n_qubits, **options)
                self._classical_memory   = 0
                self._classical_register = 0
            else:
                self._sim = preamble_sim.clone()
                self._classical_memory   = preamble_memory
                self._classical_register = preamble_register

            # Without a preamble (boundary_start <= 1, or noise > 0), every shot must start from the first
            # instruction: starting at boundary_start dropped instruction 0 (e.g. H before a mid-circuit measure,
            # or the first gate of every circuit when noise > 0).
            for op in instructions[(boundary_start if preamble_sim is not None else 0):]:
                self._apply_op(op)

            if not self._sample_measure and len(self._sample_qubits) > 0:
                self._data += [
                    bin(self._classical_memory)[2:].zfill(self._number_of_clbits)
                ]
                self._sample_qubits   = []
                self._sample_clbits   = []
                self._sample_cregbits = []

        if self._sample_measure and len(self._sample_qubits) > 0:
            self._data = self._add_sample_measure(
                self._sample_qubits, self._sample_clbits, self._shots
            )

        counts = dict(Counter(self._data))
        # Convert bit-string keys to hex format expected by Qiskit result
        hex_counts = {'0x%x' % int(k, 2): v for k, v in counts.items()}

        return ExperimentResult(
            shots=self._shots,
            success=True,
            data=ExperimentResultData(counts=hex_counts, memory=['0x%x' % int(k, 2) for k in self._data]),
            status='DONE',
            header={'name': experiment.name,
                    'n_qubits': n_qubits,
                    'creg_sizes': [[r.name, r.size] for r in experiment.cregs],
                    'memory_slots': self._number_of_clbits},
        )

    def _apply_op(self, operation):
        name = operation['name']

        if name in ('id', 'barrier'):
            return

        # Handle conditionals
        conditional = operation.get('conditional')
        if isinstance(conditional, int):
            if not ((self._classical_register >> conditional) & 1):
                return
        elif conditional is not None:
            mask = int(conditional.mask, 16)
            if mask > 0:
                value = self._classical_memory & mask
                while (mask & 0x1) == 0:
                    mask  >>= 1
                    value >>= 1
                if value != int(conditional.val, 16):
                    return

        qubits = operation['qubits']
        params = operation['params']

        if name in ('u1', 'p'):
            self._sim.u(qubits[0], 0, 0, float(params[0]))
        elif name == 'u2':
            self._sim.u(qubits[0], math.pi / 2, float(params[0]), float(params[1]))
        elif name in ('u3', 'u'):
            self._sim.u(qubits[0], float(params[0]), float(params[1]), float(params[2]))
        elif name == 'r':
            p1 = float(params[1])
            self._sim.u(qubits[0], float(params[0]), p1 - math.pi/2, -p1 + math.pi/2)
        elif name == 'rx':
            self._sim.r(Pauli.PauliX, float(params[0]), qubits[0])
        elif name == 'ry':
            self._sim.r(Pauli.PauliY, float(params[0]), qubits[0])
        elif name == 'rz':
            self._sim.r(Pauli.PauliZ, float(params[0]), qubits[0])
        elif name == 'h':
            self._sim.h(qubits[0])
        elif name == 'x':
            self._sim.x(qubits[0])
        elif name == 'y':
            self._sim.y(qubits[0])
        elif name == 'z':
            self._sim.z(qubits[0])
        elif name == 's':
            self._sim.s(qubits[0])
        elif name == 'sdg':
            self._sim.adjs(qubits[0])
        elif name == 'sx':
            self._sim.sx(qubits[0])
        elif name == 'sxdg':
            self._sim.adjsx(qubits[0])
        elif name == 't':
            self._sim.t(qubits[0])
        elif name == 'tdg':
            self._sim.adjt(qubits[0])
        elif name == 'cx':
            self._sim.cx(qubits[0], qubits[1])
        elif name == 'cy':
            self._sim.cy(qubits[0], qubits[1])
        elif name == 'cz':
            self._sim.cz(qubits[0], qubits[1])
        elif name == 'dcx':
            self._sim.cx(qubits[0], qubits[1])
            self._sim.cx(qubits[1], qubits[0])
        elif name == 'swap':
            self._sim.swap(qubits[0], qubits[1])
        elif name == 'iswap':
            self._sim.iswap(qubits[0], qubits[1])
        elif name in ('iswap_dg', 'adjiswap'):
            self._sim.adjiswap(qubits[0], qubits[1])
        elif name == 'reset':
            for q in qubits:
                if self._sim.m(q):
                    self._sim.x(q)
        elif name == 'measure':
            clbits = operation['memory']
            self._sample_qubits   += qubits
            self._sample_clbits   += clbits
            self._sample_cregbits += [-1] * len(qubits)

            if not self._sample_measure:
                for idx in range(len(qubits)):
                    outcome = self._sim.m(qubits[idx])
                    clbit   = clbits[idx]
                    clmask  = 1 << clbit
                    self._classical_memory = (
                        (self._classical_memory & ~clmask) | (outcome << clbit)
                    )
                    self._classical_register = (
                        (self._classical_register & ~clmask) | (outcome << clbit)
                    )
        elif name == 'bfunc':
            mask     = int(operation.get('mask', '0x0'), 16)
            relation = operation.get('relation', '==')
            val      = int(operation.get('val', '0x0'), 16)
            cregbit  = operation.get('register', 0)
            cmembit  = operation.get('memory_bit', None)
            compared = (self._classical_register & mask) - val
            outcome = {
                '==': compared == 0, '!=': compared != 0,
                '<':  compared <  0, '<=': compared <= 0,
                '>':  compared >  0, '>=': compared >= 0,
            }.get(relation)
            if outcome is None:
                raise QrackError("Invalid boolean function relation: %s" % relation)
            regbit = 1 << cregbit
            self._classical_register = (
                (self._classical_register & ~regbit) | (int(outcome) << cregbit)
            )
            if cmembit is not None:
                membit = 1 << cmembit
                self._classical_memory = (
                    (self._classical_memory & ~membit) | (int(outcome) << cmembit)
                )
        else:
            raise QrackError(
                '%s encountered unrecognized operation "%s"' % (self.name, name)
            )

    def _add_sample_measure(self, sample_qubits, sample_clbits, num_samples):
        measure_qubit = list(sample_qubits)
        measure_clbit = list(sample_clbits)

        if num_samples == 1:
            sample    = self._sim.m_all()
            result    = 0
            for idx in range(len(measure_qubit)):
                qubit_outcome = (sample >> measure_qubit[idx]) & 1
                result |= qubit_outcome << idx
            measure_results = [result]
        else:
            measure_results = self._sim.measure_shots(measure_qubit, num_samples)

        data = []
        for sample in measure_results:
            for idx in range(len(measure_qubit)):
                qubit_outcome = (sample >> idx) & 1
                clbit  = measure_clbit[idx]
                clmask = 1 << clbit
                self._classical_memory = (
                    (self._classical_memory & ~clmask) | (qubit_outcome << clbit)
                )
            data.append(bin(self._classical_memory)[2:].zfill(self._number_of_clbits))

        return data
