# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# By (Anthropic) Claude and Dan Strano.

"""QrackBridgeQuadSimulator: four bridged patches, each sized to one GPU allocation segment."""

import numpy as np

from qiskit.circuit import Parameter
from qiskit.circuit.library import RZZGate
from qiskit.converters import circuit_to_dag
from qiskit.transpiler import InstructionProperties

from pyqrack import QrackBridge

from ..qrackerror import QrackError
from .qrack_bridge_mapper import apply_late, plan_circuit
from .qrack_bridge_simulator import QrackBridgeSimulator
from .qrack_bridge_transpiler import QrackBridgeUnroll, is_bridge_native


class _Unroll(QrackBridgeUnroll):
    """As QrackBridgeUnroll, but the mapper runs RZZ as a single coupler."""

    def run(self, dag):
        from .qrack_bridge_transpiler import _expand
        changed = True
        while changed:
            changed = False
            for node in dag.op_nodes():
                if node.op.name != "rzz" and not is_bridge_native(node.op):
                    _expand(dag, node)
                    changed = True
        return dag


class QrackBridgeQuadSimulator(QrackBridgeSimulator):
    """Qiskit back end for a 2-by-2 torus of QrackBridge patches, sized for one GPU.

    Each patch, with its bond qubits, is a state vector of up to "patch_qubits" qubits: 2^(patch_qubits + 3) bytes in
    single precision. The default of 28 is 2 GiB per patch. That is what fits in one allocation segment on most 16 GB
    GPUs, which allow a quarter of their memory (typically just under 4 GiB) per allocation. The total is 8 GiB for
    four patches. (Patches are released from the GPU while they are rewritten, so that is also the peak.) Use 29 if your
    device really allows 4 GiB per allocation, and 27 or 26 for an 8 GB or 4 GB GPU. Couplers between patches, and
    sampling, also work in host memory: plan on about 4 to 6 times the size of all four patches, (32 to 48 GB at the
    default,) or choose a smaller patch_qubits.

    Every patch touches two seams, so the width is n_qubits = 4 * (patch_qubits - 2 * max_bonds): 80 qubits at the
    default of max_bonds=4. (Set n_qubits for fewer.)

    wrap=True joins the patches in a ring, which is what a 2-by-2 torus is. wrap=False opens it to a chain. Either way,
    any two qubits can couple, in any patches. The torus keeps more fidelity at equal patch size. The chain samples many
    times faster, and it is the better choice for max_bonds of 5 or more, where a ring becomes slow.

    Width trades against bonds at the same patch size: n_qubits=40, max_bonds=9, wrap=False needs the same patches as the
    default, with half of the qubits and far more fidelity per coupler.

    With "auto_map" (the default), run() places qubits in patches for itself, and rewrites couplers to create less
    entanglement between patches, without approximation: see qrack_bridge_mapper.py. Results are always in terms of the
    circuit's own qubits, whichever patches they ran in. Circuits with mid-circuit measurement or classical control run unmapped.
    """

    DEFAULT_OPTIONS = {
        **QrackBridgeSimulator.DEFAULT_OPTIONS,
        "patches": 4,
        "patch_qubits": 28,
        "n_qubits": None,  # None: 4 * (patch_qubits - 2 * max_bonds)
        "max_bonds": 4,
        "wrap": True,
        "auto_map": True,
        "map_restarts": 32,
    }

    def __init__(self, provider=None, **fields):
        super().__init__(provider=provider, **fields)
        self.name = "qrack_bridge_quad_simulator"
        self.description = "Four bridged Qrack patches, each sized to one GPU allocation segment"

    def _check_topology(self):
        o = self._options
        room = o.patch_qubits - 2 * o.max_bonds
        if room < 1:
            raise QrackError("patch_qubits must be more than 2 * max_bonds.")
        if o.n_qubits is None:
            o.update_options(n_qubits=o.patches * room)
        if o.n_qubits > o.patches * room:
            raise QrackError(
                "%d qubits do not fit: with patch_qubits=%d and max_bonds=%d, the most is %d."
                % (o.n_qubits, o.patch_qubits, o.max_bonds, o.patches * room)
            )
        super()._check_topology()

    def set_options(self, **fields):
        if ("patch_qubits" in fields or "max_bonds" in fields) and "n_qubits" not in fields:
            fields["n_qubits"] = None  # resize to fit
        super().set_options(**fields)

    @property
    def target(self):
        if self._target is None:
            tgt = super().target
            tgt.add_instruction(RZZGate(Parameter("theta")), {
                pair: InstructionProperties(error=props.error) for pair, props in tgt["cz"].items()
            })
        return self._target

    def run(self, run_input, **options):
        if options.get("max_bonds", 0) > self._options.max_bonds:
            raise QrackError("Raise max_bonds with set_options(), so that the patches can be resized; not in run().")
        if "patch_qubits" in options:
            raise QrackError("Change patch_qubits with set_options(), not in run().")
        return super().run(run_input, **options)

    def _run_circuit(self, bridge, circ, opts, shots):
        if not opts["auto_map"] or QrackBridge._qiskit_is_dynamic(circ):
            return super()._run_circuit(bridge, circ, opts, shots)

        dag = _Unroll().run(circuit_to_dag(circ))
        index = {q: i for i, q in enumerate(dag.qubits)}
        cindex = {c: i for i, c in enumerate(dag.clbits)}
        ops, measured = [], {}
        for node in dag.topological_op_nodes():
            qs = [index[q] for q in node.qargs]
            if node.op.name == "measure":
                measured[cindex[node.cargs[0]]] = qs[0]
            elif node.op.name not in ("reset", "id", "delay"):
                # (Here, resets are only on untouched qubits.)
                ops.append((node.op, qs))

        out, slot, late, stats = plan_circuit(
            ops, opts["n_qubits"], opts["patches"], opts["wrap"], restarts=opts["map_restarts"],
            relabel_far=(-(-opts["n_qubits"] // opts["patches"]) + 2 * opts["max_bonds"]) > 22
        )
        for op, qs in out:
            bridge._apply_qiskit_op(op, qs)
        if not measured or shots < 1:
            return [], stats

        need = sorted(set(measured.values()) | {q for _, qs in late for q in qs})
        raw = bridge.measure_shots([slot[q] for q in need], shots)
        bits = {q: np.fromiter(((s >> j) & 1 for s in raw), dtype=bool, count=shots) for j, q in enumerate(need)}
        bits = apply_late(late, bits)
        words = [0] * shots
        for c, q in measured.items():
            for s in np.flatnonzero(bits[q]):
                words[s] |= 1 << c
        return [format(w, "0%db" % circ.num_clbits) for w in words], stats
