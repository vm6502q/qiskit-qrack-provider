# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# By (Anthropic) Claude and Dan Strano.

"""Exact rewrites that spend fewer bonds when a terminal-measurement circuit runs on QrackBridge.

plan_circuit() takes a flat list of (operation, qubits) and returns the operations to run on the bridge, by physical
slot. None of its steps is an approximation:

    1. Fuse: CZ followed by SWAP, iSWAP or iSWAP^dagger on the same pair is one swap-like coupler and local gates.
       RZZ is one controlled phase and local gates.
    2. Postpone: couplers that only permute or phase basis states, with nothing but measurement after them, are applied
       to the samples instead.
    3. Place: assign qubits to patches so that couplers create as little entanglement as possible across cuts, from many
       starting points. A coupler's weight is its operator entanglement: 1 for CX or CZ, 2 for SWAP or iSWAP, and less
       for a weak controlled phase.
    4. Relabel: a swap-like coupler between patches is either run as is, (at 2 bond qubits per cut,) or its SWAP part is
       only a relabeling of slots, (leaving none, or one CZ,) whichever costs less given all of the couplers to come. Across more than one cut,
       "relabel_far" always relabels it, to save memory.
"""

import functools
import math

import numpy as np

from qiskit.circuit import ControlledGate
from qiskit.circuit.library import CPhaseGate, CZGate, PhaseGate, SdgGate, SGate, SwapGate, iSwapGate

from .qrack_bridge_transpiler import bridge_partition, patch_distance_matrix

_SWAP_LIKE = ("swap", "iswap", "iswap_dg")
_DIAGONAL = frozenset(("id", "z", "s", "sdg", "t", "tdg", "p", "u1", "rz", "cz", "cp", "cu1", "crz", "ccz", "mcp"))
_PERMUTATION = frozenset(("x", "y", "cx", "cy", "ccx", "mcx", "cswap") + _SWAP_LIKE)


@functools.lru_cache(maxsize=4096)
def _phase_entanglement(phase):
    s = np.array([math.cos(phase / 4) ** 2, math.sin(phase / 4) ** 2])
    s = s[s > 1e-15]
    return float(-np.sum(s * np.log2(s)))


def _matrix_entanglement(m):
    s = np.linalg.svd(np.asarray(m).reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4), compute_uv=False) ** 2
    s = s / s.sum()
    s = s[s > 1e-12]
    return float(-np.sum(s * np.log2(s)))


def coupler_weight(op):
    """Operator entanglement of a 2-qubit gate, in (e)bits"""
    if op.name in ("cx", "cy", "cz", "ch"):
        return 1.0
    if op.name in _SWAP_LIKE:
        return 2.0
    if op.name in ("cp", "cu1"):
        return _phase_entanglement(round(float(op.params[0]), 12))
    try:
        return _matrix_entanglement(op.to_matrix())
    except Exception:  # (no matrix)
        return 1.0


def fuse(ops):
    out, last = [], {}  # last[q]: index in "out" of the last operation on q
    for op, qs in ops:
        name = op.name
        if name in _SWAP_LIKE:
            k = last.get(qs[0])
            if (k is not None) and (k == last.get(qs[1])) and (out[k][0].name == "cz") and \
                    (out[k][0].ctrl_state == 1) and (set(out[k][1]) == set(qs)):
                # iSWAP = SWAP CZ (S (x) S)
                out[k] = None
                local, op = {
                    "swap": (SdgGate(), iSwapGate()), "iswap": (SGate(), SwapGate()), "iswap_dg": (SdgGate(), SwapGate())
                }[name]
                out += [(local, [q]) for q in qs]
        elif name == "rzz":
            t = float(op.params[0])
            out += [(PhaseGate(t), [q]) for q in qs]
            op = CPhaseGate(-2 * t)
        for q in qs:
            last[q] = len(out)
        out.append((op, qs))

    return [x for x in out if x is not None]


def postpone(ops):
    """Split off the operations that can be applied to measured samples: returns (quantum, classical)."""
    keep, late, closed = [], [], set()
    for op, qs in reversed(ops):
        if op.name == "barrier":
            continue
        if not closed.intersection(qs) and (op.name in _DIAGONAL or op.name in _PERMUTATION):
            if op.name in _PERMUTATION:
                late.append((op, qs))
        else:
            closed.update(qs)
            keep.append((op, qs))
    return keep[::-1], late[::-1]


def apply_late(late, bits):
    """Apply postponed operations to samples: bits[q] is a boolean array over shots."""
    for op, qs in late:
        name = op.name
        if name in _SWAP_LIKE:
            bits[qs[0]], bits[qs[1]] = bits[qs[1]], bits[qs[0]]
            continue
        n_ctrl = op.num_ctrl_qubits if isinstance(op, ControlledGate) else 0
        on = True
        for i in range(n_ctrl):
            on = on & (bits[qs[i]] == bool((op.ctrl_state >> i) & 1))
        if name == "cswap":
            a, b = qs[1:]
            diff = on & (bits[a] ^ bits[b])
            bits[a], bits[b] = bits[a] ^ diff, bits[b] ^ diff
        else:
            bits[qs[-1]] = bits[qs[-1]] ^ on
    return bits


def _pairs(ops):
    """(position, a, b, weight) for each pair of qubits that an operation couples"""
    for k, (op, qs) in enumerate(ops):
        if op.name == "barrier" or len(qs) < 2:
            continue
        w = coupler_weight(op) if len(qs) == 2 else 1.0 / (len(qs) - 1)
        for i, a in enumerate(qs):
            for b in qs[i + 1:]:
                yield k, a, b, w


def _descend(weights, dist, p):
    """Best pairwise exchange, until none improves. (Free slots are nodes without weight.)"""
    n = len(p)
    rows = np.arange(n)
    for _ in range(8 * n):
        g = (weights @ dist[p])[:, p]
        own = g[rows, rows]
        delta = g - own[:, None]
        delta = delta + delta.T + 2 * weights * dist[p][:, p]
        delta[p[:, None] == p[None, :]] = 0
        i, j = divmod(int(np.argmin(delta)), n)
        if delta[i, j] > -1e-9:
            break
        p[i], p[j] = p[j], p[i]
    return 0.5 * float(np.sum(weights * dist[p][:, p])), p


def place(weights, patches, wrap, restarts, seed):
    """Patch of each node, and the total cost (ebits times cuts crossed)"""
    n = len(weights)
    dist = patch_distance_matrix(patches, wrap)
    blocks = np.array([p for p, qs in enumerate(bridge_partition(n, patches)) for _ in qs])
    starts = [blocks.copy()]
    if patches > 1 and weights.any():
        # Cut up the smoothest orderings of the interaction graph.
        lap = np.diag(weights.sum(axis=1)) - weights
        vec = np.linalg.eigh(lap)[1]
        for k in range(1, min(6, n)):
            p = np.empty(n, dtype=int)
            p[np.argsort(vec[:, k], kind="stable")] = blocks
            starts.append(p)
        rng = np.random.default_rng(seed)
        starts += [rng.permutation(blocks) for _ in range(restarts)]
    return min((_descend(weights, dist, p) for p in starts), key=lambda x: x[0])


def plan_circuit(ops, n_qubits, patches, wrap, restarts=16, relabel=True, seed=0, relabel_far=False):
    """Returns (bridge operations by slot, final slot of each qubit, postponed operations, statistics).

    "relabel_far" always relabels swap-like couplers across 2 cuts or more. (See below.)
    """
    ops, late = postpone(fuse(ops))

    future = np.zeros((n_qubits, n_qubits))
    per_op = {}
    for k, a, b, w in _pairs(ops):
        future[a, b] += w
        future[b, a] += w
        per_op.setdefault(k, []).append((a, b, w))
    cost, patch = place(future, patches, wrap, restarts, seed)
    dist = patch_distance_matrix(patches, wrap)

    slots = [list(qs) for qs in bridge_partition(n_qubits, patches)]
    slot = [slots[p].pop(0) for p in patch]
    out, spent, relabeled, bridged = [], 0.0, 0, 0
    for k, (op, qs) in enumerate(ops):
        for a, b, w in per_op.get(k, ()):
            future[a, b] -= w
            future[b, a] -= w
        if relabel and op.name in _SWAP_LIKE:
            a, b = qs
            pa, pb = patch[a], patch[b]
            residual = 0.0 if op.name == "swap" else 1.0
            others = np.ones(n_qubits, dtype=bool)
            others[[a, b]] = False
            to_a, to_b = dist[pa][patch], dist[pb][patch]
            fa, fb = future[a] * others, future[b] * others
            change = fa @ to_b + fb @ to_a - fa @ to_a - fb @ to_b
            # (Run as is over 2 cuts or more, a swap-like coupler grows the patches between by 16 times, in host memory.)
            if (pa != pb) and ((relabel_far and (dist[pa, pb] > 1)) or (change - (2.0 - residual) * dist[pa, pb] < -1e-9)):
                if residual:
                    local = SGate() if op.name == "iswap" else SdgGate()
                    out += [(local, [slot[a]]), (local, [slot[b]]), (CZGate(), [slot[a], slot[b]])]
                    spent += dist[pa, pb]
                    bridged += 1
                slot[a], slot[b] = slot[b], slot[a]
                patch[a], patch[b] = pb, pa
                relabeled += 1
                continue
        crossed = sum(w * dist[patch[a], patch[b]] for a, b, w in per_op.get(k, ()))
        spent += crossed
        bridged += crossed > 0
        out.append((op, [slot[q] for q in qs]))

    return out, slot, late, {
        "placement_cost": float(cost), "bridged_cost": float(spent), "bridged_gates": int(bridged), "relabeled_swaps": relabeled,
        "postponed_gates": len(late),
    }
