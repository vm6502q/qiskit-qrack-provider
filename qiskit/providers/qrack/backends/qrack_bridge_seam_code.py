# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# By (Anthropic) Claude and Dan Strano.

"""Error-corrected single-qubit interfaces between QrackBridge patches.

Each patch has one logical "interface" qubit per seam that it touches. An interface qubit is encoded in a small CSS code
that straddles its seam: most of the block is in its own patch, and the "guest" qubits are across the seam. The guests
hold no logical information, so whatever happens to them is a located, correctable error.

Couplers between patches act ONLY between interface qubits. (A qubit that needs to cross is first swapped into the
interface, inside of its patch, where gates are exact.) After each one, the stabilizers of the blocks on the seams that it
crossed are measured, and the correction on the guests is applied.

The own-patch part of a block supports both of its logical operators, so an in-patch unitary ("fold") reduces the logical
qubit to one physical qubit. That lets any gate act on an interface qubit, not just transversal ones. Truncation does not
depend on the basis on either side of its cut, so a folded block is as protected as an unfolded one.
"""

import itertools

from ..qrackerror import QrackError

# "fold" takes Z_L and X_L to Z and X of qubit 0. The guests are the last qubits of the block.
SEAM_CODES = {
    # [[4,1,2]]: corrects 1 located error
    "four": {
        "n": 4, "guests": (3,), "x_checks": ((0, 1, 2, 3),), "z_checks": ((0, 1), (2, 3)),
        "fold": ((2, 0), (0, 1)),
    },
    # Steane [[7,1,3]]: corrects 2 located errors, or any 1
    "steane": {
        "n": 7, "guests": (5, 6), "x_checks": ((3, 4, 5, 6), (1, 2, 5, 6), (0, 2, 4, 6)),
        "z_checks": ((3, 4, 5, 6), (1, 2, 5, 6), (0, 2, 4, 6)),
        "fold": ((1, 0), (2, 0), (0, 1), (0, 2)),
    },
    # Shor [[9,1,3]]: corrects 2 located errors, or any 1. Qubits (0, 1, 2), (3, 4, 5), (6, 7, 8) are the triples.
    # (X_L = X0 X1 X2 and Z_L = Z0 Z3 Z6, so |0_L> is reached from |0...0> by X checks alone, as for the other codes.)
    "shor": {
        "n": 9, "guests": (7, 8), "x_checks": ((0, 1, 2, 3, 4, 5), (3, 4, 5, 6, 7, 8)),
        "z_checks": ((0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8)),
        "fold": ((3, 0), (6, 0), (0, 1), (0, 2)),
    },
}


def _decoder(checks, code):
    """Syndrome -> qubits to flip: errors on the guests first, and then any single error"""
    table = {}
    n_guests = len(code["guests"])
    errors = [e for r in range(n_guests + 1) for e in itertools.combinations(code["guests"], r)]
    for e in errors + [(q,) for q in range(code["n"])]:
        table.setdefault(tuple(sum(q in c for q in e) & 1 for c in checks), e)
    return table


class SeamCodedBridge:
    """Runs circuits by logical slot, (contiguous in each patch,) on a QrackBridge with encoded interface qubits."""

    @staticmethod
    def sides(patches, wrap):
        """The seams of each patch, as neighbor patches"""
        if wrap and patches > 2:
            return [[(p - 1) % patches, (p + 1) % patches] for p in range(patches)]
        return [[x for x in (p - 1, p + 1) if 0 <= x < patches] for p in range(patches)]

    @classmethod
    def overhead(cls, code, patches, wrap):
        """Most physical qubits per patch beyond its logical ones"""
        # Its own blocks less their logical qubits, the neighbors' guests, and a syndrome qubit
        c = SEAM_CODES[code]
        return max(len(s) for s in cls.sides(patches, wrap)) * (c["n"] - 1) + 1

    def __init__(self, bridge, partition, patch_width, patches, wrap, code="four", correct=True):
        self.bridge, self.code, self.is_correcting = bridge, SEAM_CODES[code], correct
        self.patches, self.is_ring = patches, wrap and patches > 2
        self.corrections = self.rounds = self.couplers = 0
        c, sides = self.code, self.sides(patches, wrap)
        free = [list(range(p * patch_width, (p + 1) * patch_width)) for p in range(patches)]
        self.ancilla = [f.pop(0) for f in free]
        self.blocks = {}  # (patch, neighbor): physical qubits
        for p, neighbors in enumerate(sides):
            for x in neighbors:
                self.blocks[p, x] = [
                    free[x if i in c["guests"] else p].pop(0) for i in range(c["n"])
                ]
        self.decoders = _decoder(c["z_checks"], c), _decoder(c["x_checks"], c)
        # A home is a physical qubit, or the key of a block.
        self.home, self.patch, self.tenant = {}, {}, {}
        for p, slots in enumerate(partition):
            homes = [(p, x) for x in sides[p]]
            if len(slots) < len(homes) or len(slots) - len(homes) > len(free[p]):
                raise QrackError("Seam-coded patches do not fit.")
            homes += free[p]
            for s, h in zip(slots, homes):
                self.home[s], self.patch[s], self.tenant[h] = h, p, s
        for b in self.blocks.values():
            self._encode_zero(b)

    # --- blocks -----------------------------------------------------------------------

    def _encode_zero(self, b):
        # Each X check has a qubit that is in no other X check.
        checks = self.code["x_checks"]
        with self.bridge.deferred():
            for i, check in enumerate(checks):
                lead = next(q for q in check if not any(q in o for j, o in enumerate(checks) if j != i))
                self.bridge.h(b[lead])
                for q in check:
                    if q != lead:
                        self.bridge.cx(b[lead], b[q])

    def _fold(self, homes, inverse=False):
        """Physical qubits that stand for these homes, until _fold(homes, True)"""
        for h in homes:
            if isinstance(h, tuple):
                b = self.blocks[h]
                for c, t in (self.code["fold"][::-1] if inverse else self.code["fold"]):
                    self.bridge.cx(b[c], b[t])
        return [self.blocks[h][0] if isinstance(h, tuple) else h for h in homes]

    def _measure_check(self, key, check, basis):
        s, b, a = self.bridge, self.blocks[key], self.ancilla[key[0]]
        with s.deferred():
            if basis == "X":
                s.h(a)
            for i in check:
                if basis == "X":
                    s.cx(a, b[i])
                else:
                    s.cx(b[i], a)
            if basis == "X":
                s.h(a)
        bit = int(s.m(a))
        if bit:
            s.x(a)
        return bit

    def correct(self, p, x, max_rounds=3):
        """Syndrome measurement and correction for both blocks on the seam between patches p and x"""
        c = self.code
        for key in ((p, x), (x, p)):
            for _ in range(max_rounds):
                self.rounds += 1
                is_clean = True
                for basis, checks, table in zip("ZX", (c["z_checks"], c["x_checks"]), self.decoders):
                    syndrome = tuple(self._measure_check(key, check, basis) for check in checks)
                    if any(syndrome):
                        is_clean = False
                        self.corrections += 1
                        for i in table.get(syndrome, ()):
                            (self.bridge.x if basis == "Z" else self.bridge.z)(self.blocks[key][i])
                if is_clean:
                    break

    # --- circuit ------------------------------------------------------------------------

    def _path(self, p, x):
        """Patches from p to x, by the shorter way"""
        n = self.patches
        step = 1 if x > p else -1
        if self.is_ring and 2 * abs(x - p) > n:
            step = -step
        out = [p]
        while out[-1] != x:
            out.append((out[-1] + step) % n)
        return out

    def _enter(self, slot, key):
        """Swap a slot into an interface of its own patch."""
        old = self.home[slot]
        if old == key:
            return
        self.bridge.swap(*self._fold((old, key)))
        self._fold((old, key), True)
        other = self.tenant.get(key)
        self.home[slot], self.tenant[key] = key, slot
        if other is None:
            del self.tenant[old]
        else:
            self.home[other], self.tenant[old] = old, other

    def apply(self, op, slots):
        ps = [self.patch[s] for s in slots]
        if len(set(ps)) == 1:
            homes = [self.home[s] for s in slots]
            self.bridge._apply_qiskit_op(op, self._fold(homes))
            self._fold(homes, True)
            return
        if len(slots) != 2:
            raise QrackError("With seam_code, gates on 3 or more qubits must be inside a patch.")
        a, b = slots
        if op.name in ("swap", "iswap", "iswap_dg"):
            # The SWAP part is only a relabeling.
            if op.name != "swap":
                for s in slots:
                    homes = [self.home[s]]
                    q, = self._fold(homes)
                    (self.bridge.s if op.name == "iswap" else self.bridge.adjs)(q)
                    self._fold(homes, True)
                self._couple(a, b, lambda x, y: self.bridge.cz(x, y))
            ha, hb = self.home[a], self.home[b]
            self.home[a], self.home[b], self.tenant[ha], self.tenant[hb] = hb, ha, b, a
            self.patch[a], self.patch[b] = self.patch[b], self.patch[a]
            return
        self._couple(a, b, lambda x, y: self.bridge._apply_qiskit_op(op, [x, y]))

    def _couple(self, a, b, gate):
        path = self._path(self.patch[a], self.patch[b])
        homes = (path[0], path[1]), (path[-1], path[-2])
        self._enter(a, homes[0])
        self._enter(b, homes[1])
        gate(*self._fold(homes))
        self._fold(homes, True)
        self.couplers += 1
        if self.is_correcting:
            for p, x in zip(path, path[1:]):
                self.correct(p, x)

    # --- output -------------------------------------------------------------------------

    def measure_shots(self, slots, shots):
        homes = [self.home[s] for s in slots]
        out = self.bridge.measure_shots(self._fold(homes), shots)
        self._fold(homes, True)
        return out

    def pauli_expectation(self, slots, paulis):
        homes = [self.home[s] for s in slots]
        out = self.bridge.pauli_expectation(self._fold(homes), paulis)
        self._fold(homes, True)
        return out
