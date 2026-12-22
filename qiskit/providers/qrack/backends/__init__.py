# (C) Copyright Daniel Strano and the Qrack contributors, 2019.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Qrack Backends."""

from .qasm_simulator import QasmSimulator
from .ace_qasm_simulator import AceQasmSimulator
try:
    # Needs a pyqrack release that has QrackShorSeamBackend.
    from .shor_seam_qasm_simulator import ShorSeamQasmSimulator, size_bulk_qubits
except ImportError:
    ShorSeamQasmSimulator = None
from .qstabilizer_qasm_simulator import QStabilizerQasmSimulator
from .qrack_bridge_simulator import QrackBridgeSimulator
from .qrack_bridge_gates import FSimGate, ISwapDgGate
from .qrack_bridge_transpiler import (
    QrackBridgeUnroll,
    QrackBridgePatchLayout,
    QrackBridgeSplitCrossPatchControls,
    generate_qrack_bridge_pass_manager,
)
