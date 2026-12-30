# qiskit-qrack-provider

This repository contains a Qrack provider for Qiskit. You must [install PyQrack](https://pypi.org/project/pyqrack/) to use it.

**Performance can benefit greatly from following the [Qrack repository "Quick Start" and "Power user considerations."](https://github.com/unitaryfund/qrack/blob/main/README.md#quick-start)**

Qrack is a GPU-accelerated simulator with optional pure-CPU and CPU/GPU-hybrid simulation, scaling from minimalist systems to multiple GPUs for high performance, with novel near-Clifford, Schmidt-decomposition, quantum binary decision diagram (QBDD), light-cone optimization, state vector, and other simulation techniques. This repository provides the Qrack `QasmSimulator`.

This provider is based on and adapted from work by the IBM Qiskit Team and QCGPU's creator, Adam Kelly. Attribution is noted in content files, where appropriate. Original contributions and adaptations were made by Daniel Strano of the VM6502Q/Qrack Team.

To use, in Qiskit:
```python
from qiskit.providers.qrack import Qrack

backend = Qrack.get_backend('qasm_simulator')
```

For example, for use with [unitaryfund/mitiq](https://github.com/unitaryfund/mitiq), creating a (noiseless) `executor` can be as simple as follows:
```python
from qiskit.providers.qrack import Qrack

def executor(circuit, shots=1000):
    """Executes the input circuit and returns the noisy expectation value <A>, where A=|0><0|.
    """
    # Use the Qrack QasmSimulator backend, (but it's specifically noiseless)
    ideal_backend = Qrack.get_backend('qasm_simulator')

    # Append measurements
    circuit_to_run = circuit.copy()
    circuit_to_run.measure_all()

    # Run and get counts
    print(f"Executing circuit with {len(circuit)} gates using {shots} shots.")
    job = ideal_backend.run(circuit_to_run, shots=shots)
    counts = job.result().get_counts()

    # Compute expectation value of the observable A=|0><0|
    return counts["0"] / shots
```

Generally, you will need to adapt the above `executor` snippet to your particular purpose.

## Four bridged patches, sized to a GPU

`QrackBridgeQuadSimulator` (`"qrack_bridge_quad_simulator"`) is a 2-by-2 torus of `QrackBridge` patches. Each patch, with its bond qubits, fits one allocation segment of a typical 16 GB GPU. By default, that is 80 qubits, with up to 4 bond qubits per seam.

```python
from qiskit.providers.qrack import QrackBridgeQuadSimulator

backend = QrackBridgeQuadSimulator()                                          # 80 qubits, 4 patches of up to 2 GiB
backend = QrackBridgeQuadSimulator(patch_qubits=26)                           # 72 qubits, for a 4 GB GPU
backend = QrackBridgeQuadSimulator(n_qubits=40, max_bonds=9, wrap=False)      # same patch size: fewer qubits, more bonds

result = backend.run(circuit, shots=1024).result()
result.results[0].metadata["fidelity_estimate"]
```

`run()` maps the circuit for itself: it assigns qubits to patches to minimize entanglement across seams, merges `cz` with `swap` or `iswap`, turns swaps between patches into relabeling where that is cheaper, and postpones final permutations to the samples. None of this is an approximation, and results are in terms of the circuit's own qubits. Set `auto_map=False` to run a circuit exactly as given. Only truncation, at `max_bonds`, is approximate.

Plan on host memory of about 4 to 6 times the size of all four patches. `wrap=False` opens the torus to a chain, which samples much faster and suits `max_bonds` of 5 or more.

## Coherent ACE patches

`AceLiveQasmSimulator` splits a wide circuit into patches, like `AceQasmSimulator`, but entanglement between patches is carried coherently, on a budget of `max_bonds` qubits per patch. The simulation is exact, until a circuit needs more than that. The result header says so, if it does:

```python
from qiskit import QuantumCircuit, transpile
from qiskit.providers.qrack import AceLiveQasmSimulator

backend = AceLiveQasmSimulator(max_bonds=4)  # 40 qubits, in 2 patches of 20
circuit = QuantumCircuit(40)
circuit.h(0)
for i in range(39):
    circuit.cx(i, i + 1)
circuit.measure_all()

result = backend.run(transpile(circuit, backend), shots=1024).result()
print(result.get_counts())
print(result.results[0].header["truncations"])  # 0, if the seams caused no approximation
```

Couplers between patches consume the budget, so it helps to keep the qubits that interact most in the same patch, according to `backend.get_patches()`. The default needs up to 4 GiB of GPU memory. (Reduce `n_qubits` for less.)

(Happy Qracking! You rock!)

----

License: [Apache License Version 2.0](https://github.com/vm6502q/qiskit-qrack-provider/blob/master/LICENSE),
Copyright (c) Daniel Strano and the Qrack contributors 2017-2024. All rights reserved.
