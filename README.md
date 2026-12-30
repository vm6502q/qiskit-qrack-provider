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
