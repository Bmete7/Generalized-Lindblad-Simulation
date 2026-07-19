"""Build swap-preserving Lindbladian circuits and save as QASM.

This script reproduces the PennyLane-style logic in Qiskit:
- apply each dilated unitary on the principal register,
- after every second unitary, SWAP qubit 0 with the next ancilla qubit,
- stop once `no_of_iterations` swaps have been applied.

It saves the transpiled QASM file into the same experiment directory
under `data/experiments/...`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qiskit import QuantumCircuit

import utils
from generate_optimized_gates import (
    save_qiskit_as_qasm,
    transpile_qiskit,
)


def build_swap_preserving_circuit(
    dilated_unitary,
    n_qubits: int,
    no_of_iterations: int,
) -> QuantumCircuit:
    """Create Qiskit circuit using the requested SWAP placement pattern."""
    total_qubits = n_qubits + no_of_iterations
    qc = QuantumCircuit(total_qubits)

    ancilla_idx = 0
    for i, u_step in enumerate(dilated_unitary):
        qc.unitary(u_step, list(range(n_qubits)), label=f"U_{i}")

        if i % 2 == 1:
            target = n_qubits + ancilla_idx
            qc.swap(0, target)
            ancilla_idx += 1

        if ancilla_idx == no_of_iterations:
            break

    return qc


def export_qasm_for_experiment(experiment: dict) -> dict:
    """Build and save QASM for one experiment configuration."""
    data_path = Path(utils.return_data_collection_path(experiment))
    dilated_path = utils.generate_all_pickled_K(str(data_path))

    if not Path(dilated_path).exists():
        raise FileNotFoundError(f"Missing dilated unitary file: {dilated_path}")

    dilated_unitary, n_qubits = utils.load_unitary_matrices(dilated_path)
    no_of_iterations = int(experiment["num_t"])

    # Match your PennyLane logic exactly, but in Qiskit.
    raw_circuit = build_swap_preserving_circuit(
        dilated_unitary,
        n_qubits=n_qubits,
        no_of_iterations=no_of_iterations,
    )

    basis_gates = ["rx", "rz", "cz", "swap"]
    transpiled = transpile_qiskit(raw_circuit, basis_gates)

    qasm_input = utils.generate_qasm_path(str(data_path), addition="_swap_preserving")

    save_qiskit_as_qasm(transpiled, qasm_input)

    return {
        "num_t": no_of_iterations,
        "data_path": str(data_path),
        "qasm": qasm_input,
        "total_qubits": transpiled.num_qubits,
        "ops": transpiled.size(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qiskit swap-preserving export with explicit SWAP logic"
    )
    parser.add_argument("--L", type=int, default=4)
    parser.add_argument("--J", type=float, default=1.2)
    parser.add_argument("--g", type=float, default=1.3)
    parser.add_argument("--T", type=int, default=100)
    parser.add_argument(
        "--num_t",
        type=int,
        default=None,
        help="Single repetition count. If omitted, runs all matching num_t folders.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_experiment = {"L": args.L, "J": args.J, "g": args.g, "T": args.T}
    if args.num_t is None:
        num_t_values = utils.get_all_num_t(base_experiment)
    else:
        num_t_values = [args.num_t]

    if not num_t_values:
        raise ValueError("No matching experiment folders found for the provided setup.")

    print(f"Found num_t values: {num_t_values}")
    for num_t in num_t_values:
        experiment = {**base_experiment, "num_t": int(num_t)}
        summary = export_qasm_for_experiment(experiment)

        print("-" * 70)
        print("num_t={num_t} | qubits={total_qubits} | ops={ops}".format(**summary))
        print(f"QASM: {summary['qasm']}")


if __name__ == "__main__":
    main()
