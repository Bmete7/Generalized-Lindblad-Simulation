"""
Test the effect of dilated unitaries on random initial states.
Checks if applying the first unitary decreases the energy expectation value.
"""

import numpy as np
import scipy.linalg as la
from pathlib import Path


import matplotlib.pyplot as plt
import os

from bqskit.ir.gates import CZGate as BQSKitCZGate
from generate_optimized_gates import (
    Unitary,
    calculate_approximation_error,
    compile_circuit,
    generate_full_lindbladian_circuit,
    generate_qiskit_circuit_from_unitary,
    generate_qiskit_circuit_from_unitary_with_swaps,
    phase_corrected_frobenius_norm,
    reverse_qubit_order,
    save_qiskit_as_qasm,
    transpile_qiskit,
)
from utils import generate_bqskit_output_path, generate_qasm_path

import re


def get_all_num_t(experiment: dict):
    """Scan data/experiments and return all num_t values whose folder names match
    L{L}-J{J}-g{g}-T{T}-rep{num_t}. Any of L/J/g/T can be None to act as a wildcard.

    Returns:
        list[int]: Sorted list of matching num_t values.
    """
    L = experiment["L"]
    J = experiment["J"]
    g = experiment["g"]
    T = experiment["T"]

    data_root = Path().resolve() / "data/experiments"
    pattern = re.compile(
        r"^L(?P<L>[^-]+)-J(?P<J>[^-]+)-g(?P<g>[^-]+)-T(?P<T>[^-]+)-rep(?P<num_t>\d+)$"
    )
    num_t_values = []
    for folder in data_root.iterdir():
        if not folder.is_dir():
            continue
        m = pattern.match(folder.name)
        if not m:
            continue
        if L is not None and float(m.group("L")) != float(L):
            continue
        if J is not None and float(m.group("J")) != float(J):
            continue
        if g is not None and float(m.group("g")) != float(g):
            continue
        if T is not None and float(m.group("T")) != float(T):
            continue
        num_t_values.append(int(m.group("num_t")))
    return sorted(num_t_values)


def partial_trace(rho, dimA, dimB):
    rho = rho.reshape((dimA, dimB, dimA, dimB))
    rhoA = np.trace(rho, axis1=1, axis2=3)
    rhoB = np.trace(rho, axis1=0, axis2=2)
    return rhoA, rhoB


def return_data_collection_path(experiment: dict):
    data_root = Path().resolve() / "data/experiments"
    L = experiment["L"]
    J = experiment["J"]
    g = experiment["g"]
    T = experiment["T"]
    num_t = experiment["num_t"]
    # data_collection_path = (
    #     data_root / f"L{L}-J{J}-g{g}-T{T}-T{T}"
    # )  # but save each iteration to one of the fixed ones, for easier plot generation
    data_collection_path = data_root / f"L{L}-J{J}-g{g}-T{T}-rep{num_t}"
    return str(data_collection_path)


def generate_all_pickled_K(data_path: str):
    """Given the system size L, generate the path to save all pickled K_tilde matrices.

    Args:
        L (int): The system size.
        reps (int): The number of repetitions.
        data_path (str): The root data path to save the file.
    """
    path = f"{data_path}/dilated_unitaries.pickle"

    return os.path.join(path)


# Experiment parameters
# experiment = {"L": 5, "J": 1.0, "g": 1.4, "T": 200, "num_t": 10}


def load_hamiltonian(experiment):
    """Load Hamiltonian from experiment directory."""
    L = experiment["L"]
    J = experiment["J"]
    g = experiment["g"]
    T = experiment["T"]

    data_root = Path().resolve() / "data/experiments"
    data_collection_path = data_root / f"L{L}-J{J}-g{g}-T{T}-rep{experiment['num_t']}"

    hamiltonian_path = data_collection_path / "hamiltonian.npy"
    psi0_path = data_collection_path / "psi0.npy"
    psi_GS_path = data_collection_path / "psi_GS.npy"

    H = np.load(hamiltonian_path)

    eg, ev = np.linalg.eigh(H)
    psi_GS = np.load(psi_GS_path)
    psi_0 = np.load(psi0_path)

    return H, psi_GS, psi_0


def calculate_expectation_value(psi, H):
    """Calculate <psi|H|psi>."""
    return np.real(np.vdot(psi, H @ psi))


def main():
    experiment1 = {"L": 4, "J": 1.2, "g": 1.3, "T": 100, "num_t": 20}
    experiment2 = {"L": 5, "J": 1.0, "g": 1.4, "T": 200, "num_t": 20}
    experiment3 = {"L": 6, "J": 1.5, "g": 1.3, "T": 200, "num_t": 20}
    exp = [experiment1, experiment2, experiment3]
    # experiment2 = {"L": 5, "J": 1.0, "g": 1.4, "T": 200, "num_t": 20}

    # Gate count tracking
    result_num_ts = []
    cz_before_wi, cz_after_wi = [], []
    total_before_wi, total_after_wi = [], []
    cz_before_wo, cz_after_wo = [], []
    total_before_wo, total_after_wo = [], []
    for experiment in exp:
        print(f"Experiment parameters: {experiment}")
        num_ts = get_all_num_t(experiment)
        it = num_ts[
            0
        ]  # just pick the first num_t for now, to compare across different L/J/g/T

        qasm_generated = False
        L = experiment["L"]
        J = experiment["J"]
        g = experiment["g"]
        T = experiment["T"]
        experiment["num_t"] = it
        print(f"Experiment parameters: L={L}, J={J}, g={g}, T={T}, num_t={it}")
        basis_gates = [
            "rx",
            "rz",
            "cz",
            "swap",
        ]

        print("\n2. Loading dilated unitaries...")
        data_collection_path = return_data_collection_path(experiment)
        path = generate_all_pickled_K(data_collection_path)

        dilated_unitary = np.load(path, allow_pickle=True)
        print(f"Number of unitaries available: {len(dilated_unitary)}")

        print("=" * 70)
        bqskit_output_path_wi = generate_bqskit_output_path(
            data_collection_path, addition="_with_initial_eHT"
        )
        bqskit_output_path_wo = generate_bqskit_output_path(
            data_collection_path, addition="_without_initial_eHT"
        )
        qasm_path_wi = generate_qasm_path(
            data_collection_path, addition="_with_initial_eHT"
        )
        qasm_path_wo = generate_qasm_path(
            data_collection_path, addition="_without_initial_eHT"
        )

        print(f"Processing {path}")
        U = Unitary(path)

        print(f"Unitary dimensions: {U.U[0].shape}")

        circuit_with_initial_eHT = generate_qiskit_circuit_from_unitary(U, True)
        circuit_without_initial_eHT = generate_qiskit_circuit_from_unitary(U, False)

        circuit_with_initial_eHT = transpile_qiskit(
            circuit_with_initial_eHT, basis_gates
        )
        # Stats before compilation (Qiskit circuit)
        cz_before_wi.append(circuit_with_initial_eHT.count_ops().get("cz", 0))
        total_before_wi.append(circuit_with_initial_eHT.size())

        if not qasm_generated:
            save_qiskit_as_qasm(circuit_with_initial_eHT, qasm_path_wi)

        circuit_with_initial_eHT, compiled_circuit_with_eHT = compile_circuit(
            qasm_path_wi,
            bqskit_output_path_wi,
            verbose=True,
            num_qubits=U.num_qubits,
        )
        # Stats after compilation (BQSKit circuit)
        cz_after_wi.append(compiled_circuit_with_eHT.count(BQSKitCZGate()))
        total_after_wi.append(compiled_circuit_with_eHT.num_operations)

        circuit_without_initial_eHT = transpile_qiskit(
            circuit_without_initial_eHT, basis_gates
        )
        # Stats before compilation (Qiskit circuit)
        cz_before_wo.append(circuit_without_initial_eHT.count_ops().get("cz", 0))
        total_before_wo.append(circuit_without_initial_eHT.size())

        if not qasm_generated:
            save_qiskit_as_qasm(circuit_without_initial_eHT, qasm_path_wo)

        circuit_without_initial_eHT, compiled_circuit_without_eHT = compile_circuit(
            qasm_path_wo,
            bqskit_output_path_wo,
            verbose=True,
            num_qubits=U.num_qubits,
        )
        # Stats after compilation (BQSKit circuit)
        cz_after_wo.append(compiled_circuit_without_eHT.count(BQSKitCZGate()))
        total_after_wo.append(compiled_circuit_without_eHT.num_operations)

        result_num_ts.append(L)

    # --------------------------------------------------
    # Plot gate counts before vs after BQSKit compilation
    # --------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    ax1 = axes[0]
    ax1.plot(result_num_ts, cz_before_wi, marker="o", label="Before BQSKit")
    ax1.plot(
        result_num_ts, cz_after_wi, marker="s", linestyle="--", label="After BQSKit"
    )
    ax1.set_xlabel("System size (L)")
    ax1.set_ylabel("CZ Gate Count")
    ax1.set_title("2-Qubit (CZ) Gate Count Before vs After BQSKit Compilation")
    ax1.legend()

    ax2 = axes[1]
    ax2.plot(result_num_ts, total_before_wi, marker="o", label="Before BQSKit")
    ax2.plot(
        result_num_ts,
        total_after_wi,
        marker="s",
        linestyle="--",
        label="After BQSKit",
    )
    ax2.set_xlabel("System size (L)")
    ax2.set_ylabel("Total Gate Count")
    ax2.set_title("Total Gate Count Before vs After BQSKit Compilation")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("plots/bqskit_gate_counts.png", dpi=150, bbox_inches="tight")
    plt.show()

    return
    # circuit = generate_qiskit_circuit_from_unitary_with_swaps(U)
    # print(circuit.depth())

    # circuit = transpile_qiskit(circuit, basis_gates)
    # if not qasm_generated:
    #     save_qiskit_as_qasm(circuit, qasm_path)
    # circuit, compiled_circuit = compile_circuit(
    #     qasm_path, bqskit_output_path, verbose=True
    # )
    # original_U = circuit.get_unitary().numpy
    # compiled_U = (compiled_circuit.get_unitary()).numpy

    # # Sometimes there is a global phase -1 on the synthesised unitary. Check if that is the case
    # approx_error = calculate_approximation_error(
    #     original_U, compiled_U, phase_corrected_frobenius_norm
    # )
    # original_U_bqskit_corrected = reverse_qubit_order(original_U)
    # compiled_U_bqskit_corrected = reverse_qubit_order(compiled_U)

    # approx_error_compiled = calculate_approximation_error(
    #     U.U, compiled_U_bqskit_corrected, phase_corrected_frobenius_norm
    # )

    # approx_error_original = calculate_approximation_error(
    #     original_U_bqskit_corrected, U.U, phase_corrected_frobenius_norm
    # )

    # print(f"Synthesis approximation error: {approx_error}")
    # print(f"Original approximation error: {approx_error_original}")
    # print(f"Compiled approximation error: {approx_error_compiled}")
    # star = "*"

    # print(f"{star * 50}")
    # results = []


if __name__ == "__main__":

    results = main()
