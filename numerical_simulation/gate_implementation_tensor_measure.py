import json
import os
from time import time
import numpy as np
import pennylane as qml
from pathlib import Path
import utils


def run_single_experiment(no_of_iterations, max_bond_dim, experiment: dict):
    # for 23 steps ground -5.002728873837382

    data_collection_path = utils.return_data_collection_path(experiment)

    unitary_path = utils.generate_all_pickled_K(str(data_collection_path))
    psi_0_path = utils.generate_psi_0_path(str(data_collection_path))
    psi_GS_path = utils.generate_psi_GS_path(str(data_collection_path))

    psi_0_original = np.load(psi_0_path, allow_pickle=True) + 0j
    psi_GS = np.load(psi_GS_path, allow_pickle=True) + 0j

    dilated_unitary, n_qubits = utils.load_unitary_matrices(unitary_path)

    initial_state = np.zeros(2**n_qubits, dtype=complex)

    initial_state[0] = 1.0
    state = initial_state

    total_qubits = n_qubits + no_of_iterations

    hamiltonian_quspin, H_total = utils.tfim_hamiltonian_pauli(experiment)

    kwargs_mps = {
        # Maximum bond dimension of the MPS
        "max_bond_dim": max_bond_dim,
        # Cutoff parameter for the singular value decomposition
        "cutoff": np.finfo(np.complex128).eps,
        # Contraction strategy to apply gates
        "contract": "auto-mps",
    }

    dev = qml.device("default.tensor", method="mps", **kwargs_mps)

    @qml.qnode(dev)
    def apply_unitary_iteration(index, state):
        qml.StatePrep(state, wires=range(n_qubits))
        unitary = dilated_unitary[index + 1] @ dilated_unitary[index]
        qml.QubitUnitary(unitary, wires=range(n_qubits))

        result = {"state": qml.state(), "expval": qml.expval(H_total)}
        return result

    startTime = time()
    for i in range(0, no_of_iterations * 2, 2):
        result = apply_unitary_iteration(i, state)

        zero = np.array([1, 0])
        psi_reshaped = result["state"].reshape(2, 16)

        psi_0 = psi_reshaped[0]  # amplitudes where q0 = 0

        p0 = np.vdot(psi_0, psi_0).real
        state = np.kron(zero, psi_0 / np.sqrt(p0))

        energy = result["expval"]
        # print(f"Iteration {i+1}, state: {state}")

    final_energy = energy
    endTime = time()

    exect_time = endTime - startTime
    return {
        "iterations": no_of_iterations,
        "max_bond_dim": max_bond_dim,
        "execution_time": exect_time,
        "energy": final_energy,
    }


def run_experiments(iterations_list, bond_dim_list, experiment: dict):
    results = []
    for no_of_iterations in iterations_list:
        for max_bond_dim in bond_dim_list:
            result = run_single_experiment(no_of_iterations, max_bond_dim, experiment)
            print(result)
            results.append(result)
    return results


def save_results(results, experiment, filename="results"):

    data_collection_path = utils.return_data_collection_path(experiment)

    json_path = data_collection_path / f"{filename}.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {json_path}...")


if __name__ == "__main__":
    T = 150
    experiment = {"L": 4, "J": 1.0, "g": 1.5, "T": T}
    iterations_list = [10, 50, 100, 150]
    bond_dim_list = [5, 10, 50, 100]

    results = run_experiments(iterations_list, bond_dim_list, experiment)
    save_results(
        results, experiment, filename=f"mps_gate_implementation_results_discarding_{T}"
    )
