import json
import time
import numpy as np
import pennylane as qml
from pathlib import Path
import utils


def run_single_experiment(no_of_iterations, max_bond_dim, experiment: dict):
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
    def circuit(**kwargs):
        iteration_count = 0

        for i, U_s in enumerate(dilated_unitary):
            qml.QubitUnitary(U_s, wires=range(n_qubits))
            if i % 2 == 1:
                qml.measure(0, **kwargs)
                iteration_count += 1
            if iteration_count == no_of_iterations:
                break
        return qml.expval(H_total)

    start_time = time.time()
    energy = circuit(reset=True)
    end_time = time.time()

    exect_time = end_time - start_time
    return {
        "iterations": no_of_iterations,
        "max_bond_dim": max_bond_dim,
        "execution_time": exect_time,
        "energy": energy,
    }
    # print(qml.draw(circuit)())

    # start_time_post = time.time()
    # result = circuit(postselect=0)
    # end_time_post = time.time()
    # print(f"Circuit postselect execution time: {end_time_post - start_time_post} seconds for {no_of_iterations} iterations \n Postselect result: {result}")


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
    experiment = {"L": 4, "J": 1.0, "g": 1.5, "T": T, "num_t": 50}
    iterations_list = [10, 50, 100, 150]
    bond_dim_list = [5, 10, 50, 100]

    results = run_experiments(iterations_list, bond_dim_list, experiment)
    save_results(
        results, experiment, filename=f"mps_gate_implementation_results_reset_{T}"
    )
