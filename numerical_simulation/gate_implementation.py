import json
import os
from time import time
import numpy as np
import pennylane as qml
from pathlib import Path
import utils
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def run_single_experiment(no_of_iterations, max_bond_dim, experiment: dict):
    # for 23 steps ground -5.002728873837382
    data_collection_path = utils.return_data_collection_path(experiment)
    path = utils.generate_all_pickled_K(str(data_collection_path))

    dilated_unitary, n_qubits = utils.load_unitary_matrices(path)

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
    def circuit():
        ancilla_idx = 0

        for i, U_s in enumerate(dilated_unitary):
            qml.QubitUnitary(U_s, wires=range(n_qubits))
            if i % 2 == 1:
                qml.SWAP(wires=[0, n_qubits + ancilla_idx])
                ancilla_idx += 1
            if ancilla_idx == no_of_iterations:
                break
        return qml.expval(H_total)

    specs_func = qml.specs(circuit)
    circuit_depth = specs_func()["resources"].depth

    # print(f"Circuit depth: {circuit_depth}")
    # input("Press Enter to continue...")
    # print(qml.draw(circuit)())
    startTime = time()
    energy = circuit()
    endTime = time()

    exect_time = endTime - startTime
    return {
        "iterations": no_of_iterations,
        "max_bond_dim": max_bond_dim,
        "execution_time": exect_time,
        "energy": energy,
    }


def run_experiments(iterations_list, bond_dim_list, experiment):
    results = []
    for no_of_iterations in iterations_list:
        for max_bond_dim in bond_dim_list:
            experiment["num_t"] = no_of_iterations
            result = run_single_experiment(no_of_iterations, max_bond_dim, experiment)
            print(result, " completed.")
            results.append(result)
    return results


def save_results(results, experiment, filename="results"):
    data_collection_path = utils.return_data_collection_path(experiment)

    json_path = data_collection_path / f"{filename}.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {json_path}...")


if __name__ == "__main__":
    T = 200
    experiment = {"L": 6, "J": 1.5, "g": 1.3, "T": T}
    iterations_list = utils.get_all_num_t(experiment)

    bond_dim_list = [5, 10, 50, 100]

    results = run_experiments(iterations_list, bond_dim_list, experiment)
    save_results(
        results, experiment, filename=f"mps_gate_implementation_results_swap_{T}"
    )
