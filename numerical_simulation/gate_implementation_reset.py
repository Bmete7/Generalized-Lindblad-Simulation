import json
import time
import numpy as np
import pennylane as qml
from pathlib import Path
import utils


def run_single_experiment(no_of_iterations, max_bond_dim, experiment: dict):
    experiment["T"] = no_of_iterations
    data_collection_path = utils.return_data_collection_path(experiment)

    unitary_path = utils.generate_all_pickled_K(str(data_collection_path))

    dilated_unitary, n_qubits = utils.load_unitary_matrices(unitary_path)

    kwargs_mps = {
        # Maximum bond dimension of the MPS
        "max_bond_dim": max_bond_dim,
        # Cutoff parameter for the singular value decomposition
        "cutoff": np.finfo(np.complex128).eps,
        # Contraction strategy to apply gates
        "contract": "auto-mps",
    }

    dev = qml.device("default.tensor", method="mps", **kwargs_mps)

    # total_qubits = n_qubits + no_of_iterations
    # dev = qml.device('default.tensor', wires=total_qubits)

    hamiltonian_quspin, H_total = utils.tmif4_hamiltonian_pauli(experiment)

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
    json_path = Path(data_collection_path) / f"{filename}.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {json_path}...")


if __name__ == "__main__":
    iterations_list = [10, 50, 100, 150]
    bond_dim_list = [5, 10, 50, 100]
    experiment = {"L": 4, "J": 1.0, "g": 1.2, "T": 150}

    results = run_experiments(iterations_list, bond_dim_list, experiment)
    for t in iterations_list:
        save_results(
            results,
            experiment,
            filename="mps_gate_implementation_results_with_reset",
        )
