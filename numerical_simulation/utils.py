import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


import numpy as np
import pennylane as qml
from quspin.basis import spin_basis_1d
from quspin.operators import hamiltonian  # Hamiltonians and operators
from pathlib import Path
import datetime


def return_current_time():
    """
    Returns the current time as a string formatted as 'YYYY-MM-DD_HH-MM-SS'.
    """
    return datetime.datetime.now().strftime("%Y-%m-%d")


def generate_all_pickled_K(data_path: str):
    """Given the system size L, generate the path to save all pickled K_tilde matrices.

    Args:
        L (int): The system size.
        reps (int): The number of repetitions.
        data_path (str): The root data path to save the file.
    """
    path = f"{data_path}/dilated_unitaries.pickle"
    return os.path.join(path)


def generate_qasm_path(data_path: str):
    """Given the system size L, generate the path to save the QASM file.

    Args:
        L (int): The system size.
    """

    path = f"{data_path}/output_original_circuit.qasm"
    return os.path.join(path)


def generate_bqskit_output_path(data_path: str):
    """Given the system size L, generate the path to save the BQSkIT output file.

    Args:
        L (int): The system size.
    """

    path = f"{data_path}/bqskit_circuit.qasm"
    return os.path.join(path)


def generate_fidelity_plot_path(data_path: str):
    """Generate the path to save the fidelity plot.

    Args:
        L (int): The system size.
    """
    path = f"{data_path}/fidelity_plot.png"
    return os.path.join(path)


def generate_psi_0_path(data_path: str):
    """Given the system size L, generate the path to save the initial state psi_0.

    Args:
        L (int): The system size.
    """
    path = f"{data_path}/psi0.npy"
    return os.path.join(path)


def generate_psi_GS_path(data_path: str):
    """Given the system size L, generate the path to save the ground state psi_GS.

    Args:
        L (int): The system size.
    """
    path = f"{data_path}/psi_GS.npy"
    return os.path.join(path)


def return_data_collection_path(experiment: dict):
    data_root = Path().resolve() / "data/experiments"
    L = experiment["L"]
    J = experiment["J"]
    g = experiment["g"]
    T = experiment["T"]
    # data_collection_path = (
    #     data_root / f"L{L}-J{J}-g{g}-T{T}"
    # )  # but save each iteration to one of the fixed ones, for easier plot generation
    data_collection_path = data_root / f"L{L}-J{J}-g{g}"
    return data_collection_path


def load_unitary_matrices(path):
    dilated_unitary = np.load(path, allow_pickle=True)

    n_qubits = int(np.log2(dilated_unitary[0].shape[0]))

    return dilated_unitary, n_qubits


def generate_experiment_config(data_path: str):
    """Generate the path to save the experiment configuration file."""
    path = f"{data_path}/experiment.json"
    return os.path.join(path)


def load_experiment_config(data_path) -> tuple[int, int]:
    """Load experiment configuration from a JSON file.

    Args:
        path (str): The path to the JSON configuration file.

    Returns:
        dict: The loaded configuration as a dictionary.
    """
    path = generate_experiment_config(data_path)
    with open(path, "r") as f:
        config = json.load(f)
    L = config["L"]
    reps = config["reps"]
    return L, reps


def tmif4_hamiltonian_pauli(experiment: dict = None):

    L = experiment.get("L", 4)
    J = experiment.get("J", -1.0)
    g = experiment.get("g", 1.2)

    # site-coupling lists (PBC for both spin inversion sectors)
    h_field = [[-g, i] for i in range(L)]
    J_zz = [[-J, i, i + 1] for i in range(L - 1)]  # no PBC

    # define spin static and dynamic lists
    static = [["zz", J_zz], ["x", h_field]]  # static part of H
    dynamic = []  # time-dependent part of H

    # construct spin basis in pos/neg spin inversion sector depending on APBC/PBC
    spin_basis = spin_basis_1d(L=L)

    # build TFIM-4 Hamiltonians
    no_checks = dict(check_pcon=False, check_symm=False, check_herm=False)
    Hamiltonian_quspin = hamiltonian(
        static, dynamic, basis=spin_basis, dtype=np.float64, **no_checks
    )

    coeffs = []
    ops = []

    # ZZ interactions on (1,2), (2,3), (3,4)
    for i in range(L - 1):
        coeffs.append(-J)
        ops.append(qml.PauliZ(i + 1) @ qml.PauliZ(i + 2))

    # X terms on wires (1,2,3,4)
    for i in range(L):
        coeffs.append(-g)
        ops.append(qml.PauliX(i + 1))

    H_total = qml.Hamiltonian(coeffs, ops)
    H_arr = H_total.sparse_matrix().toarray()
    eg, ev = np.linalg.eigh(H_arr)  # just to verify it works

    return Hamiltonian_quspin, H_total


def compare_ground_state():
    Hamiltonian_quspin, H_total = tmif4_hamiltonian_pauli()

    # # calculate spin energy levels
    E_GS_mat, psi_GS_mat = Hamiltonian_quspin.eigsh(
        k=1, which="SA"
    )  # calculate the ground state so eigenvalue and corresponding eigenvector
    # psi_GS = psi_GS.flatten()

    # Find the ground state energy using qml.eigval from the circuit
    E_GS_total = qml.eigvals(
        H_total
    ).min()  # since eigval returns a list of eigenvalues, we take the min for the ground state

    # Compare energies and states
    print(f"Ground state energy from H_mat: {E_GS_mat[0]}")
    print(f"Ground state energy from H_total (Pauli form): {E_GS_total}")

    if np.isclose(E_GS_mat[0], E_GS_total):
        print("The ground state energies are the same.")
    else:
        print("The ground state energies are different.")

    return E_GS_mat, E_GS_total


if __name__ == "__main__":
    compare_ground_state()
