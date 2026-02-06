"""
Test the effect of dilated unitaries on random initial states.
Checks if applying the first unitary decreases the energy expectation value.
"""

import numpy as np
import scipy.linalg as la
from pathlib import Path


import matplotlib.pyplot as plt
import os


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
    # data_collection_path = (
    #     data_root / f"L{L}-J{J}-g{g}-T{T}"
    # )  # but save each iteration to one of the fixed ones, for easier plot generation
    data_collection_path = data_root / f"L{L}-J{J}-g{g}"
    return data_collection_path


def generate_all_pickled_K(data_path: str):
    """Given the system size L, generate the path to save all pickled K_tilde matrices.

    Args:
        L (int): The system size.
        reps (int): The number of repetitions.
        data_path (str): The root data path to save the file.
    """
    path = f"{data_path}/dilated_unitaries.pickle"
    print(path)
    return os.path.join(path)


# Experiment parameters
experiment = {"L": 4, "J": 1.0, "g": 1.4, "T": 200}


# Number of random states to test
X = 20


def load_hamiltonian(experiment):
    """Load Hamiltonian from experiment directory."""
    L = experiment["L"]
    J = experiment["J"]
    g = experiment["g"]

    data_root = Path().resolve() / "data/experiments"
    data_collection_path = data_root / f"L{L}-J{J}-g{g}"

    hamiltonian_path = data_collection_path / "hamiltonian.npy"
    psi0_path = data_collection_path / "psi0.npy"
    psi_GS_path = data_collection_path / "psi_GS.npy"

    # if not hamiltonian_path.exists():
    #     print(f"Hamiltonian not found at {hamiltonian_path}")
    #     print("Constructing Hamiltonian using utils...")
    #     # Fallback: construct Hamiltonian using utils
    #     _, H_total = utils.tmif4_hamiltonian_pauli(experiment)
    #     H = H_total.sparse_matrix().toarray()
    #     return H

    H = np.load(hamiltonian_path)
    print(f"Loaded Hamiltonian from {hamiltonian_path}")
    print(f"Hamiltonian shape: {H.shape}")
    eg, ev = np.linalg.eigh(H)
    print(f"min(eg): {min(eg)}")
    print(f"max(eg): {max(eg)}")

    psi_GS = np.load(psi_GS_path)
    psi_0 = np.load(psi0_path)
    print(f"Loaded psi_GS from {psi_GS_path}, shape: {psi_GS.shape}")

    return H, psi_GS, psi_0


def calculate_expectation_value(psi, H):
    """Calculate <psi|H|psi>."""
    return np.real(np.vdot(psi, H @ psi))


def generate_random_states(n_states, dim, seed=5):
    """Generate n_states random normalized quantum states."""
    np.random.seed(seed)
    states = []
    for i in range(n_states):
        # Generate random complex state
        real_part = np.random.randn(dim)
        imag_part = np.random.randn(dim)
        psi = real_part + 1j * imag_part

        # Normalize
        psi = psi / la.norm(psi)

        states.append(psi)

    return states


def main():
    print("=" * 70)
    print("Testing Unitary Energy Decrease")
    print("=" * 70)

    # Load Hamiltonian
    print("\n1. Loading Hamiltonian...")
    H, psi_GS, psi_0 = load_hamiltonian(experiment)

    # Load dilated unitaries
    print("\n2. Loading dilated unitaries...")
    data_collection_path = return_data_collection_path(experiment)
    path = generate_all_pickled_K(str(data_collection_path))

    print(f"   Loading from: {path}")
    dilated_unitary = np.load(path, allow_pickle=True)
    print(f"   Number of unitaries available: {len(dilated_unitary)}")
    print(f"   Unitary shape: {dilated_unitary[1].shape}")

    # Get first unitary
    U_0 = dilated_unitary[0]
    U_1 = dilated_unitary[1]

    # Generate random states
    print(f"\n3. Generating {X} random initial states...")
    dim = H.shape[0]
    random_states = generate_random_states(X, dim)

    # Also include the given psi_0 and psi_GS for comparison
    all_states = [("psi_0 (given)", psi_0)] + [
        (f"random_{i+1}", state) for i, state in enumerate(random_states)
    ]

    # Test each state
    print(f"\n4. Testing unitary application on {len(all_states)} states...")
    print("=" * 70)

    results = []

    for name, psi in all_states:
        if name != "random_82":
            pass
        # Normalize to be sure
        psi_normalized = psi / la.norm(psi)

        # Calculate energy before
        E_before = calculate_expectation_value(psi_normalized, H)

        # Apply unitary
        # psi_after = la.expm(-1j * np.kron(np.eye(2), H) * 0.01) @ np.kron(
        #     np.array([1, 0]), psi_normalized
        # )

        psi_after = psi_normalized.copy()
        psi_1 = dilated_unitary[0] @ np.kron(np.array([1, 0]), psi_normalized.copy())

        for udx, U in enumerate(dilated_unitary):
            if udx == 0:
                continue
            psi_2 = U @ psi_1.copy()
            if udx % 2 == 0:
                psi_1 = psi_2.copy().reshape(2, -1)
                psi_1 = psi_1.copy()[0]
                psi_1 = psi_1.copy() / la.norm(psi_1.copy())
                psi_1 = np.kron(np.array([1, 0]), psi_1.copy())

        # psi_after = psi_after.reshape(2, -1)
        # psi_after = psi_after[0]
        # # Calculate energy after
        psi_1 = psi_1.copy().reshape(2, -1)
        psi_1 = psi_1.copy()[0]
        psi_1 = psi_1.copy() / la.norm(psi_1.copy())
        # # Normalize after (should already be normalized, but just in case)
        # psi_after = psi_after / la.norm(psi_after)
        E_after = calculate_expectation_value(psi_1, H)
        # Calculate change
        delta_E = E_after - E_before
        decreased = delta_E < 10e-8

        results.append(
            {
                "name": name,
                "E_before": E_before,
                "E_after": E_after,
                "delta_E": delta_E,
                "decreased": decreased,
            }
        )

        # Print result
        status = "✓ DECREASED" if decreased else "✗ INCREASED"
        print(
            f"{name:20s} | E_before: {E_before:8.4f} | E_after: {E_after:8.4f} | "
            f"ΔE: {delta_E:8.4f} | {status}"
        )

    # Summary statistics
    print("=" * 70)
    print("\n5. Summary Statistics:")
    decreased_count = sum(1 for r in results if r["decreased"])
    total_count = len(results)
    percentage = (decreased_count / total_count) * 100

    print(f"   Total states tested: {total_count}")
    print(f"   Energy decreased: {decreased_count} ({percentage:.1f}%)")
    print(
        f"   Energy increased: {total_count - decreased_count} ({100-percentage:.1f}%)"
    )

    # Find ground state energy from Hamiltonian
    eigenvalues = la.eigvalsh(H)
    E_ground = eigenvalues[0]
    print(f"\n   Ground state energy (from H): {E_ground:.6f}")
    print(
        f"   Min energy after applying unitary: {min([ a['E_after'] for a in results ])}"
    )
    # Check energy of psi_GS
    E_gs_check = calculate_expectation_value(psi_GS / la.norm(psi_GS), H)
    print(f"   Energy of psi_GS: {E_gs_check:.6f}")

    # Average energy change
    avg_delta_E = np.mean([r["delta_E"] for r in results])
    print(f"\n   Average energy change: {avg_delta_E:.6f}")

    # Plot results
    print("\n6. Generating visualization...")
    plot_results(results, E_ground)

    return results


def plot_results(results, E_ground):
    """Plot energy before and after applying unitary."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Extract data
    names = [r["name"] for r in results]
    E_before = [r["E_before"] for r in results]
    E_after = [r["E_after"] for r in results]
    delta_E = [r["delta_E"] for r in results]

    # Plot 1: Energy before and after
    x = np.arange(len(names))
    width = 0.35

    ax1.bar(x - width / 2, E_before, width, label="Before U₀", alpha=0.8)
    ax1.bar(x + width / 2, E_after, width, label="After U₀", alpha=0.8)
    ax1.axhline(E_ground, color="r", linestyle="--", linewidth=2, label="Ground State")

    ax1.set_xlabel("State", fontsize=12)
    ax1.set_ylabel("Energy", fontsize=12)
    ax1.set_title("Energy Before and After Applying U₀", fontsize=14, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Energy change
    colors = ["green" if d < 0 else "red" for d in delta_E]
    ax2.bar(x, delta_E, color=colors, alpha=0.7)
    ax2.axhline(0, color="black", linestyle="-", linewidth=1)

    ax2.set_xlabel("State", fontsize=12)
    ax2.set_ylabel("ΔE (Energy Change)", fontsize=12)
    ax2.set_title("Energy Change After Applying U₀", fontsize=14, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax2.set_ylim(-0.5, 0.5)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    output_path = "plots/unitary_energy_test.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"   Plot saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    results = main()
