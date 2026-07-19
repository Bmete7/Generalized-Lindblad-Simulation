"""
Test Lindblad based method for ground state preparation for TFIM-4 model.
"""

import time
import sys

print("Python version:", sys.version)
import quspin

print("QuSpin imported successfully.")
import os
from quspin.operators import hamiltonian  # Now try the failing import

print("Hamiltonian moudle of quspin imported successfully.")
from quspin.basis import spin_basis_1d, spin_basis_general
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
from qutip import Qobj, mesolve

from lindbladian_simulation.lindblad import LindbladSimulator
from tfim4_operator import TFIM4Operator
from pathlib import Path
import yaml
from datetime import datetime


####
###### define model parameters ######
J = 1.0  # spin-spin interaction
g = 1.5  # transverse field strength
Lx, Ly = 3, 2  # 2D lattice dimensions
N_2d = Lx * Ly  # number of lattice sites
L = N_2d


J_zz = [[-J, i, i + 1] for i in range(L - 1)]

spin_basis = spin_basis_1d(L=L)

J_zz = []

for x in range(Lx):
    for y in range(Ly):
        i = x + Lx * y

        # right neighbor
        if x < Lx - 1:
            j = (x + 1) + Lx * y
            J_zz.append([-J, i, j])

        # up neighbor
        if y < Ly - 1:
            j = x + Lx * (y + 1)
            J_zz.append([-J, i, j])

gx = [[g, i] for i in range(N_2d)]

h_field = [[-g, i] for i in range(L)]
static = [["zz", J_zz], ["x", h_field]]
no_checks = dict(check_pcon=False, check_symm=False, check_herm=False)
Hamiltonian_quspin = hamiltonian(
    static, [], basis=spin_basis, dtype=np.float64, **no_checks
)

# calculate spin energy levels
E_GS, psi_GS = Hamiltonian_quspin.eigsh(
    k=1, which="SA"
)  # calculate the ground state so eigenvalue and corresponding eigenvector
psi_GS = psi_GS.flatten()
print("E_GS = ", E_GS)

H_mat = np.array(Hamiltonian_quspin.todense())
E_H, psi_H = la.eigh(
    H_mat
)  # calculate the full spectrum of H meaning all the eigenvalues and eigenvectors
# print("E_H = ", E_H)

gap = E_H[1] - E_H[0]
# print("gap = ", gap)
print(f"E_GS, E_H[0] = {E_GS[0]:.6f}, {E_H[0]:.6f}")

a = 2.5 * la.norm(H_mat, 2)
da = 0.5 * la.norm(H_mat, 2)
b = gap
db = gap
filter_params = {"a": a, "b": b, "da": da, "db": db}

A = hamiltonian(
    [["z", [[1.0, 0]]]], [], basis=spin_basis, dtype=np.float64, **no_checks
)
A_mat = np.array(A.todense())  # symmetry-sector dimension x symmetry-sector dimension

lb = LindbladSimulator(H_mat, A_mat, filter_params)


# random initial state
np.random.seed(1)
vt = np.random.randn(lb.Ns)
# worst case: make psi0 and psi_GS orthogonal
psi0 = vt.copy()
psi0 -= psi_GS * np.vdot(psi_GS, psi0)
psi0 = psi0 / la.norm(psi0)
print("|<psi0|psiGS>| = ", np.abs(np.vdot(psi_GS, psi0)))


# Simulation parameters
T = 300
num_t_list = [150, 300]  # sweep over number of Trotter steps

# Exact simulation — use finest grid (max num_t) for reference
num_t_exact = max(num_t_list)
times_exact = np.arange(num_t_exact + 1) * (T / num_t_exact)
H_obj = Qobj(H_mat)
rho_GS_obj = Qobj(np.outer(psi_GS, psi_GS.conj()))  # initial state
lb.construct_jump_exact()  # construct Jump operator
print("here 1")

start_time = time.time()
result = mesolve(H_obj, Qobj(psi0), times_exact, [Qobj(lb.A_jump)], [H_obj, rho_GS_obj])
end_time = time.time()
duration_mesolve = end_time - start_time

print(f"Exact simulation completed in {duration_mesolve:.2f} seconds.")

avg_energy_e = result.expect[0]  # list of energy
avg_pGS_e = result.expect[1]  # list of overlap
# avg_energy_e = E_H[0] * np.ones_like(times_exact)  # list of energy
# avg_pGS_e = psi_H
zero_block = np.zeros_like(lb.A_jump)
dilated_K = np.block([[zero_block, lb.A_jump.conj().T], [lb.A_jump, zero_block]])

S_s = 5.0 / db  # Integral truncation
M_s = int(5 / db / (2 * np.pi / (4 * a)))  # Integral stepsize
num_segment = 2  # discrete segment
num_rep = 1  # average repetition (used to recover \rho_n after tracing out)

PLOT_DIR = "plots"
data_root = Path().resolve() / "data/experiments"


def save(fig, name, data_collection_path):
    path = os.path.join(data_collection_path, name)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved plot: {path}")


# ===================================================================================================
# Run simulation for every num_t and collect results
# ===================================================================================================
all_results = {}  # keyed by num_t

for num_t in num_t_list:
    print(f"\n{'='*60}")
    print(f"Running simulation for num_t = {num_t}")
    print(f"{'='*60}")

    ########### Saving Data
    data_collection_path = data_root / f"L{L}-J{J}-g{g}-T{T}-rep{num_t}"
    data_collection_path.mkdir(parents=True, exist_ok=True)

    metadata = {
        "L": L,
        "rows": rows,
        "cols": cols,
        "J": J,
        "g": g,
        "T": T,
        "num_t": num_t,
        "timestamp": datetime.now().isoformat(),
        "Ground state energy": float(E_GS[0]),
        "Energy gap": float(gap),
        "description": "2D TFIM ground state calculation",
    }

    with open(data_collection_path / "metadata.yaml", "w") as f:
        yaml.safe_dump(metadata, f)

    np.save(f"{data_collection_path}/psi0.npy", psi0)
    np.save(f"{data_collection_path}/psi_GS.npy", psi_GS)
    np.save(f"{data_collection_path}/hamiltonian.npy", H_mat)

    np.random.seed(seed=1)
    flip_dice = np.random.rand(num_t, num_rep)
    start = time.time()
    (
        times_l,
        avg_energy_l,
        avg_pGS_l,
        avg_energy_l_op,
        avg_pGS_l_op,
        time_H_l,
        rho_all_l,
        all_gates,
    ) = lb.Lindblad_simulation(
        T,
        num_t,
        num_segment,
        psi0,
        num_rep,
        S_s,
        M_s,
        str(data_collection_path),
        psi_GS,
        intorder=2,
        flip_dice=flip_dice,
    )
    end = time.time()
    duration_lindblad = end - start
    print(f"Lindblad simulation completed in {duration_lindblad:.2f} seconds")
    experiment = {"L": L, "J": J, "g": g, "T": T, "num_t": num_t}
    lb_operator = TFIM4Operator(psi0, psi_GS, experiment)
    psi_final, fidelity_list = lb_operator.apply_operator(flip_dice=flip_dice)

    print(f"num_t={num_t}: avg_energy_l[-1]={min(avg_energy_l):.6f}")

    all_results[num_t] = {
        "times_l": times_l,
        "avg_energy_l": avg_energy_l,
        "avg_pGS_l": avg_pGS_l,
        "fidelity_list": fidelity_list,
    }


# ===================================================================================================
# Combined plots — all num_t values on the same axes
# ===================================================================================================
colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(num_t_list)))

# --- Energy convergence ---
fig = plt.figure(figsize=(12, 10))
plt.plot(
    times_exact,
    avg_energy_e,
    "g-",
    label="Lindblad (exact)",
    linewidth=3,
    markersize=10,
)
for color, num_t in zip(colors, num_t_list):
    r = all_results[num_t]
    plt.plot(
        r["times_l"],
        r["avg_energy_l"],
        "--",
        marker="x",
        color=color,
        label=rf"$N_t={num_t}$",
        linewidth=1.5,
    )
plt.plot(
    times_exact,
    np.ones_like(times_exact) * E_GS,
    "k-",
    label=r"$\lambda_0$",
    linewidth=1.5,
)
plt.xlabel("time", fontsize=25)
plt.ylabel(r"$\langle E \rangle$", fontsize=25)
plt.xticks(fontsize=25)
plt.yticks(fontsize=25)
plt.legend(fontsize=20)
plt.tight_layout()
plt.show()
save(fig, "energy_convergence.png", data_collection_path)

# --- Energy convergence vs step index (each curve terminates at its own num_t) ---
fig_steps = plt.figure(figsize=(12, 10))
for color, num_t in zip(colors, num_t_list):
    r = all_results[num_t]
    steps = np.arange(len(r["avg_energy_l"]))
    plt.plot(
        steps,
        r["avg_energy_l"],
        "--",
        marker="x",
        color=color,
        label=rf"$N_t={num_t}$",
        linewidth=1.5,
        markersize=6,
    )
plt.axhline(
    y=float(E_GS), color="k", linestyle="-", linewidth=1.5, label=r"$\lambda_0$"
)
plt.xlabel("step index", fontsize=25)
plt.ylabel(r"$\langle E \rangle$", fontsize=25)
plt.xticks(fontsize=25)
plt.yticks(fontsize=25)
plt.legend(fontsize=20)
plt.tight_layout()
plt.show()
save(fig_steps, "energy_convergence_vs_steps.png", data_collection_path)

# --- Fidelity convergence ---
# fig2 = plt.figure(figsize=(12, 10))
# plt.plot(
#     times_exact,
#     avg_pGS_e,
#     "g-",
#     label="Lindblad (exact)",
#     linewidth=3,
#     markersize=10,
# )
# for color, num_t in zip(colors, num_t_list):
#     r = all_results[num_t]
#     plt.plot(
#         r["times_l"],
#         r["avg_pGS_l"],
#         "--",
#         color=color,
#         label=rf"$N_t={num_t}$",
#         linewidth=1.5,
#     )
# plt.xlabel("time", fontsize=25)
# plt.ylabel(r"$\langle p_0 \rangle$", fontsize=25)
# plt.xticks(fontsize=25)
# plt.yticks(fontsize=25)
# plt.legend(fontsize=20, loc="lower right")
# plt.tight_layout()
# plt.show()
# save(fig2, "fidelity_convergence.png", data_collection_path)

# --- Operator-unitary fidelity ---
fig3 = plt.figure(figsize=(12, 10))
for color, num_t in zip(colors, num_t_list):
    r = all_results[num_t]
    plt.plot(
        r["times_l"],
        r["fidelity_list"],
        "--",
        marker="o",
        color=color,
        label=rf"$N_t={num_t}$",
        linewidth=1.5,
        markersize=5,
    )
plt.xlabel("time", fontsize=25)
plt.ylabel(r"Fidelity (unitary operator)", fontsize=25)
plt.xticks(fontsize=25)
plt.yticks(fontsize=25)
plt.legend(fontsize=20, loc="lower right")
plt.tight_layout()
plt.show()
save(fig3, "operator_fidelity_convergence.png", data_collection_path)
