import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from enum import Enum
import utils
import yaml

# DATA_FILE = "data/mps_gate_implementation_results_2.json"
# DATA_FILE = (
#     "data/experiments/L4-J1.0-g1.2-T150/mps_gate_implementation_results_discarding.json"
# )
# DATA_FILE = (
#    "data/experiments/L4-J1.0-g1.2-T150/mps_gate_implementation_results_with_reset.json"
#

experiment = {"L": 4, "J": 1.0, "g": 1.5, "T": 150, "num_t": 50}
data_collection_path = utils.return_data_collection_path(experiment)


class TestMethod(Enum):
    RESET = f"mps_gate_implementation_results_reset_{experiment['T']}.json"
    MEASURE = f"mps_gate_implementation_results_discarding_{experiment['T']}.json"
    SWAP = f"mps_gate_implementation_results_swap_{experiment['T']}.json"


method = TestMethod.RESET
path = method.value
SAVE_PLOTS = True
PLOT_DIR = "plots"

DATA_FILE = f"{data_collection_path}/{path}"
METADATA_PATH = f"{data_collection_path}/metadata.yaml"

with open(METADATA_PATH, "r") as f:
    metadata = yaml.safe_load(f)


TRUE_ENERGY = metadata["Ground state energy"]

os.makedirs(PLOT_DIR, exist_ok=True)

with open(DATA_FILE, "r") as f:
    results = json.load(f)

df = pd.DataFrame(results)


def save(fig, name):
    if SAVE_PLOTS:
        path = os.path.join(PLOT_DIR, name)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved plot: {path}")


# --------------------------------------
# Plot 1: Energy vs Iterations
# --------------------------------------

fig = plt.figure(figsize=(8, 6))
sns.lineplot(
    data=df,
    x="iterations",
    y="energy",
    hue="max_bond_dim",
    style="max_bond_dim",
    markers=True,
    dashes=False,
    palette="tab10",
)
plt.axhline(TRUE_ENERGY, color="red", linestyle="--", label="True Ground State")
plt.title("Energy vs Iterations")
plt.xlabel("Iterations")
plt.ylabel("Energy")
plt.grid(True)
plt.legend()
save(fig, f"{method.name.lower()}/energy_vs_iterations.png")
plt.show()

# --------------------------------------
# Plot 2: Runtime vs Iterations
# --------------------------------------

fig = plt.figure(figsize=(8, 6))
sns.lineplot(
    data=df, x="iterations", y="execution_time", hue="max_bond_dim", marker="o"
)
plt.title("Execution Time vs Iterations")
plt.xlabel("Iterations")
plt.ylabel("Execution Time (seconds)")
plt.grid(True)
save(fig, f"{method.name.lower()}/runtime_vs_iterations.png")
plt.show()

# --------------------------------------
# Plot 3: Runtime vs Bond Dimension
# --------------------------------------

fig = plt.figure(figsize=(8, 6))
sns.lineplot(
    data=df, x="max_bond_dim", y="execution_time", hue="iterations", marker="o"
)
plt.title("Execution Time vs Max Bond Dimension")
plt.xlabel("Max Bond Dimension")
plt.ylabel("Execution Time (seconds)")
plt.grid(True)
save(fig, f"{method.name.lower()}/runtime_vs_bond_dim.png")
plt.show()

# --------------------------------------
# Plot 4: Energy vs Bond Dimension
# --------------------------------------

fig = plt.figure(figsize=(8, 6))
sns.lineplot(data=df, x="max_bond_dim", y="energy", hue="iterations", marker="o")
plt.axhline(TRUE_ENERGY, color="red", linestyle="--", label="True Ground State")
plt.title("Energy vs Max Bond Dimension")
plt.xlabel("Max Bond Dimension")
plt.ylabel("Energy")
plt.grid(True)
plt.legend()
save(fig, f"{method.name.lower()}/energy_vs_bond_dim.png")
plt.show()

# --------------------------------------
# Plot 5: Heatmap (Runtime)
# --------------------------------------

fig = plt.figure(figsize=(10, 6))
pivot = df.pivot(index="iterations", columns="max_bond_dim", values="execution_time")
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="rocket_r")
plt.title("Runtime Heatmap (seconds)")
plt.xlabel("Max Bond Dimension")
plt.ylabel("Iterations")
save(fig, f"{method.name.lower()}/runtime_heatmap.png")
plt.show()

print("\nAll plots generated successfully.")
if SAVE_PLOTS:
    print(f"Plots saved to folder: {PLOT_DIR}")


#### Outcomes :
#### ----------------------
# With discarding mechanism, the bond dimension does not seem like it has a strong effect on the execution time, given that the system size is small (L=4).
# The energy converges well to the true ground state energy with increasing iterations, regardless of bond dimension.
# The execution time increases with the number of iterations, as expected.
# The heatmap shows that execution time is more sensitive to iterations than bond dimension for this small system size.
# Overall, the discarding mechanism appears to effectively manage computational resources while maintaining accuracy in energy estimation.
# ----------------------
# With resetting mechanism, the execution times are generally higher compared to the discarding mechanism, especially for larger bond dimensions.
# The energy convergence to the true ground state energy is still achieved, but at the cost of increased execution time.
# The heatmap indicates a more pronounced dependence of execution time on bond dimension when using the resetting mechanism.
# This suggests that while resetting can help maintain state fidelity, it may introduce additional computational overhead.
# Overall, the choice between discarding and resetting mechanisms should consider the trade-off between execution time and accuracy based on the specific requirements of the simulation.
