import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Hardcoded x-axis (system size)
# -----------------------------
x = np.array([4, 5, 6], dtype=int)

# -----------------------------
# PASTE YOUR DATA HERE
# -----------------------------
cz_before_wi = [3924, 16474, 67505]
cz_after_wi = [2343, 9930, 40845]

total_before_wi = [3924 + 2334 + 423, 16474 + 9794 + 1783, 67505 + 40124 + 7319]

total_after_wi = [2343 + 1562 + 388, 9930 + 6620 + 1652, 40845 + 27230 + 6804]

# -----------------------------
# Viridis color selection
# -----------------------------
cmap = plt.get_cmap("viridis")
color_before = cmap(0.25)
color_after = cmap(0.75)

# -----------------------------
# Plot
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# ---- CZ gates ----
ax1 = axes[0]
ax1.plot(x, cz_before_wi, marker="o", color=color_before, label="Before BQSKit")
ax1.plot(
    x, cz_after_wi, marker="s", linestyle="--", color=color_after, label="After BQSKit"
)

ax1.set_xlabel("System size (L)")
ax1.set_ylabel("CZ Gate Count")
ax1.set_title("CZ Gate Count Before vs After BQSKit")
ax1.set_xticks(x)
ax1.legend()

# ---- Total gates ----
ax2 = axes[1]
ax2.plot(x, total_before_wi, marker="o", color=color_before, label="Before BQSKit")
ax2.plot(
    x,
    total_after_wi,
    marker="s",
    linestyle="--",
    color=color_after,
    label="After BQSKit",
)

ax2.set_xlabel("System size (L)")
ax2.set_ylabel("Total Gate Count")
ax2.set_title("Total Gate Count Before vs After BQSKit")
ax2.set_xticks(x)
ax2.legend()

plt.tight_layout()
plt.savefig("bqskit_gate_counts_viridis.png", dpi=300, bbox_inches="tight")
plt.show()
