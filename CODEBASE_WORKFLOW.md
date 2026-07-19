# Lindblad Simulation Codebase - Workflow Documentation

## Overview

This codebase implements **Lindblad-based methods for quantum ground state preparation** using the **Transverse Field Ising Model (TFIM-4)**. The workflow consists of two main components:

1. **Numerical Simulation** - Simulates quantum dynamics using Lindblad operators and Matrix Product States (MPS)
2. **Neutral Atom Mapping** - Maps quantum circuits to neutral atom architectures using MQT-QMAP

---

## Project Structure

```
Lindblad_simulation/
├── pyproject.toml                             # Python dependencies
├── README.md                                  # Basic readme
│
├── numerical_simulation/                      # Core simulation modules
│   ├── tfim4.py                              # [RUN FIRST] Main Lindblad simulation
│   ├── tfim4_operator.py                     # TFIM4 operator implementation
│   ├── utils.py                              # Utility functions (load unitaries, Hamiltonian)
│   ├── gate_implementation.py                # MPS gate implementation (SWAP-based)
│   ├── gate_implementation_tensor_measure.py # MPS with measurement projection
│   ├── gate_implementation_reset.py          # MPS with measurement and reset
│   ├── plot_tensor_network.py                # Visualization of results
│   └── lindbladian_simulation/
│       └── lindblad.py                       # LindbladSimulator class
│
├── neutral_atom/                              # Neutral atom circuit mapping
│   ├── mqt_hybridMap.ipynb                   # Main notebook for MQT mapping
│   ├── mqt_hybridMap_test.ipynb              # Test/example notebook
│   ├── architecture/                         # Architecture definitions
│   │   ├── example.json
│   │   └── architecture1.json
│   └── data/
│       └── hybrid_map_test.qasm              # Generated QASM files
│
├── data/                                      # Experimental results
│   └── experiments/                          # Organized by experiment parameters
│       └── L{L}-J{J}-g{g}-T{T}/              # e.g., L4-J1.0-g1.2-T150/
│           ├── metadata.yaml                 # Experiment configuration
│           ├── psi0.npy                      # Initial state
│           ├── psi_GS.npy                    # Ground state
│           ├── dilated_unitaries.pickle      # Generated Lindblad operators
│           ├── mps_gate_implementation_results_discarding.json
│           ├── mps_gate_implementation_results_with_reset.json
│           └── mps_gate_implementation_results_swap.json
│
└── plots/                                     # Generated visualization plots
```

---

## Workflow: Step-by-Step Execution Guide

### **Phase 1: Generate Lindblad Operators** START HERE

#### File: `numerical_simulation/tfim4.py`

**Purpose**: 
- Defines the TFIM-4 Hamiltonian (4-qubit Transverse Field Ising Model)
- Runs exact Lindblad simulation using QuTiP
- Generates dilated unitary operators for ground state preparation
- Creates experiment-specific directory and saves all data there

**Run Command**:
```bash
python numerical_simulation/tfim4.py
```

**What it does**:
1. Constructs the TFIM-4 Hamiltonian with parameters:
   - System size: L = 4 qubits
   - Spin coupling: J = 1.0
   - Magnetic field: g = 1.2
   - Time: T = 200
2. Calculates ground state energy and eigenvector
3. Creates experiment directory: `data/experiments/L4-J1.0-g1.2-T200/`
4. Saves experiment metadata as YAML file
5. Saves initial state `psi0.npy` and ground state `psi_GS.npy`
6. Defines filter parameters for Lindblad simulation
7. Creates jump operator `A = Z ⊗ I ⊗ I ⊗ I` (measurement on first qubit)
8. Runs exact Lindblad simulation using QuTiP's `mesolve`
9. Uses `LindbladSimulator` class to generate discrete Lindblad operators
10. **Generates**: `dilated_unitaries.pickle` in experiment directory
11. Plots energy convergence and ground state fidelity over time

**Key Parameters**:
- `L = 4`: System size (number of qubits)
- `J = 1.0`: Spin-spin coupling strength
- `g = 1.2`: Transverse field strength
- `T = 200`: Total simulation time
- `num_t = 200`: Number of time steps
- `S_s = 5.0/db`: Integral truncation parameter
- `M_s = int(5/db/(2*π/(4*a)))`: Integral step size

**Output Files** (in `data/experiments/L4-J1.0-g1.2-T200/`):
- `metadata.yaml`: Experiment configuration
- `psi0.npy`: Initial state vector
- `psi_GS.npy`: Ground state vector
- `dilated_unitaries.pickle`: 400 dilated unitary matrices
- Matplotlib plots showing convergence

---

### **Phase 2: Run MPS-Based Gate Implementation** 

The generated Lindblad operators can now be used in different MPS simulation modes:

#### **Option 2A: Standard SWAP Implementation**

**File**: `numerical_simulation/gate_implementation.py`

** Note**: This file currently uses old path structure and needs updating to use the new experiment-based paths.

**Run Command**:
```bash
python numerical_simulation/gate_implementation.py
```

**What it does**:
- Currently loads unitaries from old hardcoded path
- Implements quantum circuit using SWAP gates to route ancilla qubits
- Uses PennyLane's `default.tensor` device with MPS method
- Measures ground state energy using TFIM-4 Hamiltonian expectation value

**Circuit Structure**:
```python
for i, U_s in enumerate(dilated_unitary):
    qml.QubitUnitary(U_s, wires=range(n_qubits))
    if i % 2 == 1:
        qml.SWAP(wires=[0, n_qubits + ancilla_idx])  # Route to ancilla
        ancilla_idx += 1
```

**Parameters to Modify** (in `__main__`):
- `iterations_list`: Number of iterations (e.g., `[150]`)
- `bond_dim_list`: Maximum MPS bond dimensions (e.g., `[60000]`)

**Output** (old structure):
- `data/mps_gate_implementation_results_1501.json`
- Contains: `iterations`, `max_bond_dim`, `execution_time`, `energy`

**Status**: Needs update to use experiment dict and new paths

---

#### **Option 2B: Measurement with Reset**

**File**: `numerical_simulation/gate_implementation_reset.py`

**Run Command**:
```bash
python numerical_simulation/gate_implementation_reset.py
```

**What it does**:
- Loads unitaries from experiment directory using `utils.return_data_collection_path()`
- Uses `qml.measure(0, reset=True)` instead of SWAP gates
- Measures the first qubit and resets it to |0⟩ after each pair of unitaries
- More efficient in terms of qubit count (no ancilla qubits needed)
- Configured via experiment dictionary

**Key Difference**:
```python
for i, U_s in enumerate(dilated_unitary):
    qml.QubitUnitary(U_s, wires=range(n_qubits))
    if i % 2 == 1:
        qml.measure(0, reset=True)  # Measure and reset instead of SWAP
```

**Parameters** (in `__main__`):
- `iterations_list = [10, 50, 100, 150]`
- `bond_dim_list = [5, 10, 50, 100]`
- `experiment = {"L": 4, "J": 1.0, "g": 1.2, "T": 150}`

**Path Logic**:
```python
data_collection_path = data/experiments/L4-J1.0-g1.2/
unitary_path = {data_collection_path}/dilated_unitaries.pickle
```

**Output**:
- `data/experiments/L4-J1.0-g1.2/mps_gate_implementation_results_with_reset.json`
- Contains: `iterations`, `max_bond_dim`, `execution_time`, `energy`

---

#### **Option 2C: Measurement with Manual Projection**

**File**: `numerical_simulation/gate_implementation_tensor_measure.py`

**Run Command**:
```bash
python numerical_simulation/gate_implementation_tensor_measure.py
```

**What it does**:
- Loads unitaries from experiment directory using `utils.return_data_collection_path()`
- Manually implements measurement projection without PennyLane's measure
- After each pair of unitaries, projects onto |0⟩ state for first qubit
- Extracts state vector and performs manual postselection
- Configured via experiment dictionary

**Measurement Implementation**:
```python
for i in range(0, no_of_iterations*2, 2):
    # Apply two unitaries
    result = apply_unitary_iteration(i, state)
    
    # Manual projection onto |0⟩ for first qubit
    psi_reshaped = result["state"].reshape(2, 16)
    psi_0 = psi_reshaped[0]  # Amplitudes where q0 = 0
    p0 = np.vdot(psi_0, psi_0).real
    state = np.kron(zero, psi_0 / np.sqrt(p0))  # Renormalize
```

**Parameters** (in `__main__`):
- `iterations_list = [10, 50, 100, 150]`
- `bond_dim_list = [5, 10, 50, 100]`
- `experiment = {"L": 4, "J": 1.0, "g": 1.2, "T": 150}`

**Path Logic**:
```python
data_collection_path = data/experiments/L4-J1.0-g1.2/
unitary_path = {data_collection_path}/dilated_unitaries.pickle
```

**Output**:
- `data/experiments/L4-J1.0-g1.2/mps_gate_implementation_results_discarding.json`
- Contains: `iterations`, `max_bond_dim`, `execution_time`, `energy`

---

### **Phase 3: Visualize Results** 

#### File: `numerical_simulation/plot_tensor_network.py`

**Run Command**:
```bash
python numerical_simulation/plot_tensor_network.py
```

**What it does**:
- Loads results from experiment directory using `utils.return_data_collection_path()`
- Selects which method to plot using `TestMethod` enum (RESET, MEASURE, or SWAP)
- Generates multiple plots:
  1. **Energy vs Iterations** - Shows convergence to ground state
  2. **Runtime vs Iterations** - Execution time analysis
  3. **Runtime vs Bond Dimension** - Scaling behavior
  4. **Energy vs Bond Dimension** - Accuracy vs bond dimension
  5. **Runtime Heatmap** - 2D visualization of performance

**Key Configuration**:
- `experiment = {"L": 4, "J": 1.0, "g": 1.2, "T": 150}`
- `method = TestMethod.RESET` (or `.MEASURE` or `.SWAP`)
- `DATA_FILE`: Constructed as `{data_collection_path}/{method.value}`
- `TRUE_ENERGY = -5.4315195827374945`: Expected ground state energy
- `SAVE_PLOTS = True`: Save plots to `plots/{method_name}/` subdirectories

**Method Options**:
- `TestMethod.RESET`: Loads `mps_gate_implementation_results_with_reset.json`
- `TestMethod.MEASURE`: Loads `mps_gate_implementation_results_discarding.json`
- `TestMethod.SWAP`: Loads `mps_gate_implementation_results_swap.json`

**Output Files** (in `plots/{method_name}/`):
- `energy_vs_iterations.png`
- `runtime_vs_iterations.png`
- `runtime_vs_bond_dim.png`
- `energy_vs_bond_dim.png`
- `runtime_heatmap.png`

---

### **Phase 4: Neutral Atom Circuit Mapping** (Optional) 

If you want to map the quantum circuits to neutral atom architectures:

#### File: `neutral_atom/mqt_hybridMap.ipynb`

**How to Run**:
1. Open in Jupyter or VS Code notebook interface
2. Execute cells sequentially

**What it does**:
1. **Cell 1**: 
   - Loads Lindblad operators using `utils.load_unitary_matrices(path)`
   - Path obtained from experiment directory structure
   - Builds Qiskit `QuantumCircuit` with unitaries
   - Transpiles to basis gates: `["rx", "rz", "cz", "swap"]`
   - Saves circuit as QASM file
   
2. **Cell 2**:
   - Defines neutral atom architecture from `architecture/example.json`
   - Configures `HybridNAMapper` with parameters:
     - Shuttling weights
     - Gate weights
     - Decay factors
   - Maps circuit to neutral atom architecture
   - Visualizes mapped circuit and architecture

**Architecture Configuration**:
- Grid-based neutral atom array
- Configurable AODs (Acousto-Optic Deflectors)
- Interaction radius and blocking factors
- Gate times and fidelities

**Output**:
- Mapped quantum circuit
- Architecture visualization
- Statistics (gate count, depth, shuttling operations)

---

## Utility Files

### `numerical_simulation/utils.py`

**Functions**:

1. **`return_data_collection_path(experiment: dict)`**
   - Constructs experiment directory path based on parameters
   - Format: `data/experiments/L{L}-J{J}-g{g}-T{T}/`
   - Example: `data/experiments/L4-J1.0-g1.2/`
   - Returns: Path object

2. **`load_unitary_matrices(path)`**
   - Loads dilated unitaries from pickle file at specified path
   - Returns: `(dilated_unitary, n_qubits)`
   - Path should be obtained from `generate_all_pickled_K()`

3. **`generate_all_pickled_K(data_path: str)`**
   - Generates path for dilated unitaries pickle file
   - Returns: `"{data_path}/dilated_unitaries.pickle"`

4. **`tmif4_hamiltonian_pauli(experiment: dict = None)`**
   - Constructs TFIM-4 Hamiltonian in two forms:
     - QuSpin format (for numerical simulation)
     - PennyLane Pauli operator format (for quantum circuits)
   - Parameters extracted from experiment dict: `L`, `J`, `g`
   - Returns: `(Hamiltonian_quspin, H_total)`

5. **`generate_psi_0_path(data_path: str)`**
   - Returns: `"{data_path}/psi0.npy"`

6. **`generate_psi_GS_path(data_path: str)`**
   - Returns: `"{data_path}/psi_GS.npy"`

7. **`return_current_time()`**
   - Returns: Current date as `'YYYY-MM-DD'`

8. **Path generation helpers**:
   - `generate_qasm_path(data_path)`: QASM output path
   - `generate_bqskit_output_path(data_path)`: BQSKit output path
   - `generate_fidelity_plot_path(data_path)`: Fidelity plot path

---

### `numerical_simulation/tfim4_operator.py`

**Class**: `TFIM4Operator`

**Purpose**: Alternative operator-based simulation method

**Constructor**: `__init__(psi_initial, psi_GS, experiment)`
- Takes initial state, ground state, and experiment configuration
- Stores experiment dict for path generation

**Methods**:
- `partial_trace(psi_var, n_qubits, dice)`: Trace out ancilla qubits
- `apply_operator(flip_dice)`: 
  - Loads dilated operators from experiment directory
  - Path: `utils.generate_all_pickled_K(data_collection_path)`
  - Applies operators with stochastic measurement
  - Returns fidelity list for comparison

**Usage**: Called from `tfim4.py` to compare with exact simulation

---

### `numerical_simulation/lindbladian_simulation/lindblad.py`

**Class**: `LindbladSimulator`

**Core Methods**:

1. **`__init__(H_op, A_op, filter_params)`**
   - Initialize with Hamiltonian, jump operator, and filter parameters

2. **`construct_jump_exact()`**
   - Constructs frequency-domain jump operator
   - Diagonalizes Hamiltonian to compute filtered transitions

3. **`step_Lindblad(...)`**
   - Propagates one time step of dilated Lindblad dynamics
   - Implements Trotter decomposition (1st or 2nd order)
   - Constructs dilated unitary operators

4. **`Lindblad_simulation(...)`**
   - Main simulation loop
   - Computes time evolution under Lindblad dynamics
   - **Saves operators** to pickle file via `save_operator(data_path, ops)`
   - Returns: energy, fidelity, and full operator list

5. **`save_operator(data_path, ops)`**
   - Saves dilated unitary operators to pickle file
   - Path: `"{data_path}/dilated_unitaries.pickle"`
   - Takes data_path parameter (experiment directory)

---

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│  PHASE 1: Generate Lindblad Operators                          │
│  File: tfim4.py                                                 │
├─────────────────────────────────────────────────────────────────┤
│  • Define TFIM-4 Hamiltonian (L=4, J=1.0, g=1.2)              │
│  • Compute ground state (E_GS, psi_GS)                        │
│  • Run exact Lindblad simulation (QuTiP)                       │
│  • Generate dilated operators (LindbladSimulator)              │
│  • Compare with TFIM4Operator method                           │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
          ┌──────────────────────────┐
          │  GENERATED DATA          │
          ├──────────────────────────┤
          │  lindblad_operators_     │
          │  150.pickle              │
          │  (300 unitary matrices)  │
          └────────┬─────────────────┘
                   │
        ┌──────────┴─────────────┬────────────────────┐
        │                        │                    │
        ▼                        ▼                    ▼
┌───────────────┐      ┌──────────────────┐   ┌─────────────────┐
│  PHASE 2A     │      │  PHASE 2B        │   │  PHASE 2C       │
│  gate_impl    │      │  gate_impl_reset │   │  gate_impl_     │
│  .py          │      │  .py             │   │  tensor_measure │
├───────────────┤      ├──────────────────┤   ├─────────────────┤
│ • Load unitaries   │ • Load unitaries  │   │ • Load unitaries │
│ • Apply w/ SWAP    │ • Apply w/ reset  │   │ • Manual measure │
│ • MPS simulation   │ • MPS simulation  │   │ • MPS simulation │
│ • Vary bond_dim    │ • Single run      │   │ • Vary bond_dim  │
└───────┬───────┘      └─────────┬────────┘   └────────┬─────────┘
        │                        │                     │
        ▼                        ▼                     ▼
   ┌────────────────────────────────────────────────────────┐
   │  GENERATED RESULTS (JSON)                              │
   ├────────────────────────────────────────────────────────┤
   │  data/mps_gate_implementation_results_*.json           │
   │  • iterations                                          │
   │  • max_bond_dim                                        │
   │  • execution_time                                      │
   │  • energy                                              │
   └────────────────────────┬───────────────────────────────┘
                            │
                            ▼
                  ┌─────────────────────┐
                  │  PHASE 3            │
                  │  plot_tensor_       │
                  │  network.py         │
                  ├─────────────────────┤
                  │ • Load JSON results │
                  │ • Generate plots    │
                  │ • Energy analysis   │
                  │ • Performance study │
                  └──────────┬──────────┘
                             │
                             ▼
                    ┌────────────────┐
                    │  PLOTS         │
                    ├────────────────┤
                    │  plots/*.png   │
                    └────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│  PHASE 4: Neutral Atom Mapping (Optional)                        │
│  File: neutral_atom/mqt_hybridMap.ipynb                          │
├──────────────────────────────────────────────────────────────────┤
│  • Load operators → Build Qiskit circuit                         │
│  • Transpile to neutral atom gates                               │
│  • Map to architecture (MQT HybridMapper)                        │
│  • Visualize mapped circuit                                      │
└──────────────────────────────────────────────────────────────────┘
```

---

## Quick Start Guide

### **Minimal Execution Path**:

```bash
# 1. Generate Lindblad operators (REQUIRED - RUN FIRST)
# Creates data/experiments/L4-J1.0-g1.2-T200/ with all necessary files
python numerical_simulation/tfim4.py

# 2. Run MPS simulation (choose one)
# Note: Update experiment dict to match the T value from tfim4.py
python numerical_simulation/gate_implementation_reset.py
# OR
python numerical_simulation/gate_implementation_tensor_measure.py

# 3. Visualize results
# Select method in file: method = TestMethod.RESET or TestMethod.MEASURE
python numerical_simulation/plot_tensor_network.py
```

### **Full Analysis Workflow**:

```bash
# Step 1: Generate operators for T=200
python numerical_simulation/tfim4.py

# Step 2: For each iteration count (10, 50, 100, 150), tfim4.py must be run 
# with T set to that value to generate the operators for that T
# Then run both MPS methods
python numerical_simulation/gate_implementation_reset.py
python numerical_simulation/gate_implementation_tensor_measure.py

# Step 3: Visualize each method's results
# Edit plot_tensor_network.py to change method:
#   method = TestMethod.RESET
#   method = TestMethod.MEASURE
python numerical_simulation/plot_tensor_network.py

# Step 4 (Optional): Map to neutral atom architecture
# Open neutral_atom/mqt_hybridMap.ipynb in Jupyter/VS Code
# Update to load from correct experiment directory
```

### **Important Notes**:

 **Experiment Directory Matching**: 
- The `T` value in `tfim4.py` determines the experiment directory name
- MPS scripts look for operators in `data/experiments/L4-J1.0-g1.2/`
- The `iteration` parameter in MPS scripts should match an existing `T` directory
- Example: If you run `tfim4.py` with `T=150`, then in MPS scripts set `experiment["T"]=150`

---

## Key Dependencies

From `pyproject.toml`:

- **QuTiP**: Exact Lindblad simulation (`mesolve`)
- **QuSpin**: Hamiltonian construction and diagonalization
- **PennyLane**: Quantum circuit simulation with MPS
- **Qiskit**: Quantum circuit construction and transpilation
- **MQT-QMAP**: Neutral atom architecture mapping
- **NumPy/SciPy**: Numerical operations and linear algebra
- **Matplotlib/Seaborn**: Visualization

---

## Parameter Tuning Guide

### **TFIM-4 Hamiltonian** (in `tfim4.py`):
- `L = 4`: System size (number of qubits)
- `J = 1.0`: Spin-spin coupling strength
- `g = 1.2`: Transverse field strength
- `T = 200`: Total simulation time (also determines directory name)
- `num_t = T`: Number of time steps (typically equals T)

### **Experiment Configuration** (in MPS scripts):
```python
experiment = {"L": 4, "J": 1.0, "g": 1.2, "T": 150}
```
- Must match parameters used in `tfim4.py` for that run
- `T` must match an existing experiment directory
- Different `T` values require separate `tfim4.py` runs

### **MPS Bond Dimension** (in gate_implementation files):
- Small bond dims (2-10): Fast but less accurate
- Medium bond dims (100-1000): Good balance
- Large bond dims (10000-60000): High accuracy but slow
- **Trade-off**: Higher bond dimension → better accuracy but longer runtime

### **Lindblad Filter** (in `tfim4.py`):
- `a = 2.5 * ||H||`: Upper energy cutoff
- `da = 0.5 * ||H||`: Upper filter width
- `b = gap`: Lower energy cutoff (spectral gap)
- `db = gap`: Lower filter width

---

## Troubleshooting

### **File Not Found Errors**:
- Ensure `tfim4.py` has been run first to generate experiment directory
- Check that experiment dict in MPS scripts matches existing directory
- Verify `data/experiments/L{L}-J{J}-g{g}-T{T}/` exists
- Check for `dilated_unitaries.pickle` in experiment directory
- Ensure `T` parameter matches between `tfim4.py` and MPS scripts

### **Directory Mismatch**:
- If MPS script can't find operators, check the `T` value
- Run: `ls data/experiments/` to see available experiment directories
- Update `experiment["T"]` in MPS scripts to match existing directory

### **Memory Issues**:
- Reduce `max_bond_dim` in gate implementation scripts
- Reduce `no_of_iterations` parameter
- Use `gate_implementation_reset.py` (requires fewer qubits)

### **Import Errors**:
- Install dependencies: `pip install -e .`
- Ensure virtual environment is activated
- Check Python version >= 3.11 (required by pyproject.toml)

### **Numerical Instability**:
- Check that ground state energy converges (should approach -5.43...)
- Verify fidelity increases to ~1.0
- Ensure bond dimension is sufficient for desired accuracy

---

## Expected Results

### **Ground State Energy**:
- **Exact**: E_GS ≈ -5.00 to -5.43 (depends on system size)
- **MPS Simulation**: Should converge to within 1% of exact value
- **Reference**: `TRUE_ENERGY = -5.4315195827374945` (from plot script)

### **Fidelity**:
- Should increase from ~0.0 to ~0.9-1.0 over iterations
- Indicates successful ground state preparation

### **Execution Time**:
- Depends heavily on bond dimension and iteration count
- Example: 150 iterations, bond_dim=60000 → several minutes to hours
- Scales roughly as O(bond_dim³) per iteration

---

## Advanced Topics

### **Modifying the Hamiltonian**:
1. Edit `tfim4.py` to change `L`, `J`, `g` parameters
2. Rerun to generate new operators
3. Rerun MPS simulations with new operators

### **Custom Architectures**:
1. Create JSON file in `neutral_atom/architecture/`
2. Define grid size, AOD count, interaction radius
3. Update notebook to load custom architecture

### **Different Jump Operators**:
1. Modify jump operator `A` in `tfim4.py`
2. Current: `A = Z ⊗ I ⊗ I ⊗ I` (measure first qubit)
3. Can use other operators for different dissipation channels

---

## File Dependencies Summary

```
tfim4.py
  ├── Imports: lindblad.py, tfim4_operator.py, utils.py
  ├── Creates: data/experiments/L{L}-J{J}-g{g}-T{T}/
  ├── Generates: metadata.yaml, psi0.npy, psi_GS.npy, dilated_unitaries.pickle
  └── Used by: ALL gate_implementation*.py files

gate_implementation_reset.py & gate_implementation_tensor_measure.py
  ├── Imports: utils.py
  ├── Requires: experiment dict with matching L, J, g, T parameters
  ├── Loads: dilated_unitaries.pickle from experiment directory
  ├── Generates: mps_gate_implementation_results_{method}.json in experiment dir
  └── Used by: plot_tensor_network.py

gate_implementation.py
  ├── Status: Needs updating to use new experiment-based structure
  └── Currently uses old hardcoded paths

plot_tensor_network.py
  ├── Imports: utils.py
  ├── Requires: experiment dict and TestMethod enum selection
  ├── Loads: JSON results from experiment directory
  └── Generates: plots/{method_name}/*.png

mqt_hybridMap.ipynb
  ├── Imports: utils.py
  ├── Loads: dilated_unitaries.pickle from experiment directory
  └── Generates: QASM circuits, visualizations

utils.py
  ├── Provides: Path generation functions
  ├── Key function: return_data_collection_path(experiment)
  └── Returns: Path to data/experiments/L{L}-J{J}-g{g}-T{T}/
```

---

## References

- **Lindblad Equation**: Master equation for open quantum systems
- **MPS (Matrix Product States)**: Efficient representation for 1D quantum systems
- **TFIM**: Transverse Field Ising Model - canonical quantum spin model
- **Neutral Atoms**: Promising platform for quantum computing using trapped atoms

---

## Contact & Support

For questions about specific components:
- **Lindblad simulation**: Check `lindblad.py` class documentation
- **MPS methods**: See PennyLane documentation for `default.tensor`
- **Neutral atom mapping**: See MQT-QMAP documentation

---

**Last Updated**: Generated based on codebase analysis
**Version**: 0.1.0
