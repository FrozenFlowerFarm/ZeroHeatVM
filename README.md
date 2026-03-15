# ZeroHeatVM: Reversible Neural Architecture PoC

ZeroHeatVM is a logical Proof of Concept (PoC) for an ultra-low-power, thermodynamically reversible Artificial Intelligence architecture. 

Standard computing destroys information (erasing bits), which fundamentally releases physical heat according to Landauer's Principle ($E = k_B T \ln 2$). This project simulates an AI engine built entirely on reversible logic gates, where no information is erased, zero theoretical heat is generated, and all computations are perfectly unwound.



## The Architecture Stack

This VM is built from the quantum level up to the deep-network level:

1. **The Physics Primitives (`src/gates.py`):** Implements purely reversible logic gates (Toffoli and CNOT). Every input can be perfectly deduced from the output.
2. **The Math Engine (`src/adder.py`, `src/multiplier.py`):** Chains reversible gates to perform binary addition and multiplication, safely accumulating "garbage" bits to maintain thermodynamic balance.
3. **The Deep AI (`src/neuron.py`, `src/layer.py`, `src/network.py`):** Scales the math into a multi-layer Neural Network. It utilizes **Bennett's Trick**, holding the thermodynamic garbage state of the entire forward pass, and executing a strict Last-In-First-Out (LIFO) uncomputation to restore the system to zero-heat equilibrium.

## The NPU Overseer & Approximate Computing (`src/npu_sim.py`)

To solve the simulation overhead of reversible computing, this VM features a simulated Neural Processing Unit (NPU) with built-in Approximate Computing logic.

* **Macro Packaging:** The NPU monitors the computation stream. When it recognizes a repeating AI workload, it packages the exact thermodynamic state into read-only memory.
* **Fuzzy Logic (Hamming Distance):** The NPU calculates the Hamming distance of incoming, noisy data. If the data is within a defined tolerance, the NPU bypasses the physical logic gates and uses the cached Macro.
* **The Heat Penalty:** When the NPU uses Fuzzy Logic, the uncomputation phase mathematically erases the noisy difference. The NPU telemetry actively tracks these "erased bits" as an accumulated heat penalty, providing a real-time scoreboard balancing physical gates bypassed vs. thermodynamic heat leaked.

## How to Run the Stress Test

1. Navigate to the root directory.
2. Run the main simulation:
   ```bash
   python main.py