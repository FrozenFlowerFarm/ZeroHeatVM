# main.py
from src.network import ReversibleDeepNetwork
from src.npu_sim import NPUOverseer

def run_fuzzy_simulation():
    print("--- Reversible AI: Approximate Computing (Fuzzy Logic) ---\n")
    
    deep_net = ReversibleDeepNetwork(layer_sizes=[2, 2])
    
    # NPU learns after 2 passes, and tolerates exactly 1 bit of noise.
    npu = NPUOverseer(threshold=2, fuzzy_tolerance=1)
    
    # The Weight Matrix remains static
    network_weights = [
        [[1, 1], [1, 0]],
        [[0, 1], [1, 1]]
    ]
    
    # The Data Sequence
    base_input = [1, 0]              # The baseline reality
    noisy_input_1 = [1, 1]           # 1 bit off (Should trigger Fuzzy)
    noisy_input_2 = [0, 0]           # 1 bit off (Should trigger Fuzzy)
    too_noisy_input = [0, 1]         # 2 bits off (Should force a Hard Compute)

    test_sequence = [
        (1, base_input, "Training Base"),
        (2, base_input, "Training Base (Learns Macro)"),
        (3, base_input, "Exact Match Test"),
        (4, noisy_input_1, "Fuzzy Test (1 bit noise)"),
        (5, noisy_input_2, "Fuzzy Test (1 bit noise)"),
        (6, too_noisy_input, "Rejection Test (2 bits noise)")
    ]

    for cycle, current_input, description in test_sequence:
        print(f"--- Cycle {cycle}: {description} | Input: {current_input} ---")
        
        final_output, full_network_state = npu.execute_with_tracker(
            "Deep_Layer_Alpha",
            deep_net.execute,
            current_input,
            network_weights
        )
        
        # Thermodynamics: Uncompute the deep stack
        cleanup = deep_net.uncompute(full_network_state)
        
        # To show the physics of the heat penalty, we extract the uncomputed input 
        # from the very first neuron of the first layer.
        uncomputed_input = [cleanup[0][0][0], cleanup[0][0][2]]
        
        if uncomputed_input == current_input:
            print(f" Thermodynamic Equilibrium PERFECT. (Restored to {uncomputed_input})\n")
        else:
            print(f" HEAT LEAK DETECTED! Input was {current_input}, but uncomputed to {uncomputed_input}.")
            print(" (This is the physical cost of Approximate Computing)\n")

    # --- THE SCOREBOARD ---
    npu.print_telemetry()

if __name__ == "__main__":
    run_fuzzy_simulation()