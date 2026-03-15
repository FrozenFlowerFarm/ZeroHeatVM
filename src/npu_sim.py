# src/npu_sim.py

class NPUOverseer:
    """
    Simulates an ultra-low-power NPU with Approximate Computing (Fuzzy Logic).
    It accepts a small heat penalty to save massive physical gate computations.
    """
    def __init__(self, threshold: int = 3, fuzzy_tolerance: int = 1):
        self.threshold = threshold 
        self.fuzzy_tolerance = fuzzy_tolerance # How many bits can differ before we recalculate
        self.history = {}
        self.macros = {}
        
        # --- TELEMETRY SCOREBOARD ---
        self.stats_total_requests = 0
        self.stats_macros_used = 0
        self.stats_gates_bypassed = 0
        self.stats_heat_penalty = 0 # Tracks bits 'erased' (leaked as heat) due to approximations

    def _freeze(self, data):
        """Recursively converts lists and tuples to fully immutable states."""
        if isinstance(data, (list, tuple)): 
            return tuple(self._freeze(i) for i in data)
        if isinstance(data, dict):
            return tuple((k, self._freeze(v)) for k, v in sorted(data.items()))
        return data

    def _flatten(self, data):
        """Flattens nested tuples into a 1D list of bits to easily compare them."""
        flat_list = []
        if isinstance(data, (list, tuple)):
            for item in data:
                flat_list.extend(self._flatten(item))
        else:
            flat_list.append(data)
        return flat_list

    def _calculate_distance(self, args1, args2):
        """Calculates the Hamming distance (number of different bits) between two inputs."""
        flat1 = self._flatten(args1)
        flat2 = self._flatten(args2)
        
        # If the structures are fundamentally different sizes, it's not a match
        if len(flat1) != len(flat2):
            return float('inf') 
            
        # Count how many bits are different
        return sum(1 for a, b in zip(flat1, flat2) if a != b)

    def execute_with_tracker(self, operation_name: str, forward_func, *args) -> tuple:
        self.stats_total_requests += 1
        frozen_args = self._freeze(args)
        state_key = (operation_name, frozen_args)
        gates_in_op = 56 if "Layer" in operation_name else 14

        # 1. EXACT MACRO CHECK
        if state_key in self.macros:
            self.stats_macros_used += 1
            self.stats_gates_bypassed += gates_in_op
            print(f" [NPU EXACT MATCH] Saved {gates_in_op} gates. Heat Penalty: 0")
            return self.macros[state_key]

        # 2. FUZZY MACRO CHECK (The Approximate Computing Layer)
        for cached_key, cached_state in self.macros.items():
            cached_op_name, cached_args = cached_key
            
            if cached_op_name == operation_name:
                distance = self._calculate_distance(frozen_args, cached_args)
                
                # If the data is 'close enough', we trigger the fuzzy macro
                if 0 < distance <= self.fuzzy_tolerance:
                    self.stats_macros_used += 1
                    self.stats_gates_bypassed += gates_in_op
                    
                    # We pay a thermodynamic penalty equal to the bits we glossed over
                    self.stats_heat_penalty += distance
                    
                    print(f" [NPU FUZZY MATCH] Distance: {distance} bit. Saved {gates_in_op} gates. Heat Penalty: {distance}")
                    return cached_state # Return the cached, approximate state

        # 3. THE HARD COMPUTE
        computed_state = forward_func(*args)
        
        # 4. THE TRACKER
        if state_key not in self.history:
            self.history[state_key] = 0
        self.history[state_key] += 1

        # 5. THE MACRO CREATOR
        if self.history[state_key] >= self.threshold:
            print(f" [NPU LEARNING] Threshold met! Packaging Macro for: {operation_name}")
            self.macros[state_key] = computed_state

        return computed_state

    def print_telemetry(self):
        print("\n" + "="*45)
        print(" 📊 NPU ENERGY TELEMETRY SCOREBOARD")
        print("="*45)
        print(f" Total Operations Requested: {self.stats_total_requests}")
        print(f" Operations Bypassed (Macro): {self.stats_macros_used}")
        print(f" Total Physical Gates Saved: {self.stats_gates_bypassed} gates")
        print(f" Accumulated Heat Penalty:   {self.stats_heat_penalty} bits leaked")
        
        net_savings = self.stats_gates_bypassed - self.stats_heat_penalty
        efficiency = (self.stats_macros_used / self.stats_total_requests) * 100 if self.stats_total_requests > 0 else 0
        
        print(f" Net Energy Saved:           {net_savings} net units")
        print(f" NPU Efficiency Rating:      {efficiency:.1f}%")
        print("="*45 + "\n")