# src/neuron.py
from src.multiplier import ReversibleMultiplier
from src.adder import ReversibleAdder

class ReversibleNeuron:
    """
    A 2-input Reversible Neuron.
    It performs (In1 * W1) + (In2 * W2) and then uncomputes.
    """
    @staticmethod
    def execute(in1: int, w1: int, in2: int, w2: int):
        # Ancillary bits (blank wires) for the multipliers and adders
        anc_m1, anc_m2, anc_add = 0, 0, 0
        
        # 1. Multiply inputs by weights
        i1, weight1, prod1 = ReversibleMultiplier.execute(in1, w1, anc_m1)
        i2, weight2, prod2 = ReversibleMultiplier.execute(in2, w2, anc_m2)
        
        # 2. Sum the products
        # We treat prod1 and prod2 as A and B for our adder. 
        # Cin is 0 for this simple neuron.
        g1, g2, sum_out, cout = ReversibleAdder.execute(prod1, prod2, 0, anc_add)
        
        # This state contains the result (sum_out, cout) and all the garbage bits 
        # needed to walk back to zero heat.
        return (i1, weight1, i2, weight2), (g1, g2, sum_out, cout)

    @staticmethod
    def uncompute(inputs, computed_state):
        # To clean the memory, we reverse the entire neuron's logic
        i1, w1, i2, w2 = inputs
        g1, g2, sum_out, cout = computed_state
        
        # 1. Uncompute the Addition
        # Note: We are ignoring the 'uncompute' of the bits we extracted 
        # (the copy tax), focusing on the internal wires.
        p1, p2, cin, anc_add = ReversibleAdder.uncompute(g1, g2, sum_out, cout)
        
        # 2. Uncompute the Multiplications
        in1, weight1, anc_m1 = ReversibleMultiplier.uncompute(i1, w1, p1)
        in2, weight2, anc_m2 = ReversibleMultiplier.uncompute(i2, w2, p2)
        
        return (in1, weight1, in2, weight2, anc_m1, anc_m2, anc_add)