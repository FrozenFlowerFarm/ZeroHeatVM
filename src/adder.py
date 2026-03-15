# src/adder.py
from src.gates import ToffoliGate, CNOTGate

class ReversibleAdder:
    """
    A near-zero heat Full Adder.
    Inputs: A, B, Carry-In (cin), Ancillary Zero (anc)
    Outputs: Garbage1, Garbage2, Sum, Carry-Out (cout)
    """
    @staticmethod
    def execute(a: int, b: int, cin: int, anc: int) -> tuple[int, int, int, int]:
        # The ancillary bit acts as a blank canvas to absorb the carry-out without overwriting data
        assert anc == 0, "Ancillary bit must start at 0."
        
        # Forward pass: Stringing the physical logic gates together
        a1, b1, anc1 = ToffoliGate.execute(a, b, anc)
        a2, b2 = CNOTGate.execute(a1, b1)
        b3, cin1, cout = ToffoliGate.execute(b2, cin, anc1)
        b4, sum_out = CNOTGate.execute(b3, cin1)
        
        # We return the new state (which includes our answers and our garbage history)
        return a2, b4, sum_out, cout

    @staticmethod
    def uncompute(a_out: int, b_out: int, sum_out: int, cout: int) -> tuple[int, int, int, int]:
        # Reverse pass: To perfectly uncompute, we must run the exact gates in strictly REVERSE order.
        b3, cin1 = CNOTGate.uncompute(b_out, sum_out)
        b2, cin, anc1 = ToffoliGate.uncompute(b3, cin1, cout)
        a1, b1 = CNOTGate.uncompute(a_out, b2)
        a, b, anc = ToffoliGate.uncompute(a1, b1, anc1)
        
        return a, b, cin, anc