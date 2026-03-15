# src/multiplier.py
from src.gates import ToffoliGate
from src.adder import ReversibleAdder

class ReversibleMultiplier:
    """
    A 2-bit Reversible Multiplier (The core of a Neuron's weight calculation).
    Multiplies two bits (A and B) and produces a result.
    """
    @staticmethod
    def execute(a: int, b: int, anc: int) -> tuple[int, int, int]:
        # In its simplest form, multiplying two bits is an AND operation.
        # A Toffoli gate where the target bit is 0 acts as a perfect AND gate.
        assert anc == 0, "Ancillary bit must be 0."
        
        # a, b are inputs; anc is the 'wire' that becomes the product.
        a_out, b_out, product = ToffoliGate.execute(a, b, anc)
        
        return a_out, b_out, product

    @staticmethod
    def uncompute(a_out: int, b_out: int, product: int) -> tuple[int, int, int]:
        # Uncompute to clean the memory wires
        return ToffoliGate.uncompute(a_out, b_out, product)