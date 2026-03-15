# src/gates.py

class ToffoliGate:
    """3-bit reversible gate: CCNOT"""
    @staticmethod
    def execute(a: int, b: int, c: int) -> tuple[int, int, int]:
        # Bitwise AND for control bits, XOR to flip the target bit
        return a, b, c ^ (a & b)
    
    @staticmethod
    def uncompute(a_out: int, b_out: int, c_out: int) -> tuple[int, int, int]:
        # Toffoli is its own inverse
        return ToffoliGate.execute(a_out, b_out, c_out)

class CNOTGate:
    """2-bit reversible gate: Controlled-NOT"""
    @staticmethod
    def execute(a: int, b: int) -> tuple[int, int]:
        # If 'a' is 1, flip 'b'. Otherwise, leave 'b' alone.
        return a, a ^ b

    @staticmethod
    def uncompute(a_out: int, b_out: int) -> tuple[int, int]:
        # CNOT is also its own inverse
        return CNOTGate.execute(a_out, b_out)