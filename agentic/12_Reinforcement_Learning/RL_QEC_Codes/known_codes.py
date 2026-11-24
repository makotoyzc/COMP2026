"""Stabilizer generators of the known codes (signs dropped)."""
from paulis import code_from_strs

PHASE_FLIP_3 = code_from_strs(["XXI", "IXX"])           # fixes single Z errors
BIT_FLIP_3 = code_from_strs(["ZZI", "IZZ"])             # fixes single X errors

FIVE_QUBIT = code_from_strs(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"])   # [[5,1,3]]

STEANE = code_from_strs(["IIIXXXX", "IXXIIXX", "XIXIXIX",           # [[7,1,3]]
                         "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ"])

SHOR = code_from_strs(["ZZIIIIIII", "IZZIIIIII", "IIIZZIIII",       # [[9,1,3]]
                       "IIIIZZIII", "IIIIIIZZI", "IIIIIIIZZ",
                       "XXXXXXIII", "IIIXXXXXX"])

KNOWN = {"3-qubit phase flip": PHASE_FLIP_3, "3-qubit bit flip": BIT_FLIP_3,
         "5-qubit": FIVE_QUBIT, "Steane": STEANE, "Shor": SHOR}
