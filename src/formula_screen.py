import re

MASS = {
    "C": 12.0, "H": 1.00782503223, "N": 14.00307400443,
    "O": 15.99491461957, "S": 31.9720711744, "P": 30.97376199842,
    "F": 18.99840316273, "Cl": 34.968852682, "Br": 78.9183376,
    "I": 126.9044719, "B": 11.00930536, "Si": 27.97692653465,
    "As": 74.92159457, "Se": 79.9165218, "Sn": 119.9022016,
}

PROTON = 1.007276466621

WATER = 18.010564684

ADDUCT_SHIFT = {
    "[M+H]+": PROTON,
    "[M+NH4]+": 18.03382555,
    "[M-H2O+H]+": PROTON - WATER,
    "[M-2H2O+H]+": PROTON - 2 * WATER,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H]-": -PROTON,
    "[M-H2O-H]-": -WATER - PROTON,
    "[M+CH2O2-H]-": 46.005479303 - PROTON,
    "[M+Cl]-": 34.96940126,
}

FORMULA_PART = re.compile(r"([A-Z][a-z]?)(\d*)")

def formula_mass(formula):
    parts = FORMULA_PART.findall(formula)
    if not parts or "".join(element + count for element, count in parts) != formula:
        return None
    try:
        return sum(MASS[element] * (int(count) if count else 1) for element, count in parts)
    except KeyError:
        return None
