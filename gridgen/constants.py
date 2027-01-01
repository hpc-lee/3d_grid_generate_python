"""Constants used across the 3D grid generation package."""

X_DIRE = 0
Y_DIRE = 1
Z_DIRE = 2

DIRE_MAP = {"x": X_DIRE, "y": Y_DIRE, "z": Z_DIRE}

# Elliptic method selection.
LINEAR_TFI = 0
ELLI_DIRI = 1
ELLI_HIGEN = 2

METHOD_MAP = {
    "linear_tfi": LINEAR_TFI,
    "elli_diri": ELLI_DIRI,
    "elli_higen": ELLI_HIGEN,
}
METHOD_NAMES = {value: key for key, value in METHOD_MAP.items()}
