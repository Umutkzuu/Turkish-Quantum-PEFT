"""Turkish-Quantum-PEFT: quantum vs classical adapters on Bilge-9B-Base."""
from .pqc import PQC
from .adapters import AdapterLinear, inject_adapters, count_trainable, matched_mlp_hidden

__version__ = "0.1.0"
