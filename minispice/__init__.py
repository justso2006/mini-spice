"""Mini-SPICE：小型電路模擬器與蒙地卡羅良率分析。"""
from .circuit import Circuit
from .errors import CircuitError, ConvergenceError, MiniSpiceError, NetlistError, SingularMatrixError
from .montecarlo import run_monte_carlo, wilson_interval
from .parser import parse_file, parse_netlist
from .solver import solve_dc
from .transient import solve_transient

__version__ = "1.0.0"
__all__ = [
    "Circuit", "parse_file", "parse_netlist", "solve_dc", "solve_transient",
    "run_monte_carlo", "wilson_interval", "MiniSpiceError", "NetlistError",
    "CircuitError", "SingularMatrixError", "ConvergenceError",
]
