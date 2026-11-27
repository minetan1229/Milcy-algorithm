"""Milcy-algorithm: Morphogenetic Quality-Diversity (QD) paper-airplane discovery
with 3D Mesh-Direct Vortex Lattice Method (VLM) aerodynamics and lightweight 6-DoF flight.
"""

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver

__all__ = [
    "DeterministicFlightBenchmark",
    "LightweightFlight6DoF",
    "VLMPolar",
    "VLMSolver",
]
