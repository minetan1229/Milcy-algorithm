"""3D Mesh-Direct VLM aerodynamic solver, lightweight 6-DoF integrator, and benchmark."""

from milcy.aero.aeroelastic import elastica_cantilever_tip, orthotropic_spanwise_modulus
from milcy.aero.backend import ComputeBackend, resolve_backend
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import FlightState, FlightSummary, LightweightFlight6DoF
from milcy.aero.vlm import VLMPanel, VLMPolar, VLMSolver, extract_vlm_panels_from_faces

__all__ = [
    "ComputeBackend",
    "elastica_cantilever_tip",
    "orthotropic_spanwise_modulus",
    "DeterministicFlightBenchmark",
    "resolve_backend",
    "FlightState",
    "FlightSummary",
    "LightweightFlight6DoF",
    "VLMPanel",
    "VLMPolar",
    "VLMSolver",
    "extract_vlm_panels_from_faces",
]
