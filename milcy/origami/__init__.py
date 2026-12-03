"""Stage 1: Parametric 16-24 step origami grammar, 2.5D/3D folding, Tier 0 validation, and MCTS."""

from milcy.origami.adapter import OrigamiAdapter, extract_airframe_geometry, validate_tier0
from milcy.origami.compiler import ParametricOrigamiCompiler, compile_macro_steps, compile_steps, folded_nose_thickness_m, paper_thickness_m
from milcy.origami.domain import Crease, CreasePattern, FoldedFace, OrigamiMesh
from milcy.origami.genome import FoldStep, OrigamiGenome, fold_genome
from milcy.origami.kernel_25d import Sequential2DOrigamiKernel, compile_macro_origami
from milcy.origami.layout import OrigamiLayoutParams, compute_origami_layout_params
from milcy.origami.mcts import MCTSOrigamiGenerator

__all__ = [
    "Crease",
    "CreasePattern",
    "FoldStep",
    "FoldedFace",
    "MCTSOrigamiGenerator",
    "OrigamiAdapter",
    "OrigamiGenome",
    "OrigamiLayoutParams",
    "OrigamiMesh",
    "ParametricOrigamiCompiler",
    "Sequential2DOrigamiKernel",
    "compile_macro_origami",
    "compile_macro_steps",
    "compile_steps",
    "compute_origami_layout_params",
    "extract_airframe_geometry",
    "fold_genome",
    "folded_nose_thickness_m",
    "paper_thickness_m",
    "validate_tier0",
]
