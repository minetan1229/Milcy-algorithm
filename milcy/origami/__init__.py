"""Stage 1: Parametric origami grammar, 2.5D/3D folding kernel, Tier-0 validation, and MCTS.

Modules:
  - adapter: OrigamiAdapter, Tier-0 physical gate, airframe geometry & inertia extraction.
  - layout: OrigamiLayoutParams & canonical fold coordinate calculation (shared SSOT).
  - mechanics: Paper thickness, Gallivan limit, orthotropic modulus, elastica & inertia transform.
  - compiler: ParametricOrigamiCompiler, crease-pattern physics & Kawasaki/Maekawa audit.
  - kernel_25d: Sequential2DOrigamiKernel, 2.5D macro fold compilation.
  - domain: Procedural 3D crease-pattern folding engine, layer assignment, skinning mesh.
  - genome: OrigamiGenome data model, folding, penetration/grip checks, recipe/SVG export.
  - validation_fixes: Structural/aeroelastic mechanics & geometric validation helpers.
  - mcts: MCTSOrigamiGenerator for initial feasible origami skeletons.
"""
