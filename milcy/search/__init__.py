"""Stage 2 QD Search: 3D MAP-Elites grid archive, island engine, mutation, and RBF surrogate.

Modules:
  - engine: MAPElitesEngine (batch/island evolution, curiosity selection, SAIL pre-screening).
  - grid: MAPElitesGridArchive (6x6x6 wing-loading x stability x aspect-ratio archive).
  - mutation: Parametric mutation & crossover operators for ParametricOrigamiConfig.
  - surrogate: Pure-NumPy GP/RBF UCB surrogate model for pre-screening.
"""
