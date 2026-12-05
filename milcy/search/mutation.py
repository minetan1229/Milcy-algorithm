"""Parametric mutation operators for 20-step origami genomes."""

from __future__ import annotations

import random
from typing import Optional

from milcy.interfaces import (
    PAPER_MODE_CLIP_BALLAST,
    PAPER_MODE_PURE_A4_80GSM,
    PURE_A4_DEFAULT_GSM,
    PURE_A4_MAX_GSM,
    PURE_A4_MIN_GSM,
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)


def _clamp(v: float, low: float, high: float) -> float:
    return max(low, min(high, v))


def mutate_parametric_config(
    parent: ParametricOrigamiConfig,
    mutation_rate: float = 0.35,
    rng: Optional[random.Random] = None,
) -> ParametricOrigamiConfig:
    """Apply stochastic mutation to high-level origami parameters."""
    r = rng or random.Random()

    # Phase 1: Nose mutation
    nose = parent.nose
    new_fold_count = nose.fold_count
    if r.random() < mutation_rate:
        # +/- 1 fold step within [3, 5] (fold_count >= 6 violates Gallivan limit on 100gsm A4)
        delta = r.choice([-1, 1])
        new_fold_count = int(_clamp(nose.fold_count + delta, 3.0, 5.0))

    new_taper = nose.taper_ratio
    if r.random() < mutation_rate:
        new_taper = _clamp(nose.taper_ratio + r.gauss(0.0, 0.05), 0.45, 0.85)

    new_nose_len = nose.nose_length_ratio
    if r.random() < mutation_rate:
        new_nose_len = _clamp(nose.nose_length_ratio + r.gauss(0.0, 0.06), 0.22, 0.42)

    paper_mode = getattr(parent, "paper_mode", PAPER_MODE_CLIP_BALLAST)
    is_pure_a4 = paper_mode == PAPER_MODE_PURE_A4_80GSM
    new_ballast = (
        0.0
        if is_pure_a4
        else _clamp(
            float(getattr(nose, "nose_ballast_g", 0.0)) + (r.gauss(0.0, 0.35) if r.random() < mutation_rate else 0.0),
            0.0,
            1.5,
        )
    )
    new_gsm = (
        _clamp(float(parent.paper_gsm), PURE_A4_MIN_GSM, PURE_A4_MAX_GSM)
        if is_pure_a4
        else float(parent.paper_gsm)
    )
    if is_pure_a4 and not (PURE_A4_MIN_GSM <= float(parent.paper_gsm) <= PURE_A4_MAX_GSM):
        new_gsm = PURE_A4_DEFAULT_GSM
    mutated_nose = ParametricNoseSpec(
        fold_count=new_fold_count,
        taper_ratio=new_taper,
        nose_length_ratio=new_nose_len,
        nose_ballast_g=new_ballast,
        fold_angles_deg=nose.fold_angles_deg,
    )

    # Phase 2: Keel mutation
    keel = parent.keel
    new_keel_depth = keel.keel_depth_ratio
    if r.random() < mutation_rate:
        new_keel_depth = _clamp(keel.keel_depth_ratio + r.gauss(0.0, 0.005), 0.06, 0.14)

    mutated_keel = ParametricKeelSpec(
        keel_depth_ratio=new_keel_depth,
        has_lock_fold=keel.has_lock_fold,
        lock_fold_angle_deg=keel.lock_fold_angle_deg,
        keel_layers=keel.keel_layers,
        crease_offset_u=keel.crease_offset_u,
    )

    # Phase 3: Wing mutation
    wing = parent.wing
    new_span = wing.wingspan_ratio
    if r.random() < mutation_rate:
        new_span = _clamp(wing.wingspan_ratio + r.gauss(0.0, 0.04), 0.55, 0.88)

    new_dihedral = wing.dihedral_deg
    if r.random() < mutation_rate:
        new_dihedral = _clamp(wing.dihedral_deg + r.gauss(0.0, 1.0), 0.0, 8.0)

    new_elevon_l = wing.elevon_left_deg
    new_elevon_r = wing.elevon_right_deg
    if r.random() < mutation_rate:
        delta_e = r.gauss(0.0, 1.2)
        new_elevon_l = _clamp(wing.elevon_left_deg + delta_e, -4.0, 8.0)
        # Keep symmetric by default with occasional slight trim
        new_elevon_r = new_elevon_l if (r.random() > 0.15) else _clamp(
            wing.elevon_right_deg + delta_e + r.gauss(0.0, 0.3), -4.0, 8.0
        )

    new_winglet = wing.winglet_angle_deg
    if r.random() < mutation_rate:
        new_winglet = _clamp(wing.winglet_angle_deg + r.gauss(0.0, 5.0), 15.0, 80.0)

    new_has_winglet = (not wing.has_winglet) if (r.random() < 0.15 * mutation_rate) else wing.has_winglet
    mutated_wing = ParametricWingSpec(
        wingspan_ratio=new_span,
        dihedral_deg=new_dihedral,
        elevon_left_deg=new_elevon_l,
        elevon_right_deg=new_elevon_r,
        winglet_angle_deg=new_winglet,
        has_winglet=new_has_winglet,
    )

    child = ParametricOrigamiConfig(
        nose=mutated_nose,
        keel=mutated_keel,
        wing=mutated_wing,
        paper_gsm=new_gsm,
        grain_angle_deg=parent.grain_angle_deg,
        paper_mode=paper_mode,
    )
    if child == parent:
        delta_e = r.choice([-0.8, 0.8])
        forced_e = _clamp(wing.elevon_left_deg + delta_e, -4.0, 8.0)
        if abs(forced_e - wing.elevon_left_deg) < 1.0e-9:
            forced_e = _clamp(wing.elevon_left_deg - delta_e, -4.0, 8.0)
        child = ParametricOrigamiConfig(
            nose=mutated_nose,
            keel=mutated_keel,
            wing=ParametricWingSpec(
                wingspan_ratio=new_span,
                dihedral_deg=new_dihedral,
                elevon_left_deg=forced_e,
                elevon_right_deg=forced_e,
                winglet_angle_deg=new_winglet,
                has_winglet=new_has_winglet,
            ),
            paper_gsm=new_gsm,
            grain_angle_deg=parent.grain_angle_deg,
            paper_mode=paper_mode,
        )
    return child


def crossover_parametric_config(
    parent_a: ParametricOrigamiConfig,
    parent_b: ParametricOrigamiConfig,
    rng: Optional[random.Random] = None,
) -> ParametricOrigamiConfig:
    """Blend/uniform crossover combining nose, keel, and wing traits from two elites."""
    r = rng or random.Random()
    w = r.uniform(0.25, 0.75)

    mode_a = getattr(parent_a, "paper_mode", PAPER_MODE_CLIP_BALLAST)
    mode_b = getattr(parent_b, "paper_mode", PAPER_MODE_CLIP_BALLAST)
    xo_mode = PAPER_MODE_PURE_A4_80GSM if (mode_a == PAPER_MODE_PURE_A4_80GSM or mode_b == PAPER_MODE_PURE_A4_80GSM) else mode_a
    is_pure_xo = xo_mode == PAPER_MODE_PURE_A4_80GSM

    na, nb = parent_a.nose, parent_b.nose
    nose = ParametricNoseSpec(
        fold_count=na.fold_count if r.random() < 0.5 else nb.fold_count,
        taper_ratio=_clamp(w * na.taper_ratio + (1.0 - w) * nb.taper_ratio, 0.45, 0.85),
        nose_length_ratio=_clamp(w * na.nose_length_ratio + (1.0 - w) * nb.nose_length_ratio, 0.22, 0.42),
        nose_ballast_g=0.0 if is_pure_xo else _clamp(
            w * float(getattr(na, "nose_ballast_g", 0.0)) + (1.0 - w) * float(getattr(nb, "nose_ballast_g", 0.0)),
            0.0,
            1.5,
        ),
        fold_angles_deg=na.fold_angles_deg if r.random() < 0.5 else nb.fold_angles_deg,
    )

    ka, kb = parent_a.keel, parent_b.keel
    keel = ParametricKeelSpec(
        keel_depth_ratio=_clamp(w * ka.keel_depth_ratio + (1.0 - w) * kb.keel_depth_ratio, 0.06, 0.14),
        has_lock_fold=ka.has_lock_fold if r.random() < 0.5 else kb.has_lock_fold,
        lock_fold_angle_deg=ka.lock_fold_angle_deg if r.random() < 0.5 else kb.lock_fold_angle_deg,
        keel_layers=ka.keel_layers if r.random() < 0.5 else kb.keel_layers,
        crease_offset_u=_clamp(w * ka.crease_offset_u + (1.0 - w) * kb.crease_offset_u, 0.48, 0.52),
    )

    wa, wb = parent_a.wing, parent_b.wing
    elev_l = _clamp(w * wa.elevon_left_deg + (1.0 - w) * wb.elevon_left_deg, -4.0, 8.0)
    elev_r = _clamp(w * wa.elevon_right_deg + (1.0 - w) * wb.elevon_right_deg, -4.0, 8.0)
    wing = ParametricWingSpec(
        wingspan_ratio=_clamp(w * wa.wingspan_ratio + (1.0 - w) * wb.wingspan_ratio, 0.55, 0.88),
        dihedral_deg=_clamp(w * wa.dihedral_deg + (1.0 - w) * wb.dihedral_deg, 0.0, 8.0),
        elevon_left_deg=elev_l,
        elevon_right_deg=elev_r,
        winglet_angle_deg=_clamp(w * wa.winglet_angle_deg + (1.0 - w) * wb.winglet_angle_deg, 15.0, 80.0),
        has_winglet=wa.has_winglet if r.random() < 0.5 else wb.has_winglet,
    )

    chosen_gsm = parent_a.paper_gsm
    if is_pure_xo and not (PURE_A4_MIN_GSM <= float(chosen_gsm) <= PURE_A4_MAX_GSM):
        chosen_gsm = PURE_A4_DEFAULT_GSM
    return ParametricOrigamiConfig(
        nose=nose,
        keel=keel,
        wing=wing,
        paper_gsm=chosen_gsm,
        grain_angle_deg=parent_a.grain_angle_deg if r.random() < 0.5 else parent_b.grain_angle_deg,
        paper_mode=xo_mode,
    )
