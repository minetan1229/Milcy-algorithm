"""Parametric mutation operators for 20-step origami genomes."""

from __future__ import annotations

import random
from typing import Optional

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)


def _clamp(v: float, low: float, high: float) -> float:
    return max(low, min(high, v))


def _snap_holdable_elevon(v: float) -> float:
    """Snap elevon deflection out of the 80 gsm A4 paper springback dead-band (0 < |deg| < 2.0)."""
    if abs(v) < 1.0:
        return 0.0
    if abs(v) < 2.0:
        return 2.0 if v > 0.0 else -2.0
    return v


def _project_strict_v2_elevon(
    elevon_deg: float,
    *,
    has_winglet: bool,
    allow_4valent_gusset: bool,
    wing_spec: ParametricWingSpec,
    nose_spec: ParametricNoseSpec,
    keel_spec: ParametricKeelSpec,
) -> float:
    """Project elevon deflection into the strict_v2 hand-foldable domain (C1 4-valent gusset aware)."""
    if not has_winglet:
        return _snap_holdable_elevon(elevon_deg)
    if not allow_4valent_gusset:
        return 0.0
    if elevon_deg < 3.0:
        return 0.0
    cand_e = _clamp(elevon_deg, 6.0, 12.0)
    from milcy.origami.layout import compute_origami_layout_params, validate_4valent_gusset_vertex
    probe_cfg = ParametricOrigamiConfig(
        nose=nose_spec,
        keel=keel_spec,
        wing=ParametricWingSpec(
            wingspan_ratio=wing_spec.wingspan_ratio,
            dihedral_deg=wing_spec.dihedral_deg,
            elevon_left_deg=cand_e,
            elevon_right_deg=cand_e,
            winglet_angle_deg=wing_spec.winglet_angle_deg,
            has_winglet=True,
        ),
    )
    lp = compute_origami_layout_params(probe_cfg)
    if not lp.has_winglet_eff:
        return _snap_holdable_elevon(cand_e)
    res = validate_4valent_gusset_vertex(lp.winglet_u, lp.elevon_v, lp.wing_u, lp.winglet_angle, cand_e)
    return cand_e if bool(res.get("valid")) else 0.0


def mutate_parametric_config(
    parent: ParametricOrigamiConfig,
    mutation_rate: float = 0.35,
    rng: Optional[random.Random] = None,
    *,
    strict_v2: bool = False,
    allow_4valent_gusset: bool = False,
) -> ParametricOrigamiConfig:
    """Apply stochastic mutation to high-level origami parameters."""
    r = rng or random.Random()

    # Phase 1: Nose mutation
    max_fold_count = 4.0 if strict_v2 else 5.0
    nose = parent.nose
    new_fold_count = int(_clamp(nose.fold_count, 3.0, max_fold_count))
    if r.random() < mutation_rate:
        # +/- 1 fold step within [3, 5] (capped at 4 under strict_v2 for >= 7 mm nose creases)
        delta = r.choice([-1, 1])
        new_fold_count = int(_clamp(new_fold_count + delta, 3.0, max_fold_count))

    new_taper = nose.taper_ratio
    if r.random() < mutation_rate:
        new_taper = _clamp(nose.taper_ratio + r.gauss(0.0, 0.05), 0.45, 0.85)

    new_nose_len = nose.nose_length_ratio
    if r.random() < mutation_rate:
        new_nose_len = _clamp(nose.nose_length_ratio + r.gauss(0.0, 0.06), 0.22, 0.42)

    mutated_nose = ParametricNoseSpec(
        fold_count=new_fold_count,
        taper_ratio=new_taper,
        nose_length_ratio=new_nose_len,
        nose_ballast_g=0.0,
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
        max_e = 12.0 if (strict_v2 and allow_4valent_gusset) else 8.0
        new_elevon_l = _clamp(wing.elevon_left_deg + delta_e, -4.0, max_e)
        # Keep symmetric by default with occasional slight trim
        new_elevon_r = new_elevon_l if (r.random() > 0.15) else _clamp(
            wing.elevon_right_deg + delta_e + r.gauss(0.0, 0.3), -4.0, max_e
        )

    new_winglet = wing.winglet_angle_deg
    if r.random() < mutation_rate:
        new_winglet = _clamp(wing.winglet_angle_deg + r.gauss(0.0, 5.0), 15.0, 80.0)

    new_has_winglet = (not wing.has_winglet) if (r.random() < 0.15 * mutation_rate) else wing.has_winglet
    if strict_v2:
        probe_wing = ParametricWingSpec(
            wingspan_ratio=new_span,
            dihedral_deg=new_dihedral,
            elevon_left_deg=new_elevon_l,
            elevon_right_deg=new_elevon_r,
            winglet_angle_deg=new_winglet,
            has_winglet=new_has_winglet,
        )
        new_elevon_l = _project_strict_v2_elevon(
            new_elevon_l,
            has_winglet=new_has_winglet,
            allow_4valent_gusset=allow_4valent_gusset,
            wing_spec=probe_wing,
            nose_spec=mutated_nose,
            keel_spec=mutated_keel,
        )
        new_elevon_r = _project_strict_v2_elevon(
            new_elevon_r,
            has_winglet=new_has_winglet,
            allow_4valent_gusset=allow_4valent_gusset,
            wing_spec=probe_wing,
            nose_spec=mutated_nose,
            keel_spec=mutated_keel,
        )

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
        paper_gsm=80.0,
        grain_angle_deg=parent.grain_angle_deg,
    )
    if child == parent:
        if strict_v2 and new_has_winglet and not allow_4valent_gusset:
            delta_d = r.choice([-0.8, 0.8])
            forced_d = _clamp(wing.dihedral_deg + delta_d, 0.0, 8.0)
            if abs(forced_d - wing.dihedral_deg) < 1.0e-9:
                forced_d = _clamp(wing.dihedral_deg - delta_d, 0.0, 8.0)
            forced_e = 0.0
        else:
            step = 2.0 if strict_v2 else 0.8
            delta_e = r.choice([-step, step])
            forced_e = _clamp(wing.elevon_left_deg + delta_e, -4.0, 8.0)
            if strict_v2:
                forced_e = _snap_holdable_elevon(forced_e)
            if abs(forced_e - wing.elevon_left_deg) < 1.0e-9:
                forced_e = _clamp(wing.elevon_left_deg - delta_e, -4.0, 8.0)
                if strict_v2:
                    forced_e = _snap_holdable_elevon(forced_e)
            forced_d = new_dihedral
        child = ParametricOrigamiConfig(
            nose=mutated_nose,
            keel=mutated_keel,
            wing=ParametricWingSpec(
                wingspan_ratio=new_span,
                dihedral_deg=forced_d,
                elevon_left_deg=forced_e,
                elevon_right_deg=forced_e,
                winglet_angle_deg=new_winglet,
                has_winglet=new_has_winglet,
            ),
            paper_gsm=80.0,
            grain_angle_deg=parent.grain_angle_deg,
        )
    return child


def crossover_parametric_config(
    parent_a: ParametricOrigamiConfig,
    parent_b: ParametricOrigamiConfig,
    rng: Optional[random.Random] = None,
    *,
    strict_v2: bool = False,
    allow_4valent_gusset: bool = False,
) -> ParametricOrigamiConfig:
    """Blend/uniform crossover combining nose, keel, and wing traits from two elites."""
    r = rng or random.Random()
    w = r.uniform(0.25, 0.75)

    na, nb = parent_a.nose, parent_b.nose
    x_fold_count = na.fold_count if r.random() < 0.5 else nb.fold_count
    if strict_v2:
        x_fold_count = int(_clamp(x_fold_count, 3.0, 4.0))
    nose = ParametricNoseSpec(
        fold_count=x_fold_count,
        taper_ratio=_clamp(w * na.taper_ratio + (1.0 - w) * nb.taper_ratio, 0.45, 0.85),
        nose_length_ratio=_clamp(w * na.nose_length_ratio + (1.0 - w) * nb.nose_length_ratio, 0.22, 0.42),
        nose_ballast_g=0.0,
        fold_angles_deg=na.fold_angles_deg,
    )

    ka, kb = parent_a.keel, parent_b.keel
    keel = ParametricKeelSpec(
        keel_depth_ratio=_clamp(w * ka.keel_depth_ratio + (1.0 - w) * kb.keel_depth_ratio, 0.06, 0.14),
        has_lock_fold=ka.has_lock_fold,
        lock_fold_angle_deg=ka.lock_fold_angle_deg,
        keel_layers=ka.keel_layers,
        crease_offset_u=_clamp(w * ka.crease_offset_u + (1.0 - w) * kb.crease_offset_u, 0.48, 0.52),
    )

    wa, wb = parent_a.wing, parent_b.wing
    x_has_winglet = wa.has_winglet if r.random() < 0.5 else wb.has_winglet
    max_xe = 12.0 if (strict_v2 and allow_4valent_gusset) else 8.0
    elev_l = _clamp(w * wa.elevon_left_deg + (1.0 - w) * wb.elevon_left_deg, -4.0, max_xe)
    elev_r = _clamp(w * wa.elevon_right_deg + (1.0 - w) * wb.elevon_right_deg, -4.0, max_xe)
    x_span = _clamp(w * wa.wingspan_ratio + (1.0 - w) * wb.wingspan_ratio, 0.55, 0.88)
    x_dih = _clamp(w * wa.dihedral_deg + (1.0 - w) * wb.dihedral_deg, 0.0, 8.0)
    x_wl_ang = _clamp(w * wa.winglet_angle_deg + (1.0 - w) * wb.winglet_angle_deg, 15.0, 80.0)
    if strict_v2:
        x_probe = ParametricWingSpec(
            wingspan_ratio=x_span,
            dihedral_deg=x_dih,
            elevon_left_deg=elev_l,
            elevon_right_deg=elev_r,
            winglet_angle_deg=x_wl_ang,
            has_winglet=x_has_winglet,
        )
        elev_l = _project_strict_v2_elevon(
            elev_l, has_winglet=x_has_winglet, allow_4valent_gusset=allow_4valent_gusset,
            wing_spec=x_probe, nose_spec=nose, keel_spec=keel,
        )
        elev_r = _project_strict_v2_elevon(
            elev_r, has_winglet=x_has_winglet, allow_4valent_gusset=allow_4valent_gusset,
            wing_spec=x_probe, nose_spec=nose, keel_spec=keel,
        )
    wing = ParametricWingSpec(
        wingspan_ratio=_clamp(w * wa.wingspan_ratio + (1.0 - w) * wb.wingspan_ratio, 0.55, 0.88),
        dihedral_deg=_clamp(w * wa.dihedral_deg + (1.0 - w) * wb.dihedral_deg, 0.0, 8.0),
        elevon_left_deg=elev_l,
        elevon_right_deg=elev_r,
        winglet_angle_deg=_clamp(w * wa.winglet_angle_deg + (1.0 - w) * wb.winglet_angle_deg, 15.0, 80.0),
        has_winglet=x_has_winglet,
    )

    return ParametricOrigamiConfig(
        nose=nose,
        keel=keel,
        wing=wing,
        paper_gsm=80.0,
        grain_angle_deg=parent_a.grain_angle_deg if r.random() < 0.5 else parent_b.grain_angle_deg,
    )
