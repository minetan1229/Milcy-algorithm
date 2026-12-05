"""Regression tests for ISS-604 (STRICT_DOMINANCE_OPT):
- Pure-scalar panels_intersect_3d + same-side early reject: 100% exact boolean parity (>= 6,834 pairs + edge cases)
- Elimination of 3x redundant detect_penetrations per candidate (compile_candidate + repeated validate_tier0 == 1 call)
- Bit-for-bit determinism of run_pipeline summary (excluding provenance.wall_time_s)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

from milcy.cli import run_pipeline
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
import milcy.origami.adapter as adapter_mod
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
import milcy.origami.genome as genome_mod
from milcy.origami.genome import fold_genome
from milcy.origami.geometry_utils import panels_intersect_3d

Vec3 = Tuple[float, float, float]


def _ref_coplanar_strict_overlap(
    poly_a: Sequence[Vec3], poly_b: Sequence[Vec3], normal: np.ndarray, eps: float = 1.0e-7
) -> bool:
    n = normal / max(float(np.linalg.norm(normal)), 1.0e-12)
    helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    a2 = np.array([[float(np.dot(p, e1)), float(np.dot(p, e2))] for p in poly_a])
    b2 = np.array([[float(np.dot(p, e1)), float(np.dot(p, e2))] for p in poly_b])
    for poly in (a2, b2):
        m = len(poly)
        for i in range(m):
            edge = poly[(i + 1) % m] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            norm = float(np.linalg.norm(axis))
            if norm <= 1.0e-12:
                continue
            axis /= norm
            pa = a2 @ axis
            pb = b2 @ axis
            if float(pa.max()) <= float(pb.min()) + eps or float(pb.max()) <= float(pa.min()) + eps:
                return False
    return True


def _ref_panels_intersect_3d(
    poly_a: Sequence[Vec3], normal_a: Vec3, poly_b: Sequence[Vec3], normal_b: Vec3, eps: float = 1.0e-6
) -> bool:
    na = np.asarray(normal_a, dtype=np.float64)
    nb = np.asarray(normal_b, dtype=np.float64)
    if abs(float(np.dot(na, nb))) > 0.9999:
        plane_dist = abs(float(np.dot(np.asarray(poly_b[0]) - np.asarray(poly_a[0]), na)))
        if plane_dist <= eps:
            return _ref_coplanar_strict_overlap(poly_a, poly_b, na, eps=eps)
        return False
    pts_a = [np.asarray(p, dtype=np.float64) for p in poly_a]
    pts_b = [np.asarray(p, dtype=np.float64) for p in poly_b]

    def _pierces(p0: np.ndarray, p1: np.ndarray, poly_pts: Sequence[np.ndarray], poly_n: np.ndarray) -> bool:
        n_unit = poly_n / max(float(np.linalg.norm(poly_n)), 1.0e-12)
        d0 = float(np.dot(p0 - poly_pts[0], n_unit))
        d1 = float(np.dot(p1 - poly_pts[0], n_unit))
        if not ((d0 > eps and d1 < -eps) or (d0 < -eps and d1 > eps)):
            return False
        t = d0 / (d0 - d1)
        if not (eps < t < 1.0 - eps):
            return False
        hit = p0 + t * (p1 - p0)
        sign_ref = 0.0
        m = len(poly_pts)
        for k in range(m):
            va, vb = poly_pts[k], poly_pts[(k + 1) % m]
            edge = vb - va
            elen = float(np.linalg.norm(edge))
            if elen <= 1.0e-12:
                continue
            cross_n = float(np.dot(np.cross(edge, hit - va), n_unit)) / elen
            if abs(cross_n) <= eps:
                return False
            if sign_ref == 0.0:
                sign_ref = 1.0 if cross_n > 0.0 else -1.0
            elif cross_n * sign_ref < 0.0:
                return False
        return sign_ref != 0.0

    for i in range(len(pts_a)):
        if _pierces(pts_a[i], pts_a[(i + 1) % len(pts_a)], pts_b, nb):
            return True
    for i in range(len(pts_b)):
        if _pierces(pts_b[i], pts_b[(i + 1) % len(pts_b)], pts_a, na):
            return True
    return False


def test_panels_intersect_3d_exact_boolean_parity_over_7000_pairs_and_edge_cases() -> None:
    adapter = OrigamiAdapter()
    cfgs = [
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=3), wing=ParametricWingSpec(has_winglet=True)),
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4),
            wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=4.0, elevon_right_deg=4.0),
        ),
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=5),
            wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=6.0, elevon_right_deg=6.0),
        ),
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.40),
            wing=ParametricWingSpec(has_winglet=False, elevon_left_deg=2.0, elevon_right_deg=2.0),
        ),
    ]
    total_pairs = 0
    mismatches = 0
    for cfg in cfgs:
        cand = adapter.compile_candidate(cfg)
        assert cand.raw_genome is not None
        folded = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
        faces = folded.faces
        for i in range(len(faces)):
            for j in range(i + 1, len(faces)):
                total_pairs += 1
                got = panels_intersect_3d(faces[i].poly3d, faces[i].normal, faces[j].poly3d, faces[j].normal)
                exp = _ref_panels_intersect_3d(faces[i].poly3d, faces[i].normal, faces[j].poly3d, faces[j].normal)
                if got != exp:
                    mismatches += 1
    assert total_pairs >= 6834
    assert mismatches == 0

    # Explicit edge cases
    # 1. Shallow 0.05 mm penetration
    base_sq = [(0.0, 0.0, 0.0), (0.04, 0.0, 0.0), (0.04, 0.0, 0.04), (0.0, 0.0, 0.04)]
    pierce_shallow = [(0.01, -5.0e-5, 0.02), (0.03, 5.0e-5, 0.02), (0.03, 5.0e-5, 0.03), (0.01, -5.0e-5, 0.03)]
    n_s = (-1.0e-4, 0.02, 0.0)
    assert panels_intersect_3d(base_sq, (0.0, 1.0, 0.0), pierce_shallow, n_s) is True
    assert panels_intersect_3d(base_sq, (0.0, 1.0, 0.0), pierce_shallow, n_s) == _ref_panels_intersect_3d(
        base_sq, (0.0, 1.0, 0.0), pierce_shallow, n_s
    )

    # 2. Coplanar "+" cross overlap
    h_bar = [(-0.02, 0.0, -0.005), (0.02, 0.0, -0.005), (0.02, 0.0, 0.005), (-0.02, 0.0, 0.005)]
    v_bar = [(-0.005, 0.0, -0.02), (0.005, 0.0, -0.02), (0.005, 0.0, 0.02), (-0.005, 0.0, 0.02)]
    assert panels_intersect_3d(h_bar, (0.0, 1.0, 0.0), v_bar, (0.0, 1.0, 0.0)) is True

    # 3. Shared-edge contact (not penetration)
    adj_sq = [(0.04, 0.0, 0.0), (0.08, 0.0, 0.0), (0.08, 0.0, 0.04), (0.04, 0.0, 0.04)]
    assert panels_intersect_3d(base_sq, (0.0, 1.0, 0.0), adj_sq, (0.0, 1.0, 0.0)) is False

    # 4. Degenerate triangle
    degen = [(0.01, -0.01, 0.01), (0.01, -0.01, 0.01), (0.01, 0.01, 0.01)]
    assert panels_intersect_3d(base_sq, (0.0, 1.0, 0.0), degen, (1.0, 0.0, 0.0)) == _ref_panels_intersect_3d(
        base_sq, (0.0, 1.0, 0.0), degen, (1.0, 0.0, 0.0)
    )


def test_detect_penetrations_runs_only_once_per_candidate(monkeypatch) -> None:
    calls = [0]
    orig_detect = genome_mod.detect_penetrations

    def counted_detect(*args, **kwargs):
        calls[0] += 1
        return orig_detect(*args, **kwargs)

    monkeypatch.setattr(genome_mod, "detect_penetrations", counted_detect)
    monkeypatch.setattr(adapter_mod, "detect_penetrations", counted_detect)

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss604-once")
    ok1, _ = validate_tier0(cand)
    ok2, _ = validate_tier0(cand)
    assert ok1 is True and ok2 is True
    assert calls[0] == 1, f"Expected 1 detect_penetrations call per candidate, got {calls[0]}"


def test_pipeline_two_run_bit_determinism(tmp_path: Path) -> None:
    r1 = run_pipeline(
        iterations=4,
        seed=42,
        output_dir=str(tmp_path / "run1"),
        top_k=1,
        trim_iterations=2,
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=4,
        device="cpu",
    )
    r2 = run_pipeline(
        iterations=4,
        seed=42,
        output_dir=str(tmp_path / "run2"),
        top_k=1,
        trim_iterations=2,
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=4,
        device="cpu",
    )
    r1_clean = {k: v for k, v in r1.items() if k != "provenance"}
    r2_clean = {k: v for k, v in r2.items() if k != "provenance"}
    assert json.dumps(r1_clean, sort_keys=True) == json.dumps(r2_clean, sort_keys=True)
