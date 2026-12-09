"""Audit Cluster 03 regression tests: Origami speedup/fail-closed/fold-order & CFD parser/calibration."""

from __future__ import annotations

import math
import random
from typing import Optional, Sequence, Tuple


from milcy.origami.domain import (
    Vec3,
    _add3,
    _clip_segment_to_poly_edges_3d,
    _dot3,
    _len3,
    _scale3,
    _sub3,
)


def _ref_clip_segment_to_poly_edges_3d(
    p0: Vec3, p1: Vec3, poly: Sequence[Vec3]
) -> Optional[Tuple[Vec3, Vec3]]:
    """Reference implementation matching pre-optimization _clip_segment_to_poly_edges_3d."""
    seg = _sub3(p1, p0)
    seg_len = _len3(seg)
    if not math.isfinite(seg_len) or seg_len <= 1.0e-6 or len(poly) < 2:
        return None
    u = _scale3(seg, 1.0 / seg_len)
    best: Optional[Tuple[Vec3, Vec3]] = None
    best_len = 1.0e-6
    n = len(poly)
    for i in range(n):
        e0, e1 = poly[i], poly[(i + 1) % n]
        ed = _sub3(e1, e0)
        el = _len3(ed)
        if not math.isfinite(el) or el <= 1.0e-6:
            continue
        eu = _scale3(ed, 1.0 / el)
        if abs(_dot3(u, eu)) < 0.9999:
            continue
        rel0 = _sub3(e0, p0)
        t0 = _dot3(rel0, u)
        perp0 = _sub3(rel0, _scale3(u, t0))
        rel1 = _sub3(e1, p0)
        t1_chk = _dot3(rel1, u)
        perp1 = _sub3(rel1, _scale3(u, t1_chk))
        if _len3(perp0) > 1.0e-4 or _len3(perp1) > 1.0e-4:
            continue
        lo = max(0.0, min(t0, t1_chk))
        hi = min(seg_len, max(t0, t1_chk))
        if hi - lo > best_len:
            best_len = hi - lo
            best = (_add3(p0, _scale3(u, lo)), _add3(p0, _scale3(u, hi)))
    return best


def test_t07_clip_segment_equivalence_and_boundaries() -> None:
    """T-07: Inlined _clip_segment_to_poly_edges_3d matches reference and guards NaN/Inf/zero edges."""
    rng = random.Random(2026)
    max_err = 0.0
    hits = 0
    for _ in range(300):
        cx, cy, cz = rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)
        poly = [
            (cx, cy, cz),
            (cx + 0.1, cy, cz),
            (cx + 0.1, cy + 0.08, cz),
            (cx, cy + 0.08, cz),
        ]
        if rng.random() < 0.5:
            p0 = (cx - 0.02, cy, cz)
            p1 = (cx + 0.12, cy, cz)
        else:
            p0 = (cx + rng.uniform(-0.05, 0.05), cy + 0.01, cz)
            p1 = (cx + 0.05, cy + 0.06, cz)
        ref = _ref_clip_segment_to_poly_edges_3d(p0, p1, poly)
        got = _clip_segment_to_poly_edges_3d(p0, p1, poly)
        assert (ref is None) == (got is None)
        if ref is not None and got is not None:
            hits += 1
            for a, b in zip(ref, got):
                for va, vb in zip(a, b):
                    max_err = max(max_err, abs(va - vb))
    assert hits > 50
    assert max_err <= 1.0e-15

    # Zero-length edge and non-finite (NaN / Inf) boundary guards
    poly_std = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
    assert _clip_segment_to_poly_edges_3d((float("nan"), 0.0, 0.0), (1.0, 0.0, 0.0), poly_std) is None
    assert _clip_segment_to_poly_edges_3d((float("inf"), 0.0, 0.0), (1.0, 0.0, 0.0), poly_std) is None
    assert _clip_segment_to_poly_edges_3d(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        [(0.0, 0.0, 0.0), (float("nan"), 0.0, 0.0), (1.0, 0.0, 0.0), (float("nan"), 1.0, 0.0)],
    ) is None
    assert _clip_segment_to_poly_edges_3d(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
    ) == ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))


def test_t08a_clamp_rejects_non_finite_and_preserves_finite_clamping() -> None:
    """T-08a: _clamp in layout.py and compiler.py rejects NaN/Inf while keeping finite clamping."""
    import pytest
    from milcy.origami.compiler import _clamp as compiler_clamp
    from milcy.origami.layout import _clamp as layout_clamp

    for fn in (layout_clamp, compiler_clamp):
        assert fn(-5.0, 0.0, 1.0) == 0.0
        assert fn(5.0, 0.0, 1.0) == 1.0
        assert fn(0.5, 0.0, 1.0) == 0.5
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                fn(bad, 0.0, 1.0)


def test_t08a_replay_exception_fails_closed(monkeypatch) -> None:
    """T-08a: Exceptions in 2.5D replay fail closed (flat_foldable_ok=False) with reason."""
    import milcy.origami.kernel_25d as k25d
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.compiler import ParametricOrigamiCompiler, validate_crease_pattern_physics

    steps = ParametricOrigamiCompiler().compile_steps(ParametricOrigamiConfig())

    def _boom(*args, **kwargs):
        raise RuntimeError("injected 2.5D replay error")

    monkeypatch.setattr(k25d.Sequential2DOrigamiKernel, "clip_polygon", _boom)
    res = validate_crease_pattern_physics(steps, paper_gsm=80.0, nose_fold_count=4)
    assert res.flat_foldable_ok is False
    assert any("2.5D" in r or "replay" in r.lower() for r in res.reasons)
