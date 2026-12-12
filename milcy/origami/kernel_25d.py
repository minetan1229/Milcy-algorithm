"""Sequential 2.5D Origami Folding Kernel (Correct-by-Construction).

Implements the 2.5D layer-stack state machine with half-space polygon clipping,
rigid reflection transforms, and exact inverse affine mapping to flat A4 UV sheet space.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M
from milcy.origami.layout import compute_origami_layout_params

Vec2 = Tuple[float, float]
Mat3 = Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]


def _matmul3(a: Mat3, b: Mat3) -> Mat3:
    """Multiply two 3x3 matrices."""
    res = [[0.0] * 3 for _ in range(3)]
    for r in range(3):
        for c in range(3):
            res[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]
    return (
        (res[0][0], res[0][1], res[0][2]),
        (res[1][0], res[1][1], res[1][2]),
        (res[2][0], res[2][1], res[2][2]),
    )


def _matvec3(m: Mat3, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Multiply a 3x3 matrix by a 3D homogeneous vector."""
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


matvec3 = _matvec3


def identity3() -> Mat3:
    """Return 3x3 identity matrix."""
    return (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )


def make_reflection_matrix(
    p0: Vec2,
    d: Vec2,
    sheet_width_m: float = SHEET_WIDTH_M,
    sheet_length_m: float = SHEET_LENGTH_M,
) -> Mat3:
    """Create 3x3 homogeneous matrix for isometric 2D reflection in physical sheet metric.

    Maps normalized UV coordinates (u, v) to physical metres (W*u, L*v), applies
    an exact Euclidean reflection across the crease line, and conjugates back
    into UV coordinates: R_uv = S^{-1} R_phys S. This preserves all physical
    edge lengths, angles, and involution (R_uv^2 = I) on non-square sheets (e.g. A4).
    """
    w = float(sheet_width_m)
    h = float(sheet_length_m)
    if w <= 1e-12 or h <= 1e-12:
        return identity3()
    px, py = p0[0] * w, p0[1] * h
    dx_m, dy_m = d[0] * w, d[1] * h
    norm = math.hypot(dx_m, dy_m)
    if norm < 1e-12:
        return identity3()
    dx, dy = dx_m / norm, dy_m / norm
    # Unit normal vector in physical metric
    nx, ny = -dy, dx
    dot_p0_n = px * nx + py * ny

    r_phys: Mat3 = (
        (1.0 - 2.0 * nx * nx, -2.0 * nx * ny, 2.0 * nx * dot_p0_n),
        (-2.0 * nx * ny, 1.0 - 2.0 * ny * ny, 2.0 * ny * dot_p0_n),
        (0.0, 0.0, 1.0),
    )
    scale: Mat3 = (
        (w, 0.0, 0.0),
        (0.0, h, 0.0),
        (0.0, 0.0, 1.0),
    )
    scale_inv: Mat3 = (
        (1.0 / w, 0.0, 0.0),
        (0.0, 1.0 / h, 0.0),
        (0.0, 0.0, 1.0),
    )
    return _matmul3(scale_inv, _matmul3(r_phys, scale))


@dataclass
class FoldedPolygon2D:
    """A 2D polygon piece on the current working plane."""

    fid: int
    vertices: List[Vec2]
    z_index: int
    face_up: bool
    # Inverse affine mapping from current working plane (x, y) to original A4 UV (u, v)
    uv_affine_inv: Mat3 = field(default_factory=identity3)
    group: str = "sheet"

    @property
    def area(self) -> float:
        """Signed / absolute polygon area using shoelace formula."""
        n = len(self.vertices)
        if n < 3:
            return 0.0
        acc = 0.0
        for i in range(n):
            j = (i + 1) % n
            acc += self.vertices[i][0] * self.vertices[j][1] - self.vertices[j][0] * self.vertices[i][1]
        return 0.5 * abs(acc)

    def to_uv(self, p: Vec2) -> Vec2:
        """Map a working plane point to original flat A4 sheet UV space."""
        hom = (p[0], p[1], 1.0)
        u, v, _ = _matvec3(self.uv_affine_inv, hom)
        return (u, v)


@dataclass(frozen=True)
class MacroFoldStep:
    """High-level folding action representing a single human cognitive step."""

    step_index: int
    name: str
    fold_type: str  # 'axis_symmetric' or 'bilateral_symmetric'
    line_p0: Vec2
    line_p1: Vec2
    angle_deg: float
    mountain: bool
    group_target: Optional[str] = None
    desc: str = ""


class Sequential2DOrigamiKernel:
    """2.5D layer-stack state machine simulating sequential flat and structural folds."""

    def __init__(
        self,
        sheet_width_m: float = SHEET_WIDTH_M,
        sheet_length_m: float = SHEET_LENGTH_M,
    ) -> None:
        self.sheet_width_m = float(sheet_width_m)
        self.sheet_length_m = float(sheet_length_m)
        # Initial sheet in normalized UV [0, 1] x [0, 1]
        # Nose at v=1.0, trailing edge at v=0.0
        init_poly = FoldedPolygon2D(
            fid=0,
            vertices=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            z_index=0,
            face_up=True,
            uv_affine_inv=identity3(),
            group="body",
        )
        self.polygons: List[FoldedPolygon2D] = [init_poly]
        self.next_fid = 1
        self.history: List[Dict[str, Any]] = []

    def clip_polygon(
        self, poly: FoldedPolygon2D, p0: Vec2, direction: Vec2
    ) -> Tuple[Optional[List[Vec2]], Optional[List[Vec2]], Optional[Tuple[Vec2, Vec2]]]:
        """Split a polygon by line (p0, direction) using Sutherland-Hodgman clipping.

        Returns:
            (stay_verts, move_verts, cut_segment)
            stay_verts: Vertices on fixed side ((p - p0) . n <= 0)
            move_verts: Vertices on moving side ((p - p0) . n > 0)
            cut_segment: Segment (c0, c1) along the fold line if sliced
        """
        pts = poly.vertices
        n_pts = len(pts)
        if n_pts < 3:
            return None, None, None

        norm = math.hypot(direction[0], direction[1])
        if norm < 1e-12:
            return pts, None, None
        nx, ny = -direction[1] / norm, direction[0] / norm

        def dist(p: Vec2) -> float:
            return (p[0] - p0[0]) * nx + (p[1] - p0[1]) * ny

        dists = [dist(p) for p in pts]
        eps = 1e-9

        all_stay = all(d <= eps for d in dists)
        all_move = all(d >= -eps for d in dists)

        if all_stay:
            return list(pts), None, None
        if all_move:
            return None, list(pts), None

        stay_pts: List[Vec2] = []
        move_pts: List[Vec2] = []
        cut_pts: List[Vec2] = []

        for i in range(n_pts):
            curr_p = pts[i]
            next_p = pts[(i + 1) % n_pts]
            d_curr = dists[i]
            d_next = dists[(i + 1) % n_pts]

            if d_curr <= eps:
                stay_pts.append(curr_p)
            if d_curr >= -eps:
                move_pts.append(curr_p)
            if abs(d_curr) <= eps:
                if not any(math.hypot(curr_p[0] - cp[0], curr_p[1] - cp[1]) <= 1e-9 for cp in cut_pts):
                    cut_pts.append(curr_p)

            # Check edge intersection
            if (d_curr < -eps and d_next > eps) or (d_curr > eps and d_next < -eps):
                t = d_curr / (d_curr - d_next)
                ix = curr_p[0] + t * (next_p[0] - curr_p[0])
                iy = curr_p[1] + t * (next_p[1] - curr_p[1])
                inter = (ix, iy)
                stay_pts.append(inter)
                move_pts.append(inter)
                cut_pts.append(inter)

        cut_seg = (cut_pts[0], cut_pts[1]) if len(cut_pts) >= 2 else None
        return (stay_pts if len(stay_pts) >= 3 else None,
                move_pts if len(move_pts) >= 3 else None,
                cut_seg)

    def execute_fold(
        self,
        p0: Vec2,
        direction: Vec2,
        mountain: bool = True,
        group_filter: Optional[str] = None,
        target_group: Optional[str] = None,
    ) -> List[Tuple[Vec2, Vec2]]:
        """Execute a fold operation on working polygons.

        Returns list of UV crease lines produced by this fold.
        """
        refl = make_reflection_matrix(p0, direction, self.sheet_width_m, self.sheet_length_m)
        new_polygons: List[FoldedPolygon2D] = []
        uv_creases: List[Tuple[Vec2, Vec2]] = []

        max_z = max(p.z_index for p in self.polygons) if self.polygons else 0
        min_z = min(p.z_index for p in self.polygons) if self.polygons else 0
        moved_entries: List[Tuple[int, List[Vec2], bool, Mat3, str]] = []

        for poly in self.polygons:
            if group_filter is not None and poly.group != group_filter:
                new_polygons.append(poly)
                continue

            stay_v, move_v, cut_seg = self.clip_polygon(poly, p0, direction)

            if cut_seg is not None:
                # Map cut segment to original A4 UV space
                uv0 = poly.to_uv(cut_seg[0])
                uv1 = poly.to_uv(cut_seg[1])
                uv_creases.append((uv0, uv1))

            if stay_v is not None:
                new_polygons.append(
                    FoldedPolygon2D(
                        fid=self.next_fid,
                        vertices=stay_v,
                        z_index=poly.z_index,
                        face_up=poly.face_up,
                        uv_affine_inv=poly.uv_affine_inv,
                        group=poly.group,
                    )
                )
                self.next_fid += 1

            if move_v is not None:
                # Reflect moving vertices across line
                reflected_verts: List[Vec2] = []
                for v in move_v:
                    rx, ry, _ = _matvec3(refl, (v[0], v[1], 1.0))
                    reflected_verts.append((rx, ry))

                # Reverse vertex winding after reflection to maintain consistent orientation
                reflected_verts.reverse()

                # Update inverse affine transform
                new_affine = _matmul3(poly.uv_affine_inv, refl)
                grp = target_group or poly.group

                moved_entries.append((poly.z_index, reflected_verts, not poly.face_up, new_affine, grp))

        # +z points toward the printed front face: valley folds (mountain=False) fold up onto +z,
        # while mountain folds (mountain=True) fold down behind onto -z.
        moved_entries.sort(key=lambda item: item[0] if mountain else -item[0])
        for rank, (_, verts, face_up, affine, grp) in enumerate(moved_entries):
            new_z = (min_z - 1 - rank) if mountain else (max_z + 1 + rank)
            new_polygons.append(
                FoldedPolygon2D(
                    fid=self.next_fid,
                    vertices=verts,
                    z_index=new_z,
                    face_up=face_up,
                    uv_affine_inv=affine,
                    group=grp,
                )
            )
            self.next_fid += 1

        self.polygons = new_polygons
        return uv_creases


def compile_macro_origami(
    config: Any,
) -> Tuple[List[MacroFoldStep], List[Any]]:
    """Compile parametric configuration into MacroFoldSteps and identical 3D FoldSteps.

    Uses ``compute_origami_layout_params`` and ``ParametricOrigamiCompiler.compile_steps``
    as the Single Source of Truth so human-printable folding instructions and 3D physics
    meshes share exact crease coordinates, angles, and fold counts (3..6).
    """
    from milcy.origami.compiler import ParametricOrigamiCompiler

    p = compute_origami_layout_params(config)
    elevon = 0.5 * (p.elevon_left + p.elevon_right)

    # 1. Build High-Level Human Cognitive MacroFoldSteps matching exact compiler coordinates
    macro_steps: List[MacroFoldStep] = [
        MacroFoldStep(
            step_index=1,
            name="centerline_crease",
            fold_type="axis_symmetric",
            line_p0=(p.keel_offset_u, 0.0),
            line_p1=(p.keel_offset_u, 1.0),
            angle_deg=180.0,
            mountain=False,
            desc="センターラインの谷折り（中央の折り目付け）",
        ),
        MacroFoldStep(
            step_index=2,
            name="nose_corner_folds",
            fold_type="bilateral_symmetric",
            line_p0=p.crease_l[0],
            line_p1=p.crease_l[1],
            angle_deg=180.0,
            mountain=False,
            desc="機首斜め三角折り（左右対称に中央へ手前折り）",
        ),
        MacroFoldStep(
            step_index=3,
            name="nose_collar_folds",
            fold_type="bilateral_symmetric",
            line_p0=p.collar_l[0],
            line_p1=p.collar_l[1],
            angle_deg=180.0,
            mountain=False,
            desc="機首サイド襟折り（二重ロック折り）",
        ),
    ]

    if p.fold_count >= 4:
        nl_u_l = max(0.0, min(p.keel_offset_u - 0.01, p.collar_l[0][0] + ((p.tip_v - p.collar_l[0][1]) / (p.collar_l[1][1] - p.collar_l[0][1])) * (p.collar_l[1][0] - p.collar_l[0][0])))
        nl_u_r = min(1.0, max(p.keel_offset_u + 0.01, p.collar_r[0][0] + ((p.tip_v - p.collar_r[0][1]) / (p.collar_r[1][1] - p.collar_r[0][1])) * (p.collar_r[1][0] - p.collar_r[0][0])))
        macro_steps.append(
            MacroFoldStep(
                step_index=len(macro_steps) + 1,
                name="nose_lock_fold",
                fold_type="axis_symmetric",
                line_p0=(nl_u_l, p.tip_v),
                line_p1=(nl_u_r, p.tip_v),
                angle_deg=180.0,
                mountain=False,
                desc="先端ロック折り（機首先端をキール内側へ谷折りし剛性向上と先端保護）",
            )
        )


    macro_steps.append(
        MacroFoldStep(
            step_index=len(macro_steps) + 1,
            name="body_keel_fold",
            fold_type="axis_symmetric",
            line_p0=(p.keel_offset_u, 0.0),
            line_p1=(p.keel_offset_u, 1.0),
            angle_deg=p.body_angle,
            mountain=False,
            desc=f"胴体キール折り（①の線で半分に谷折りし機首を内側に挟む、キール角 {p.keel_beta:.1f}°）",
        )
    )

    macro_steps.append(
        MacroFoldStep(
            step_index=len(macro_steps) + 1,
            name="wing_folds",
            fold_type="bilateral_symmetric",
            line_p0=(p.wing_u, 0.0),
            line_p1=(p.wing_l_nose, 1.0),
            angle_deg=p.wing_angle,
            mountain=True,
            desc="主翼の折り下げ（持ち手キールを残して外側へ水平折り）",
        )
    )

    if p.has_winglet and p.winglet_v_top >= (p.elevon_v + 0.06):
        macro_steps.append(
            MacroFoldStep(
                step_index=len(macro_steps) + 1,
                name="winglet_folds",
                fold_type="bilateral_symmetric",
                line_p0=(p.winglet_u, 0.0),
                line_p1=(p.winglet_u, p.winglet_v_top),
                angle_deg=p.winglet_angle,
                mountain=True,
                desc=f"翼端ウィングレット（両端を斜め上 {p.winglet_angle:.1f}° に上向き立ち上げ・印刷面は山折り）",
            )
        )

    if max(abs(p.elevon_left), abs(p.elevon_right)) > 1.0e-3:
        if abs(p.elevon_left - p.elevon_right) > 0.25:
            el_desc = (
                f"後縁斜めリフレックス折り（無切断・左 {p.elevon_left:+.1f}° / 右 {p.elevon_right:+.1f}° 非対称トリム）"
            )
        else:
            el_desc = f"後縁斜めリフレックス折り（無切断・主翼後縁を斜め折り線で {elevon:.1f}° 反らせる）"
        macro_steps.append(
            MacroFoldStep(
                step_index=len(macro_steps) + 1,
                name="elevon_reflex_trim",
                fold_type="bilateral_symmetric",
                line_p0=p.elevon_l_crease[0],
                line_p1=p.elevon_l_crease[1],
                angle_deg=abs(elevon),
                mountain=(elevon >= 0.0),
                desc=el_desc,
            )
        )


    # Exact Single Source of Truth: compile 3D fold steps so fc=5,6 macros share exact geometry & fold order
    fold_steps = ParametricOrigamiCompiler().compile_steps(config)
    step_by_label = {str(s.label): s for s in fold_steps}

    if p.fold_count >= 5:
        rf_step = step_by_label.get("nose_reinforce_l")
        if rf_step is not None:
            rf_p0, rf_p1 = rf_step.crease_line
        else:
            m_col = make_reflection_matrix(
                p.collar_l[0],
                (p.collar_l[1][0] - p.collar_l[0][0], p.collar_l[1][1] - p.collar_l[0][1]),
                SHEET_WIDTH_M,
                SHEET_LENGTH_M,
            )
            rf_p0 = _matvec3(m_col, (0.46, p.tip_v2, 1.0))[:2]
            rf_p1 = _matvec3(m_col, (0.49, p.tip_v2, 1.0))[:2]
        macro_steps.append(
            MacroFoldStep(
                step_index=len(macro_steps) + 1,
                name="nose_reinforce_fold",
                fold_type="bilateral_symmetric",
                line_p0=(max(0.0, min(1.0, rf_p0[0])), max(0.0, min(1.0, rf_p0[1]))),
                line_p1=(max(0.0, min(1.0, rf_p1[0])), max(0.0, min(1.0, rf_p1[1]))),
                angle_deg=180.0,
                mountain=True,
                desc="機首内側襟補強折り（5段目・内側フラップの前方折り返し）",
            )
        )

    if p.fold_count >= 6:
        tk_step = step_by_label.get("nose_tuck_l")
        if tk_step is not None:
            tk_p0, tk_p1 = tk_step.crease_line
        else:
            m_crn = make_reflection_matrix(
                p.crease_l[0],
                (p.crease_l[1][0] - p.crease_l[0][0], p.crease_l[1][1] - p.crease_l[0][1]),
                SHEET_WIDTH_M,
                SHEET_LENGTH_M,
            )
            tk_p0 = _matvec3(m_crn, (0.46, p.tip_v3, 1.0))[:2]
            tk_p1 = _matvec3(m_crn, (0.49, p.tip_v3, 1.0))[:2]
        macro_steps.append(
            MacroFoldStep(
                step_index=len(macro_steps) + 1,
                name="nose_tuck_fold",
                fold_type="bilateral_symmetric",
                line_p0=(max(0.0, min(1.0, tk_p0[0])), max(0.0, min(1.0, tk_p0[1]))),
                line_p1=(max(0.0, min(1.0, tk_p1[0])), max(0.0, min(1.0, tk_p1[1]))),
                angle_deg=180.0,
                mountain=True,
                desc="機首内側タック折り（6段目・最大前方質量集中）",
            )
        )

    if p.elevon_gusset_l_crease is not None or p.elevon_gusset_r_crease is not None:
        has_l = p.elevon_gusset_l_crease is not None
        has_r = p.elevon_gusset_r_crease is not None
        has_both = has_l and has_r
        g_crease = p.elevon_gusset_l_crease if has_l else p.elevon_gusset_r_crease
        g_angle = p.elevon_gusset_l_angle_deg if has_l else p.elevon_gusset_r_angle_deg
        g_up = p.elevon_gusset_l_up if has_l else p.elevon_gusset_r_up
        assert g_crease is not None
        l_loc = "翼端側" if p.elevon_left >= 0.0 else "キール側"
        r_loc = "翼端側" if p.elevon_right >= 0.0 else "キール側"
        if has_both and (
            abs(p.elevon_gusset_l_angle_deg - p.elevon_gusset_r_angle_deg) > 0.25
            or p.elevon_gusset_l_up != p.elevon_gusset_r_up
            or l_loc != r_loc
        ):
            l_mv = "山" if p.elevon_gusset_l_up else "谷"
            r_mv = "山" if p.elevon_gusset_r_up else "谷"
            g_desc = (
                f"後縁ガセット折り（無切断 4-valent 頂点閉包・非対称: "
                f"左{l_loc} {p.elevon_gusset_l_angle_deg:.1f}°[{l_mv}] / 右{r_loc} {p.elevon_gusset_r_angle_deg:.1f}°[{r_mv}]）"
            )
            g_ftype = "asymmetric"
        else:
            side_loc = l_loc if has_l else r_loc
            g_desc = (
                f"ウィングレット後端ガセット折り（無切断 4-valent 頂点閉包・{g_angle:.1f}°）"
                if side_loc == "翼端側"
                else f"後縁キール側ガセット折り（無切断 4-valent 頂点閉包・{g_angle:.1f}°）"
            )
            g_ftype = "bilateral_symmetric" if has_both else "asymmetric"
        macro_steps.append(
            MacroFoldStep(
                step_index=len(macro_steps) + 1,
                name="elevon_gusset_fold",
                fold_type=g_ftype,
                line_p0=g_crease[0],
                line_p1=g_crease[1],
                angle_deg=g_angle,
                mountain=g_up,
                desc=g_desc,
            )
        )

    # Align macro order with 3D compiler: place fc=5,6 (nose_reinforce, nose_tuck) before wing_folds
    fc56 = [m for m in macro_steps if m.name in ("nose_reinforce_fold", "nose_tuck_fold")]
    if fc56:
        rest = [m for m in macro_steps if m.name not in ("nose_reinforce_fold", "nose_tuck_fold")]
        w_idx = next((i for i, m in enumerate(rest) if m.name == "wing_folds"), len(rest))
        from dataclasses import replace as _replace
        macro_steps = [_replace(m, step_index=i) for i, m in enumerate(rest[:w_idx] + fc56 + rest[w_idx:], start=1)]

    return macro_steps, fold_steps
