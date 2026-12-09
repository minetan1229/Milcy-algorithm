"""Minimal 6-DoF RK4 flight integrator driven by VLM polars (passive in translation and principal-axis damping over the physical A4 envelope; coupled lateral-directional terms at synthetic lower-clipped damping bounds are not globally sign-definite).

Features:
  - Singularity-free unit-quaternion attitude integration (zero gimbal lock at +-90 deg loops)
  - Full 3x3 symmetric inertia tensor Euler equations (including products of inertia Ixy, Ixz, Iyz)
  - Strictly orthogonal 3D wind-axis force triad (Lift, Drag, Side force orthogonal to relative wind)
  - Polhamus leading-edge vortex pitch-moment coupling & unsteady downwash-lag pitch damping
  - Airspeed-dependent Dryden turbulence shaping filter with spanwise roll-rate gust disturbance

Supports both single-trajectory ``simulate(...)`` and vectorized / GPU-accelerated
``simulate_batch(...)`` on NumPy (CPU) or CuPy (CUDA GPU) via ``milcy.aero.backend``.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from milcy.aero.aero_model import evaluate_attached_aero
from milcy.aero.backend import ComputeBackend, resolve_backend
from milcy.aero.vlm import VLMPolar


@dataclass(frozen=True)
class FlightState:
    """Compact 6-DoF rigid-body state (world frame: +X forward, +Y up, +Z right)."""

    pos: np.ndarray
    vel: np.ndarray
    euler: np.ndarray
    omega: np.ndarray


@dataclass(frozen=True)
class FlightSummary:
    """Deterministic trajectory summary from lightweight 6-DoF integration."""

    flight_time_s: float
    distance_m: float
    max_altitude_m: float
    max_ld_ratio: float
    steady_glide_fraction: float
    stability: float
    max_abs_roll_deg: float
    ground_skim_fraction: float
    landed: bool
    crashed: bool
    diverged: bool
    status: str


def _rotation_body_to_world(phi: float, theta: float, psi: float) -> np.ndarray:
    cphi, sphi = math.cos(phi), math.sin(phi)
    cth, sth = math.cos(theta), math.sin(theta)
    cpsi, spsi = math.cos(psi), math.sin(psi)

    r_yaw = np.array([[cpsi, 0.0, spsi], [0.0, 1.0, 0.0], [-spsi, 0.0, cpsi]], dtype=float)
    r_pitch = np.array([[cth, -sth, 0.0], [sth, cth, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    r_roll = np.array([[1.0, 0.0, 0.0], [0.0, cphi, -sphi], [0.0, sphi, cphi]], dtype=float)
    return r_yaw @ r_pitch @ r_roll


def _quat_mul_scalar(
    q1: Tuple[float, float, float, float],
    q2: Tuple[float, float, float, float],
) -> Tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _quat_from_euler(phi: float, theta: float, psi: float) -> Tuple[float, float, float, float]:
    """Unit quaternion (w, x, y, z) matching R = R_y(psi) @ R_z(theta) @ R_x(phi)."""
    qy = (math.cos(0.5 * psi), 0.0, math.sin(0.5 * psi), 0.0)
    qz = (math.cos(0.5 * theta), 0.0, 0.0, math.sin(0.5 * theta))
    qx = (math.cos(0.5 * phi), math.sin(0.5 * phi), 0.0, 0.0)
    q = _quat_mul_scalar(_quat_mul_scalar(qy, qz), qx)
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < 1.0e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def euler_rates_from_body_omega(
    phi: float, theta: float, p: float, q: float, r: float
) -> Tuple[float, float, float]:
    """Exact Euler angle rates (dphi, dtheta, dpsi) for R = R_y(psi) @ R_z(theta) @ R_x(phi)."""
    cphi, sphi = math.cos(phi), math.sin(phi)
    cth = math.cos(theta)
    cth_safe = math.copysign(max(abs(cth), 0.05), cth if cth != 0.0 else 1.0)
    tan_th = math.sin(theta) / cth_safe

    dtheta = sphi * q + cphi * r
    dpsi = (cphi * q - sphi * r) / cth_safe
    dphi = p - tan_th * (cphi * q - sphi * r)
    return dphi, dtheta, dpsi


def _safe_symmetric_inertia_inv(
    ixx: float, iyy: float, izz: float, ixy: float, ixz: float, iyz: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return strictly positive-definite 3x3 inertia matrix I and its inverse I^{-1}."""
    mat = np.array(
        [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
        dtype=np.float64,
    )
    # Guarantee positive-definiteness if extreme/malformed off-diagonals are passed
    eigvals = np.linalg.eigvalsh(mat)
    if float(np.min(eigvals)) <= 1.0e-9:
        # Attenuate off-diagonals while preserving diagonal inertia
        scale = 0.5
        while scale > 1.0e-3:
            trial = np.array(
                [[ixx, ixy * scale, ixz * scale], [ixy * scale, iyy, iyz * scale], [ixz * scale, iyz * scale, izz]],
                dtype=np.float64,
            )
            if float(np.min(np.linalg.eigvalsh(trial))) > 1.0e-9:
                mat = trial
                break
            scale *= 0.5
        else:
            mat = np.diag([ixx, iyy, izz]).astype(np.float64)
    return mat, np.linalg.inv(mat)




def quaternion_from_euler(phi: float, theta: float, psi: float) -> Tuple[float, float, float, float]:
    """Convert Euler angles (phi, theta, psi) to unit quaternion (qw, qx, qy, qz) for R = R_y(psi) @ R_z(theta) @ R_x(phi)."""
    return _quat_from_euler(phi, theta, psi)


def rotation_matrix_from_quaternion(q: Tuple[float, float, float, float]) -> np.ndarray:
    """Convert unit quaternion (qw, qx, qy, qz) to 3x3 body-to-world rotation matrix R."""
    qw, qx, qy, qz = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n > 1.0e-12:
        qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=float,
    )


def quaternion_rates_from_body_omega(
    quat: Sequence[float], p: float, q: float, r: float
) -> Tuple[float, float, float, float]:
    """Exact singularity-free quaternion derivative dq/dt = 0.5 * q (*) (0, p, q, r)."""
    qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    dqw = 0.5 * (-qx * p - qy * q - qz * r)
    dqx = 0.5 * (qw * p + qy * r - qz * q)
    dqy = 0.5 * (qw * q - qx * r + qz * p)
    dqz = 0.5 * (qw * r + qx * q - qy * p)
    return dqw, dqx, dqy, dqz


def _compute_n_sub_vectorized(xp: Any, lam_dt: Any) -> Any:
    """Compute RK4 sub-step counts matching CPU scalar path without NaN/inf int64 casts."""
    finite_mid = xp.where(xp.isfinite(lam_dt), xp.minimum(xp.maximum(lam_dt, 0.0), 192.0), 3.0)
    n_mid = xp.minimum(128, xp.maximum(2, xp.ceil(finite_mid / 1.5).astype(xp.int64)))
    return xp.where(
        lam_dt <= 1.5,
        1,
        xp.where(lam_dt >= 192.0, 128, xp.where(xp.isnan(lam_dt), 2, n_mid)),
    )



_C99_6DOF_SOURCE = r"""
#include <math.h>
#include <stddef.h>

static const double MILCY_PI = 3.14159265358979323846;

typedef struct {
    double inv_m, s_ref, c_ref, b_ref;
    double cl0, cl_a, cd0, ind_k, cm0, cm_a;
    double cl_cap, neg_cl_cap, cl_pl_2, a_st, inv_st;
    int cl_mx_nan;
    double pkv, x_ac_pcm, cm_pl_c;
    double ref_v, cd0_e;
    double cl_p, cm_q, cm_ad, cn_r;
    double cl_b, cn_b, cy_b, cl_r0, cn_y0;
    double half_rho_s, half_b, half_c, rho, g;
    double im00, im01, im02, im10, im11, im12, im20, im21, im22;
    double ii00, ii01, ii02, ii10, ii11, ii12, ii20, ii21, ii22;
} AeroParams;

static inline void eval_deriv(
    const AeroParams *ap,
    double svx, double svy, double svz,
    double sqw, double sqx, double sqy, double sqz,
    double sp, double sq, double sr,
    double wx, double wy, double wz, double rg,
    double *out_k, double *out_ld, double *out_alpha, double *out_vx
) {
    double qn = sqrt(sqw * sqw + sqx * sqx + sqy * sqy + sqz * sqz);
    double inv_qn = 1.0 / (qn < 1.0e-12 ? 1.0e-12 : qn);
    double nw = sqw * inv_qn, nx = sqx * inv_qn, ny = sqy * inv_qn, nz = sqz * inv_qn;

    double r00 = 1.0 - 2.0 * (ny * ny + nz * nz);
    double r01 = 2.0 * (nx * ny - nw * nz);
    double r02 = 2.0 * (nx * nz + nw * ny);
    double r10 = 2.0 * (nx * ny + nw * nz);
    double r11 = 1.0 - 2.0 * (nx * nx + nz * nz);
    double r12 = 2.0 * (ny * nz - nw * nx);
    double r20 = 2.0 * (nx * nz - nw * ny);
    double r21 = 2.0 * (ny * nz + nw * nx);
    double r22 = 1.0 - 2.0 * (nx * nx + ny * ny);

    double vax = svx - wx, vay = svy - wy, vaz = svz - wz;
    double vx = r00 * vax + r10 * vay + r20 * vaz;
    double vy = r01 * vax + r11 * vay + r21 * vaz;
    double vz = r02 * vax + r12 * vay + r22 * vaz;

    double vxy2 = vx * vx + vy * vy;
    double spd = sqrt(vxy2 + vz * vz);
    int mov = (spd >= 0.15);
    double s_spd = mov ? spd : 1.0;
    double inv_s = 1.0 / s_spd;
    double vx_s = (fabs(vx) > 1.0e-6 || fabs(vy) > 1.0e-6) ? vx : 1.0e-6;
    double alpha = atan2(-vy, vx_s);
    double b_arg = vz * inv_s;
    double beta = asin(b_arg < -0.999 ? -0.999 : (b_arg > 0.999 ? 0.999 : b_arg));

    double sa = sin(alpha), ca = cos(alpha);
    double re_r = pow(ap->ref_v / (s_spd < 1.5 ? 1.5 : s_spd), ap->cd0_e);
    double cd0_d = ap->cd0 * (re_r < 0.70 ? 0.70 : (re_r > 1.85 ? 1.85 : re_r));
    double ts = (fabs(alpha) - ap->a_st) * ap->inv_st;

    double cl, cd_t, cm_st;
    if (!ap->cl_mx_nan && ts >= 1.0 && isfinite(alpha)) {
        cl = ap->cl_pl_2 * sa * ca * fabs(ca);
        cd_t = cd0_d + 2.0 * sa * sa;
        cm_st = ap->cm_pl_c * sa;
    } else {
        double cl_lin = ap->cl0 + ap->cl_a * alpha;
        double cl_lin_eff, cl_a_;
        if (ap->cl_mx_nan) {
            cl_lin_eff = NAN;
            cl_a_ = NAN;
        } else {
            cl_lin_eff = (cl_lin < ap->neg_cl_cap) ? ap->neg_cl_cap : ((cl_lin > ap->cl_cap) ? ap->cl_cap : cl_lin);
            double cl_sum = cl_lin_eff + ap->pkv * (sa * sa) * fabs(ca) * (alpha >= 0.0 ? 1.0 : -1.0);
            cl_a_ = (cl_sum < ap->neg_cl_cap) ? ap->neg_cl_cap : ((cl_sum > ap->cl_cap) ? ap->cl_cap : cl_sum);
        }
        double cl_v = cl_a_ - cl_lin_eff;
        double a_tan = (alpha < -1.2) ? -1.2 : ((alpha > 1.2) ? 1.2 : alpha);
        double cd_v = (cl_v == 0.0) ? 0.0 : fabs(cl_v * tan(a_tan));
        double cd_a_ = cd0_d + ap->ind_k * (cl_lin_eff * cl_lin_eff) + cd_v;
        double cm_a_ = ap->cm0 + ap->cm_a * alpha + ap->x_ac_pcm * cl_v;
        if (ts <= 0.0) {
            cl = cl_a_; cd_t = cd_a_; cm_st = cm_a_;
        } else {
            double ws = ts * ts * (3.0 - 2.0 * ts);
            double omw = 1.0 - ws;
            cl = omw * cl_a_ + ws * (ap->cl_pl_2 * sa * ca * fabs(ca));
            cd_t = omw * cd_a_ + ws * (cd0_d + 2.0 * sa * sa);
            cm_st = omw * cm_a_ + ws * (ap->cm_pl_c * sa);
        }
    }
    double cd = (cd_t < cd0_d) ? cd0_d : cd_t;
    if (cd < 0.01) cd = 0.01;

    double q_s = mov ? (ap->half_rho_s * spd * spd) : 0.0;
    double vhx = vx * inv_s, vhy = vy * inv_s, vhz = vz * inv_s;
    double vxy = sqrt(vxy2);
    double lx, ly, sx, sy, sz, inv_sn;
    if (vxy > 1.0e-6) {
        double inv_vxy = 1.0 / vxy;
        lx = -vy * inv_vxy;
        ly = vx * inv_vxy;
        sx = -vhz * ly;
        sy = vhz * lx;
        sz = vhx * ly - vhy * lx;
        double sn = sqrt(sx * sx + sy * sy + sz * sz);
        inv_sn = 1.0 / (sn < 1.0e-9 ? 1.0e-9 : sn);
    } else {
        lx = 0.0; ly = 1.0; sx = 0.0; sy = 0.0; sz = 0.0; inv_sn = 1.0;
    }

    double cy_s = ap->cy_b * beta * inv_sn;
    double fbx = q_s * (-cd * vhx + cl * lx + cy_s * sx);
    double fby = q_s * (-cd * vhy + cl * ly + cy_s * sy);
    double fbz = q_s * (-cd * vhz + cy_s * sz);

    double p_hat = (sp + rg) * ap->half_b * inv_s;
    double y_hat = sq * ap->half_b * inv_s;
    double pt_hat = sr * ap->half_c * inv_s;

    double ad_c = 0.0;
    if (mov) {
        double ad_r = (-vx * (fby * ap->inv_m - r11 * ap->g + sp * vz - sr * vx)
                       + vy * (fbx * ap->inv_m - r10 * ap->g + sr * vy - sq * vz))
                      / (vxy2 < 0.25 ? 0.25 : vxy2);
        double ad_clamped = (ad_r < -25.0) ? -25.0 : ((ad_r > 25.0) ? 25.0 : ad_r);
        ad_c = ad_clamped * ap->half_c * inv_s;
    }

    double hx = ap->im00 * sp + ap->im01 * sq + ap->im02 * sr;
    double hy = ap->im10 * sp + ap->im11 * sq + ap->im12 * sr;
    double hz = ap->im20 * sp + ap->im21 * sq + ap->im22 * sr;

    double rx = q_s * ap->b_ref * (ap->cl_r0 + ap->cl_b * beta + ap->cl_p * p_hat - 0.25 * cl * y_hat) - (sq * hz - sr * hy);
    double ry = q_s * ap->b_ref * (ap->cn_y0 + ap->cn_b * beta + ap->cn_r * y_hat + 0.125 * cl * p_hat) - (sr * hx - sp * hz);
    double rz = q_s * ap->c_ref * (cm_st + ap->cm_q * pt_hat + ap->cm_ad * ad_c) - (sp * hy - sq * hx);

    out_k[0] = svx;
    out_k[1] = svy;
    out_k[2] = svz;
    out_k[3] = (r00 * fbx + r01 * fby + r02 * fbz) * ap->inv_m;
    out_k[4] = (r10 * fbx + r11 * fby + r12 * fbz) * ap->inv_m - ap->g;
    out_k[5] = (r20 * fbx + r21 * fby + r22 * fbz) * ap->inv_m;
    out_k[6] = 0.5 * (-nx * sp - ny * sq - nz * sr);
    out_k[7] = 0.5 * (nw * sp + ny * sr - nz * sq);
    out_k[8] = 0.5 * (nw * sq - nx * sr + nz * sp);
    out_k[9] = 0.5 * (nw * sr + nx * sq - ny * sp);
    out_k[10] = ap->ii00 * rx + ap->ii01 * ry + ap->ii02 * rz;
    out_k[11] = ap->ii10 * rx + ap->ii11 * ry + ap->ii12 * rz;
    out_k[12] = ap->ii20 * rx + ap->ii21 * ry + ap->ii22 * rz;

    *out_ld = cl / (cd < 1.0e-6 ? 1.0e-6 : cd);
    *out_alpha = alpha;
    *out_vx = vx;
}

void simulate_batch_c99(
    int B, int steps, double dt, double rho, double g, int has_gust,
    const double *masses, const double *s_ref, const double *c_ref, const double *b_ref,
    const double *cl0, const double *cl_alpha, const double *cm0, const double *cm_alpha,
    const double *cd0, const double *induced_k, const double *cl_max, const double *a_stall,
    const double *cl_roll0, const double *cn_yaw0, const double *polhamus_kv, const double *polhamus_cm,
    const double *cm_q, const double *cm_adot, const double *cl_p, const double *cn_r,
    const double *ref_speed, const double *cd0_re_exp,
    const double *cl_beta, const double *cn_beta, const double *cy_beta, const double *sm_norm,
    const double *I_mat, const double *I_inv,
    const double *y0, const double *winds, const double *gusts, const double *alts, const double *rolls,
    const double *gs1_in, const double *gs2_in, const double *gst_in, const double *rg_in,
    const double *noise_all,
    double *out_flight_t, double *out_dist, double *out_max_alt, double *out_max_ld,
    double *out_steady_frac, double *out_stab, double *out_max_roll, double *out_skim_frac,
    int *out_flags
) {
    const double deg_per_rad = 180.0 / MILCY_PI;
    const double d_c1 = sqrt(1.5);
    const double d_c2 = (1.0 - sqrt(3.0)) / sqrt(2.0);
    const double a_blend = 45.0 * (MILCY_PI / 180.0);

    for (int i = 0; i < B; ++i) {
        AeroParams ap;
        double m_val = masses[i] > 1.0e-4 ? masses[i] : 1.0e-4;
        ap.inv_m = 1.0 / m_val;
        ap.s_ref = s_ref[i];
        ap.c_ref = c_ref[i];
        ap.b_ref = b_ref[i];
        ap.cl0 = cl0[i];
        ap.cl_a = cl_alpha[i];
        ap.cd0 = cd0[i];
        ap.ind_k = induced_k[i];
        ap.cm0 = cm0[i];
        ap.cm_a = cm_alpha[i];
        double cl_mx = cl_max[i];
        ap.cl_mx_nan = isnan(cl_mx) ? 1 : 0;
        ap.cl_cap = ap.cl_mx_nan ? NAN : (cl_mx < 0.0 ? 0.0 : cl_mx);
        ap.neg_cl_cap = -ap.cl_cap;
        double cl_mx_pos = (cl_mx > 0.0) ? cl_mx : 0.0;
        double scale_pl = cl_mx_pos * (0.85 / 0.769800358919501);
        ap.cl_pl_2 = (scale_pl < 1.0 ? scale_pl : 1.0) * 2.0;
        ap.a_st = a_stall[i];
        double st_diff = a_blend - ap.a_st;
        ap.inv_st = 1.0 / (st_diff > 1.0e-6 ? st_diff : 1.0e-6);
        ap.pkv = polhamus_kv[i];
        double x_ac = ap.cm_a / (ap.cl_a > 0.2 ? ap.cl_a : 0.2);
        ap.x_ac_pcm = x_ac + polhamus_cm[i];
        double sm_raw = -x_ac / 0.18;
        double sm_p = (ap.cm_a >= 0.0) ? 0.0 : (sm_raw < 0.0 ? 0.0 : (sm_raw > 1.0 ? 1.0 : sm_raw));
        ap.cm_pl_c = -0.35 * sm_p;
        ap.ref_v = ref_speed[i] > 1.5 ? ref_speed[i] : 1.5;
        ap.cd0_e = cd0_re_exp[i];
        ap.cl_p = cl_p[i];
        ap.cm_q = cm_q[i];
        ap.cm_ad = cm_adot[i];
        ap.cn_r = cn_r[i];
        ap.cl_b = cl_beta[i];
        ap.cn_b = cn_beta[i];
        ap.cy_b = cy_beta[i];
        ap.cl_r0 = cl_roll0[i];
        ap.cn_y0 = cn_yaw0[i];
        ap.half_rho_s = 0.5 * rho * ap.s_ref;
        ap.half_b = 0.5 * ap.b_ref;
        ap.half_c = 0.5 * ap.c_ref;
        ap.rho = rho;
        ap.g = g;

        const double *Im = I_mat + i * 9;
        const double *Ii = I_inv + i * 9;
        ap.im00 = Im[0]; ap.im01 = Im[1]; ap.im02 = Im[2];
        ap.im10 = Im[3]; ap.im11 = Im[4]; ap.im12 = Im[5];
        ap.im20 = Im[6]; ap.im21 = Im[7]; ap.im22 = Im[8];
        ap.ii00 = Ii[0]; ap.ii01 = Ii[1]; ap.ii02 = Ii[2];
        ap.ii10 = Ii[3]; ap.ii11 = Ii[4]; ap.ii12 = Ii[5];
        ap.ii20 = Ii[6]; ap.ii21 = Ii[7]; ap.ii22 = Ii[8];

        double lp_c = 0.25 * rho * ap.s_ref * ap.b_ref * ap.b_ref * fabs(ap.cl_p) * fabs(ap.ii00);
        double lq_c = 0.25 * rho * ap.s_ref * ap.c_ref * ap.c_ref * (fabs(ap.cm_q) + fabs(ap.cm_ad)) * fabs(ap.ii22);
        double lr_c = 0.25 * rho * ap.s_ref * ap.b_ref * ap.b_ref * fabs(ap.cn_r) * fabs(ap.ii11);
        double wp_c = ap.half_rho_s * ap.c_ref * fabs(ap.cm_a) * fabs(ap.ii22);
        double wy_c = ap.half_rho_s * ap.b_ref * fabs(ap.cn_b) * fabs(ap.ii11);
        double cl_a_abs = isnan(ap.cl_a) ? NAN : (fabs(ap.cl_a) > 2.0 ? fabs(ap.cl_a) : 2.0);
        double lv_c = ap.half_rho_s * (cl_a_abs + ap.cd0 + 2.0) * ap.inv_m;

        double chk = lp_c * 0.0 + lq_c * 0.0 + lr_c * 0.0 + lv_c * 0.0 + wp_c * 0.0 + wy_c * 0.0;
        double stiff_k;
        if (!isfinite(chk)) {
            stiff_k = (isnan(lp_c) || isnan(lq_c) || isnan(lr_c) || isnan(lv_c) || isnan(wp_c) || isnan(wy_c)) ? NAN : INFINITY;
        } else {
            double swp = sqrt(wp_c), swy = sqrt(wy_c);
            double m1 = lp_c > lq_c ? lp_c : lq_c;
            double m2 = lr_c > lv_c ? lr_c : lv_c;
            double m3 = swp > swy ? swp : swy;
            double m12 = m1 > m2 ? m1 : m2;
            stiff_k = (m12 > m3 ? m12 : m3) * dt;
        }

        const double *y0i = y0 + i * 13;
        double px = y0i[0], py = y0i[1], pz = y0i[2];
        double vwx = y0i[3], vwy = y0i[4], vwz = y0i[5];
        double qw = y0i[6], qx = y0i[7], qy = y0i[8], qz = y0i[9];
        double p = y0i[10], q = y0i[11], r = y0i[12];

        double bwx = winds[i * 3 + 0], bwy = winds[i * 3 + 1], bwz = winds[i * 3 + 2];
        double g_amp = gusts[i];
        double gs1_y = gs1_in[i * 3 + 1], gs1_z = gs1_in[i * 3 + 2];
        double gs2_y = gs2_in[i * 3 + 1], gs2_z = gs2_in[i * 3 + 2];
        double gx = gst_in[i * 3 + 0], gy = gst_in[i * 3 + 1], gz = gst_in[i * 3 + 2];
        double rg_s = rg_in[i];

        double flight_t = 0.0;
        double max_alt = alts[i];
        double max_roll = fabs(rolls[i]);
        long long steady_s = 0, skim_s = 0, tot_s = 0;
        double steady_ld = 0.0;
        int landed = 0, crashed = 0, diverged = 0;

        for (int step_idx = 0; step_idx < steps; ++step_idx) {
            double rg = 0.0;
            if (has_gust) {
                const double *ni = noise_all + ((size_t)step_idx * (size_t)B + (size_t)i) * 4;
                double dvx_g = vwx - bwx, dvy_g = vwy - bwy, dvz_g = vwz - bwz;
                double va_g = sqrt(dvx_g * dvx_g + dvy_g * dvy_g + dvz_g * dvz_g);
                double va_gs = va_g < 1.5 ? 1.5 : va_g;
                double t_u = 3.0 / va_gs;
                double t_vw = 1.5 / va_gs;
                double du = exp(-dt / (t_u < 4.0 * dt ? 4.0 * dt : t_u));
                double dvw = exp(-dt / (t_vw < 4.0 * dt ? 4.0 * dt : t_vw));
                double s_du = sqrt(1.0 - du * du < 0.0 ? 0.0 : 1.0 - du * du) * g_amp;
                double s_dvw = sqrt(1.0 - dvw * dvw < 0.0 ? 0.0 : 1.0 - dvw * dvw) * g_amp;
                gx = du * gx + s_du * ni[0];
                gs1_y = dvw * gs1_y + s_dvw * ni[1];
                gs1_z = dvw * gs1_z + s_dvw * ni[2];
                rg_s = dvw * rg_s + s_dvw * ni[3];
                gs2_y = dvw * gs2_y + (1.0 - dvw) * gs1_y;
                gs2_z = dvw * gs2_z + (1.0 - dvw) * gs1_z;
                rg = 0.25 * rg_s / 1.5;
                gy = d_c1 * gs1_y + d_c2 * gs2_y;
                gz = d_c1 * gs1_z + d_c2 * gs2_z;
            }
            double wx = bwx + gx, wy = bwy + gy, wz = bwz + gz;
            double dvx_n = vwx - wx, dvy_n = vwy - wy, dvz_n = vwz - wz;
            double va_n = sqrt(dvx_n * dvx_n + dvy_n * dvy_n + dvz_n * dvz_n);
            double l_dt = stiff_k * va_n;
            int n_sub;
            if (l_dt <= 1.5) n_sub = 1;
            else if (l_dt >= 192.0) n_sub = 128;
            else if (isnan(l_dt)) n_sub = 2;
            else {
                int c_val = (int)ceil(l_dt / 1.5);
                n_sub = c_val < 2 ? 2 : (c_val > 128 ? 128 : c_val);
            }
            double sdt = dt / (double)n_sub;
            double h = 0.5 * sdt;
            double c6 = dt / (6.0 * (double)n_sub);
            double ld1 = 0.0, alpha1 = 0.0, vx1 = 0.0;
            double px0 = px, pz0 = pz;

            double k1[13], k2[13], k3[13], k4[13];
            for (int sub_idx = 0; sub_idx < n_sub; ++sub_idx) {
                double ld_tmp, al_tmp, vx_tmp;
                eval_deriv(&ap, vwx, vwy, vwz, qw, qx, qy, qz, p, q, r, wx, wy, wz, rg, k1, &ld_tmp, &al_tmp, &vx_tmp);
                if (sub_idx == 0) {
                    ld1 = ld_tmp; alpha1 = al_tmp; vx1 = vx_tmp;
                }
                eval_deriv(&ap, vwx + h * k1[3], vwy + h * k1[4], vwz + h * k1[5],
                           qw + h * k1[6], qx + h * k1[7], qy + h * k1[8], qz + h * k1[9],
                           p + h * k1[10], q + h * k1[11], r + h * k1[12],
                           wx, wy, wz, rg, k2, &ld_tmp, &al_tmp, &vx_tmp);
                eval_deriv(&ap, vwx + h * k2[3], vwy + h * k2[4], vwz + h * k2[5],
                           qw + h * k2[6], qx + h * k2[7], qy + h * k2[8], qz + h * k2[9],
                           p + h * k2[10], q + h * k2[11], r + h * k2[12],
                           wx, wy, wz, rg, k3, &ld_tmp, &al_tmp, &vx_tmp);
                eval_deriv(&ap, vwx + sdt * k3[3], vwy + sdt * k3[4], vwz + sdt * k3[5],
                           qw + sdt * k3[6], qx + sdt * k3[7], qy + sdt * k3[8], qz + sdt * k3[9],
                           p + sdt * k3[10], q + sdt * k3[11], r + sdt * k3[12],
                           wx, wy, wz, rg, k4, &ld_tmp, &al_tmp, &vx_tmp);

                px += c6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
                py += c6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
                pz += c6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]);
                vwx += c6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]);
                vwy += c6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4]);
                vwz += c6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5]);
                qw += c6 * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6]);
                qx += c6 * (k1[7] + 2.0 * k2[7] + 2.0 * k3[7] + k4[7]);
                qy += c6 * (k1[8] + 2.0 * k2[8] + 2.0 * k3[8] + k4[8]);
                qz += c6 * (k1[9] + 2.0 * k2[9] + 2.0 * k3[9] + k4[9]);
                p += c6 * (k1[10] + 2.0 * k2[10] + 2.0 * k3[10] + k4[10]);
                q += c6 * (k1[11] + 2.0 * k2[11] + 2.0 * k3[11] + k4[11]);
                r += c6 * (k1[12] + 2.0 * k2[12] + 2.0 * k3[12] + k4[12]);

                double qn2 = sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
                double inv_qn2 = 1.0 / (qn2 < 1.0e-12 ? 1.0e-12 : qn2);
                qw *= inv_qn2; qx *= inv_qn2; qy *= inv_qn2; qz *= inv_qn2;
            }

            double vn = sqrt(vwx * vwx + vwy * vwy + vwz * vwz);
            double wn = sqrt(p * p + q * q + r * r);
            if (!(isfinite(px) && isfinite(py) && isfinite(pz)
                  && isfinite(vwx) && isfinite(vwy) && isfinite(vwz)
                  && isfinite(qw) && isfinite(qx) && isfinite(qy) && isfinite(qz)
                  && isfinite(p) && isfinite(q) && isfinite(r))
                || vn > 80.0 || wn > 90.0) {
                diverged = 1;
                px = px0;
                pz = pz0;
                break;
            }

            flight_t += dt;
            tot_s += 1;
            if (py > max_alt) max_alt = py;
            double r10s = 2.0 * (qx * qy + qw * qz);
            double r11s = 1.0 - 2.0 * (qx * qx + qz * qz);
            double r12s = 2.0 * (qy * qz - qw * qx);
            double r_deg = fabs(atan2(-r12s, r11s)) * deg_per_rad;
            double r10_c = (r10s < -1.0) ? -1.0 : ((r10s > 1.0) ? 1.0 : r10s);
            double p_deg = fabs(asin(r10_c)) * deg_per_rad;
            if (r_deg > max_roll) max_roll = r_deg;
            if (py < 0.15) skim_s += 1;
            int is_st = (fabs(alpha1) * deg_per_rad < 15.0) && (r_deg < 35.0) && (p_deg < 35.0) && (vx1 > 1.0);
            if (is_st) {
                steady_s += 1;
                double ld_c = (ld1 < 0.0) ? 0.0 : ((ld1 > 25.0) ? 25.0 : ld1);
                steady_ld += ld_c;
            }
            if (py <= 0.0) {
                int is_c = (vn > 20.0 || p_deg > 45.0 || r_deg > 85.0 || vwy < -4.0) ? 1 : 0;
                crashed = is_c;
                landed = is_c ? 0 : 1;
                py = 0.0;
                break;
            }
        }

        double denom_tot = (double)(tot_s ? tot_s : 1);
        double s_frac = (double)steady_s / denom_tot;
        double skim_frac = (double)skim_s / denom_tot;
        double roll_pen = 1.0 - max_roll / 90.0;
        if (roll_pen < 0.0) roll_pen = 0.0;
        double raw_stab = 0.5 * sm_norm[i] + 0.3 * s_frac + 0.2 * roll_pen;
        double stab = isfinite(raw_stab) ? (raw_stab < 0.0 ? 0.0 : (raw_stab > 1.0 ? 1.0 : raw_stab)) : 0.0;

        out_flight_t[i] = flight_t;
        out_dist[i] = hypot(px, pz);
        out_max_alt[i] = max_alt;
        out_max_ld[i] = (steady_s > 0) ? (steady_ld / (double)steady_s) : 0.0;
        out_steady_frac[i] = s_frac;
        out_stab[i] = stab;
        out_max_roll[i] = max_roll;
        out_skim_frac[i] = skim_frac;
        out_flags[i] = (landed ? 1 : 0) | (crashed ? 2 : 0) | (diverged ? 4 : 0);
    }
}
"""

_C99_LIB_CACHE: Optional[Any] = None
_C99_LIB_TRIED: bool = False


def _load_c99_6dof_lib() -> Optional[Any]:
    """On-demand compile and load the C99 6DoF accelerator shared library."""
    global _C99_LIB_CACHE, _C99_LIB_TRIED
    if _C99_LIB_TRIED:
        return _C99_LIB_CACHE
    _C99_LIB_TRIED = True
    try:
        gcc = shutil.which("gcc")
        if not gcc:
            return None
        cache_dir = Path.home() / ".cache" / "milcy"
        cache_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(_C99_6DOF_SOURCE.encode("utf-8")).hexdigest()[:16]
        so_path = cache_dir / f"flight6dof_{digest}.so"
        if not so_path.exists():
            c_path = cache_dir / f"flight6dof_{digest}.c"
            tmp_so = cache_dir / f"flight6dof_{digest}.{os.getpid()}.tmp.so"
            c_path.write_text(_C99_6DOF_SOURCE, encoding="utf-8")
            proc = subprocess.run(
                [gcc, "-O3", "-shared", "-fPIC", "-std=c99", str(c_path), "-lm", "-o", str(tmp_so)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0 or not tmp_so.exists():
                tmp_so.unlink(missing_ok=True)
                return None
            os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(str(so_path))
        fn = lib.simulate_batch_c99
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        fn.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp,
            c_dp,
            c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp,
            c_ip,
        ]
        fn.restype = None
        _C99_LIB_CACHE = fn
        return fn
    except Exception:
        return None


class LightweightFlight6DoF:
    _SCALAR_FASTPATH_MAX_BATCH: int = 128
    """Vectorized 6-DoF RK4 trajectory integrator (CPU NumPy / CUDA CuPy; translational/principal-axis passive over physical A4 regimes)."""

    def __init__(self, rho: float = 1.225, gravity: float = 9.80665, device: str = "auto") -> None:
        self.rho = float(rho)
        self.g = float(gravity)
        self.backend: ComputeBackend = resolve_backend(device)

    def simulate_batch(
        self,
        polars: Sequence[VLMPolar],
        masses_kg: Sequence[float],
        launch_speeds_mps: Sequence[float],
        launch_pitches_deg: Optional[Sequence[float]] = None,
        launch_rolls_deg: Optional[Sequence[float]] = None,
        launch_yaws_deg: Optional[Sequence[float]] = None,
        launch_altitudes_m: Optional[Sequence[float]] = None,
        duration_s: float = 6.0,
        dt: float = 0.002,
        winds_mps: Optional[Sequence[Tuple[float, float, float]]] = None,
        gust_intensities: Optional[Sequence[float]] = None,
        seeds: Optional[Sequence[int]] = None,
        inertias_kg_m2: Optional[Sequence[Optional[Tuple[float, float, float]]]] = None,
        inertia_products_kg_m2: Optional[Sequence[Optional[Tuple[float, float, float]]]] = None,
    ) -> List[FlightSummary]:
        """Integrate B 6-DoF flights simultaneously as (B, 13) quaternion tensors on CPU or CUDA GPU."""
        B = len(polars)
        if B == 0:
            return []

        if isinstance(dt, (bool, np.bool_)) or not (math.isfinite(float(dt)) and float(dt) > 0.0):
            raise ValueError(f"Invalid dt={dt!r}: must be finite non-bool and > 0")
        if isinstance(duration_s, (bool, np.bool_)) or not (math.isfinite(float(duration_s)) and float(duration_s) > 0.0):
            raise ValueError(f"Invalid duration_s={duration_s!r}: must be finite non-bool and > 0")

        pitches_in = launch_pitches_deg if launch_pitches_deg is not None else [0.0] * B
        rolls_in = launch_rolls_deg if launch_rolls_deg is not None else [0.0] * B
        yaws_in = launch_yaws_deg if launch_yaws_deg is not None else [0.0] * B
        alts_in = launch_altitudes_m if launch_altitudes_m is not None else [1.5] * B
        winds_in = winds_mps if winds_mps is not None else [(0.0, 0.0, 0.0)] * B
        gusts_in = gust_intensities if gust_intensities is not None else [0.0] * B
        seeds_in = seeds if seeds is not None else [42 + i for i in range(B)]

        def _invalid_summary() -> FlightSummary:
            return FlightSummary(
                flight_time_s=0.0, distance_m=0.0, max_altitude_m=0.0,
                max_ld_ratio=0.0, steady_glide_fraction=0.0, stability=0.0,
                max_abs_roll_deg=0.0, ground_skim_fraction=0.0,
                landed=False, crashed=True, diverged=True, status="invalid_input",
            )

        valid_idx: List[int] = []
        for i in range(B):
            p_i = polars[i]
            m_i = float(masses_kg[i])
            v_i = float(launch_speeds_mps[i])
            alt_i = float(alts_in[i])
            w_i = winds_in[i]
            g_i = float(gusts_in[i])
            inert_i = inertias_kg_m2[i] if inertias_kg_m2 is not None else None
            prod_i = inertia_products_kg_m2[i] if inertia_products_kg_m2 is not None else None
            ok_i = (
                math.isfinite(m_i) and m_i > 0.0
                and math.isfinite(v_i) and 0.0 <= v_i <= 1.0e4
                and math.isfinite(alt_i) and alt_i > 0.0
                and math.isfinite(float(pitches_in[i]))
                and math.isfinite(float(rolls_in[i]))
                and math.isfinite(float(yaws_in[i]))
                and math.isfinite(g_i) and g_i >= 0.0
                and all(math.isfinite(float(wc)) for wc in w_i)
                and math.isfinite(float(p_i.ref_area_m2)) and float(p_i.ref_area_m2) > 0.0
                and math.isfinite(float(p_i.ref_chord_m)) and float(p_i.ref_chord_m) > 0.0
                and math.isfinite(float(p_i.ref_span_m)) and float(p_i.ref_span_m) > 0.0
                and all(
                    math.isfinite(float(val))
                    for val in (
                        p_i.cl0, p_i.cl_alpha, p_i.cm0, p_i.cm_alpha, p_i.cd0,
                        p_i.induced_k, p_i.cl_max, p_i.stall_alpha_deg,
                        p_i.static_margin_norm, p_i.dihedral_deg,
                        p_i.cl_roll0, p_i.cn_yaw0, p_i.cn_beta, p_i.cy_beta,
                        getattr(p_i, "polhamus_kv", 0.0),
                        getattr(p_i, "polhamus_cm_coeff", 0.08),
                        getattr(p_i, "cm_q", -0.95),
                        getattr(p_i, "cm_alpha_dot", -0.20),
                        getattr(p_i, "cl_p", -0.50),
                        getattr(p_i, "cn_r", -0.22),
                        getattr(p_i, "ref_speed_mps", 8.0),
                        getattr(p_i, "cd0_re_exp", 0.35),
                    )
                )
                and float(p_i.cd0) >= 0.0
                and float(p_i.induced_k) >= 0.0
                and 0.0 < float(p_i.stall_alpha_deg) < 45.0
                and float(getattr(p_i, "polhamus_kv", 0.0)) >= 0.0
                and float(p_i.cy_beta) <= 0.0
                and abs(float(p_i.static_margin_norm)) <= 5.0
                and (p_i.cl_beta is None or math.isfinite(float(p_i.cl_beta)))
                and (getattr(p_i, "cl_p", -0.50) is None or float(getattr(p_i, "cl_p", -0.50)) <= 0.0)
                and (getattr(p_i, "cm_q", -0.95) is None or float(getattr(p_i, "cm_q", -0.95)) <= 0.0)
                and (getattr(p_i, "cm_alpha_dot", -0.20) is None or float(getattr(p_i, "cm_alpha_dot", -0.20)) <= 0.0)
                and (getattr(p_i, "cn_r", -0.22) is None or float(getattr(p_i, "cn_r", -0.22)) <= 0.0)
                and (getattr(p_i, "ref_speed_mps", 8.0) is None or float(getattr(p_i, "ref_speed_mps", 8.0)) > 0.0)
                and (inert_i is None or all(math.isfinite(float(iv)) and float(iv) > 0.0 for iv in inert_i))
                and (prod_i is None or all(math.isfinite(float(pv)) for pv in prod_i))
            )
            if ok_i:
                valid_idx.append(i)

        if not valid_idx:
            return [_invalid_summary() for _ in range(B)]
        if len(valid_idx) < B:
            sub_res = self.simulate_batch(
                polars=[polars[i] for i in valid_idx],
                masses_kg=[masses_kg[i] for i in valid_idx],
                launch_speeds_mps=[launch_speeds_mps[i] for i in valid_idx],
                launch_pitches_deg=[pitches_in[i] for i in valid_idx],
                launch_rolls_deg=[rolls_in[i] for i in valid_idx],
                launch_yaws_deg=[yaws_in[i] for i in valid_idx],
                launch_altitudes_m=[alts_in[i] for i in valid_idx],
                winds_mps=[winds_in[i] for i in valid_idx],
                gust_intensities=[gusts_in[i] for i in valid_idx],
                seeds=[seeds_in[i] for i in valid_idx],
                duration_s=duration_s,
                dt=dt,
                inertias_kg_m2=[inertias_kg_m2[i] for i in valid_idx] if inertias_kg_m2 is not None else None,
                inertia_products_kg_m2=[inertia_products_kg_m2[i] for i in valid_idx] if inertia_products_kg_m2 is not None else None,
            )
            out_all: List[FlightSummary] = [_invalid_summary() for _ in range(B)]
            for k, orig_i in enumerate(valid_idx):
                out_all[orig_i] = sub_res[k]
            return out_all

        xp = self.backend.xp
        dt = min(float(dt), 0.002)
        steps = int(math.ceil(duration_s / dt))

        m = xp.maximum(xp.asarray(masses_kg, dtype=xp.float64), 1.0e-4)
        s_ref = xp.asarray([p.ref_area_m2 for p in polars], dtype=xp.float64)
        c_ref = xp.asarray([p.ref_chord_m for p in polars], dtype=xp.float64)
        b_ref = xp.asarray([p.ref_span_m for p in polars], dtype=xp.float64)

        cl0 = xp.asarray([p.cl0 for p in polars], dtype=xp.float64)
        cl_alpha = xp.asarray([p.cl_alpha for p in polars], dtype=xp.float64)
        cm0 = xp.asarray([p.cm0 for p in polars], dtype=xp.float64)
        cm_alpha = xp.asarray([p.cm_alpha for p in polars], dtype=xp.float64)
        cd0 = xp.asarray([p.cd0 for p in polars], dtype=xp.float64)
        induced_k = xp.asarray([p.induced_k for p in polars], dtype=xp.float64)
        cl_max = xp.asarray([p.cl_max for p in polars], dtype=xp.float64)
        a_stall = xp.radians(xp.asarray([p.stall_alpha_deg for p in polars], dtype=xp.float64))
        a_blend = math.radians(45.0)
        cl_roll0 = xp.asarray([p.cl_roll0 for p in polars], dtype=xp.float64)
        cn_yaw0 = xp.asarray([p.cn_yaw0 for p in polars], dtype=xp.float64)
        polhamus_kv = xp.asarray([float(getattr(p, "polhamus_kv", 0.0)) for p in polars], dtype=xp.float64)
        polhamus_cm_arr = xp.asarray([float(getattr(p, "polhamus_cm_coeff", 0.08)) for p in polars], dtype=xp.float64)
        cm_q_arr = xp.asarray([float(getattr(p, "cm_q", -0.95)) for p in polars], dtype=xp.float64)
        cm_adot_arr = xp.asarray([float(getattr(p, "cm_alpha_dot", -0.20)) for p in polars], dtype=xp.float64)
        cl_p_arr = xp.asarray([float(getattr(p, "cl_p", -0.50)) for p in polars], dtype=xp.float64)
        cn_r_arr = xp.asarray([float(getattr(p, "cn_r", -0.22)) for p in polars], dtype=xp.float64)
        ref_speed_arr = xp.asarray([max(float(getattr(p, "ref_speed_mps", 8.0)), 1.5) for p in polars], dtype=xp.float64)
        cd0_re_exp_arr = xp.asarray([float(getattr(p, "cd0_re_exp", 0.35)) for p in polars], dtype=xp.float64)
        sm_norm = np.asarray([p.static_margin_norm for p in polars], dtype=np.float64)

        dihedral_rad_np = np.radians(np.asarray([p.dihedral_deg for p in polars], dtype=np.float64))
        cl_beta_list = [
            float(p.cl_beta) if p.cl_beta is not None else float(-0.8 * max(float(dihedral_rad_np[i]), -0.25))
            for i, p in enumerate(polars)
        ]
        cl_beta = xp.asarray(cl_beta_list, dtype=xp.float64)
        cn_beta = xp.asarray([float(p.cn_beta) for p in polars], dtype=xp.float64)
        cy_beta = xp.asarray([float(p.cy_beta) for p in polars], dtype=xp.float64)

        ixx_def = np.maximum(np.asarray(masses_kg, dtype=np.float64) * (np.asarray([p.ref_span_m for p in polars]) ** 2) / 12.0, 1.0e-7)
        iyy_def = np.maximum(np.asarray(masses_kg, dtype=np.float64) * (np.asarray([p.ref_span_m for p in polars]) ** 2 + np.asarray([p.ref_chord_m for p in polars]) ** 2) / 12.0, 1.0e-7)
        izz_def = np.maximum(np.asarray(masses_kg, dtype=np.float64) * (np.asarray([p.ref_chord_m for p in polars]) ** 2) / 12.0, 1.0e-7)

        I_mat_np = np.zeros((B, 3, 3), dtype=np.float64)
        I_inv_np = np.zeros((B, 3, 3), dtype=np.float64)
        for i in range(B):
            inert_i = inertias_kg_m2[i] if inertias_kg_m2 is not None else None
            if inert_i is not None:
                ixx_i = max(float(inert_i[0]), 1.0e-7)
                iyy_i = max(float(inert_i[1]), 1.0e-7)
                izz_i = max(float(inert_i[2]), 1.0e-7)
            else:
                ixx_i, iyy_i, izz_i = float(ixx_def[i]), float(iyy_def[i]), float(izz_def[i])

            prod_i = inertia_products_kg_m2[i] if inertia_products_kg_m2 is not None else None
            if prod_i is not None:
                ixy_i, ixz_i, iyz_i = float(prod_i[0]), float(prod_i[1]), float(prod_i[2])
            else:
                ixy_i = ixz_i = iyz_i = 0.0

            I_mat_np[i], I_inv_np[i] = _safe_symmetric_inertia_inv(ixx_i, iyy_i, izz_i, ixy_i, ixz_i, iyz_i)

        I_mat = xp.asarray(I_mat_np, dtype=xp.float64)
        I_inv = xp.asarray(I_inv_np, dtype=xp.float64)

        pitches = launch_pitches_deg if launch_pitches_deg is not None else [0.0] * B
        rolls = launch_rolls_deg if launch_rolls_deg is not None else [0.0] * B
        yaws = launch_yaws_deg if launch_yaws_deg is not None else [0.0] * B
        alts = launch_altitudes_m if launch_altitudes_m is not None else [1.5] * B
        winds = winds_mps if winds_mps is not None else [(0.0, 0.0, 0.0)] * B
        gusts = gust_intensities if gust_intensities is not None else [0.0] * B
        seed_list = seeds if seeds is not None else [42 + i for i in range(B)]

        # Initial (B, 13) state: [x, y, z, vx, vy, vz, qw, qx, qy, qz, p, q, r]
        y0_np = np.zeros((B, 13), dtype=np.float64)
        for i in range(B):
            phi0 = math.radians(float(rolls[i]))
            th0 = math.radians(float(pitches[i]))
            psi0 = math.radians(float(yaws[i]))
            r0 = _rotation_body_to_world(phi0, th0, psi0)
            q0 = _quat_from_euler(phi0, th0, psi0)
            y0_np[i, 0:3] = [0.0, float(alts[i]), 0.0]
            y0_np[i, 3:6] = r0 @ np.array([float(launch_speeds_mps[i]), 0.0, 0.0])
            y0_np[i, 6:10] = q0

        y = xp.asarray(y0_np, dtype=xp.float64)
        base_wind = xp.asarray(winds, dtype=xp.float64)
        gust_amp = xp.asarray(gusts, dtype=xp.float64)
        has_gust = bool(np.any(np.asarray(gusts, dtype=np.float64) > 0.0))
        # Airspeed-dependent Dryden turbulence states: stage1/stage2 (B, 3) + independent roll-gust channel (B,)
        # Vertical/lateral transfer H(s) = sigma*sqrt(tau)*(1 + sqrt(3)*tau*s)/(1 + tau*s)^2
        # realized via linear combination g = c1*s1 + c2*s2 (stationary Var(g) == sigma^2).
        dryden_c1 = math.sqrt(1.5)
        dryden_c2 = (1.0 - math.sqrt(3.0)) / math.sqrt(2.0)
        gust_s1 = xp.zeros((B, 3), dtype=xp.float64)
        gust_s2 = xp.zeros((B, 3), dtype=xp.float64)
        gust_state = xp.zeros((B, 3), dtype=xp.float64)
        roll_gust_state = xp.zeros(B, dtype=xp.float64)
        if has_gust:
            rngs = [np.random.default_rng(int(s)) for s in seed_list]
            init_z = xp.asarray(
                np.stack([rng.standard_normal(6) for rng in rngs], axis=0),
                dtype=xp.float64,
            )
            gust_state[:, 0] = gust_amp * init_z[:, 0]
            gust_s1[:, 1] = gust_amp * init_z[:, 1]
            gust_s2[:, 1] = 0.5 * gust_amp * (init_z[:, 1] + init_z[:, 2])
            gust_state[:, 1] = dryden_c1 * gust_s1[:, 1] + dryden_c2 * gust_s2[:, 1]
            gust_s1[:, 2] = gust_amp * init_z[:, 3]
            gust_s2[:, 2] = 0.5 * gust_amp * (init_z[:, 3] + init_z[:, 4])
            gust_state[:, 2] = dryden_c1 * gust_s1[:, 2] + dryden_c2 * gust_s2[:, 2]
            roll_gust_state = gust_amp * init_z[:, 5]
            noise_all = xp.asarray(
                np.stack([rng.standard_normal((steps, 4)) for rng in rngs], axis=1),
                dtype=xp.float64,
            )
        else:
            noise_all = None

        if not self.backend.is_gpu and self._SCALAR_FASTPATH_MAX_BATCH > 0:
            if os.environ.get("MILCY_DISABLE_C99", "").strip() != "1":
                c99_fn = _load_c99_6dof_lib()
                if c99_fn is not None:
                    return self._simulate_batch_c99(
                        c99_fn, B, steps, dt,
                        masses_kg, s_ref, c_ref, b_ref,
                        cl0, cl_alpha, cm0, cm_alpha, cd0, induced_k, cl_max, a_stall,
                        cl_roll0, cn_yaw0, polhamus_kv, polhamus_cm_arr,
                        cm_q_arr, cm_adot_arr, cl_p_arr, cn_r_arr, ref_speed_arr, cd0_re_exp_arr,
                        cl_beta, cn_beta, cy_beta, sm_norm,
                        I_mat_np, I_inv_np, y0_np, winds, gusts, alts, rolls,
                        gust_s1, gust_s2, gust_state, roll_gust_state, noise_all,
                    )
            py_cap = min(self._SCALAR_FASTPATH_MAX_BATCH, 64) if self._SCALAR_FASTPATH_MAX_BATCH == 128 else self._SCALAR_FASTPATH_MAX_BATCH
            if B <= py_cap:
                return self._simulate_batch_cpu_scalar(B, steps, dt, polars, masses_kg, cl_beta_list, I_mat_np, I_inv_np, y0_np, winds, gusts, alts, rolls, sm_norm, self.backend.to_numpy(gust_s1), self.backend.to_numpy(gust_s2), self.backend.to_numpy(gust_state), self.backend.to_numpy(roll_gust_state), self.backend.to_numpy(noise_all) if noise_all is not None else None)
        inv_stall_span, x_ac_rel, sm_post = 1.0 / xp.maximum(a_blend - a_stall, 1e-6), cm_alpha / xp.maximum(cl_alpha, 0.2), xp.where(cm_alpha < 0.0, xp.clip(-cm_alpha / xp.maximum(cl_alpha, 0.2) / 0.18, 0.0, 1.0), 0.0)
        def deriv_batch(state, wind_vec, roll_gust_rad_s):
            vel = state[:, 3:6]
            qw = state[:, 6]
            qx = state[:, 7]
            qy = state[:, 8]
            qz = state[:, 9]
            p = state[:, 10]
            q = state[:, 11]
            r = state[:, 12]

            # Normalize quaternion locally inside RK4 stages for exact SO(3) orthogonality
            q_norm = xp.maximum(xp.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1.0e-12)
            qw, qx, qy, qz = qw / q_norm, qx / q_norm, qy / q_norm, qz / q_norm

            # Singularity-free quaternion kinematics: dq/dt = 0.5 * q (*) (0, p, q, r)
            dqw = 0.5 * (-qx * p - qy * q - qz * r)
            dqx = 0.5 * (qw * p + qy * r - qz * q)
            dqy = 0.5 * (qw * q - qx * r + qz * p)
            dqz = 0.5 * (qw * r + qx * q - qy * p)

            # Body-to-world rotation matrix R(q)
            r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
            r01 = 2.0 * (qx * qy - qw * qz)
            r02 = 2.0 * (qx * qz + qw * qy)
            r10 = 2.0 * (qx * qy + qw * qz)
            r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
            r12 = 2.0 * (qy * qz - qw * qx)
            r20 = 2.0 * (qx * qz - qw * qy)
            r21 = 2.0 * (qy * qz + qw * qx)
            r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

            # v_body = R^T @ (vel - wind_vec)
            va = vel - wind_vec
            vax, vay, vaz = va[:, 0], va[:, 1], va[:, 2]
            vx = r00 * vax + r10 * vay + r20 * vaz
            vy = r01 * vax + r11 * vay + r21 * vaz
            vz = r02 * vax + r12 * vay + r22 * vaz

            speed = xp.sqrt(vx * vx + vy * vy + vz * vz)
            moving = speed >= 0.15
            safe_speed = xp.where(moving, speed, 1.0)

            vx_safe = xp.where((xp.abs(vx) > 1e-6) | (xp.abs(vy) > 1e-6), vx, 1e-6)
            alpha = xp.arctan2(-vy, vx_safe)
            beta = xp.arcsin(xp.minimum(xp.maximum(vz / safe_speed, -0.999), 0.999))

            # Polar evaluation with smooth Hoerner post-stall blend
            a_abs = xp.abs(alpha)
            t_s = xp.minimum(xp.maximum((a_abs - a_stall) * inv_stall_span, 0.0), 1.0)
            w_stall = t_s * t_s * (3.0 - 2.0 * t_s)

            sa, ca = xp.sin(alpha), xp.cos(alpha)
            # Dynamic low-Re cd0 scaling from each polar's reference speed
            cd0_dyn = cd0 * xp.minimum(xp.maximum((ref_speed_arr / xp.maximum(safe_speed, 1.5)) ** cd0_re_exp_arr, 0.70), 1.85)
            # SSOT calibrated attached-flow aerodynamics with CG-relative vortex lever arm
            cl_att, cl_vortex, cd_att, cm_att = evaluate_attached_aero(
                alpha=alpha,
                cl_lin=cl0 + cl_alpha * alpha,
                cm_lin=cm0 + cm_alpha * alpha,
                cd0=cd0_dyn,
                induced_k=induced_k,
                polhamus_kv=polhamus_kv,
                x_ac_rel=x_ac_rel,
                polhamus_cm_coeff=polhamus_cm_arr,
                cl_max=cl_max,
                xp=xp, sin_alpha=sa, cos_alpha=ca,
            )
            # Scale flat-plate post-stall lift so peak 4/(3*sqrt(3)) never exceeds 0.85 * cl_max
            cl_plate_scale = xp.minimum(1.0, xp.maximum(cl_max, 0.0) * (0.85 / 0.769800358919501))
            cl_plate = cl_plate_scale * (2.0 * sa * ca * xp.abs(ca))
            cl = (1.0 - w_stall) * cl_att + w_stall * cl_plate

            cd_plate = cd0_dyn + 2.0 * (sa * sa)
            cd = xp.maximum(xp.maximum((1.0 - w_stall) * cd_att + w_stall * cd_plate, cd0_dyn), 0.01)
            # Scale post-stall restoring moment by static stability so aft-CG unstable planes do not self-stabilize
            cm_plate = -0.35 * sm_post * sa
            cm_static = (1.0 - w_stall) * cm_att + w_stall * cm_plate

            q_dyn = 0.5 * self.rho * speed * speed
            p_eff = p + roll_gust_rad_s
            p_hat = p_eff * b_ref / (2.0 * safe_speed)
            yaw_hat = q * b_ref / (2.0 * safe_speed)
            pitch_hat = r * c_ref / (2.0 * safe_speed)

            cy = cy_beta * beta

            # Strictly orthogonal 3D wind-axis force triad:
            #   e_D = -v_hat,  e_L = (-vy/v_xy, vx/v_xy, 0),  e_Y = v_hat x e_L (normalized)
            # Guarantees F_body . v_body = -drag_n * speed <= 0 at arbitrary 3D (alpha, beta).
            lift_n = xp.where(moving, q_dyn * s_ref * cl, 0.0)
            drag_n = xp.where(moving, q_dyn * s_ref * cd, 0.0)
            side_n = xp.where(moving, q_dyn * s_ref * cy, 0.0)

            vhx = vx / safe_speed
            vhy = vy / safe_speed
            vhz = vz / safe_speed

            v_xy = xp.sqrt(vx * vx + vy * vy)
            has_xy = v_xy > 1e-6
            safe_vxy = xp.where(has_xy, v_xy, 1.0)
            lx = xp.where(has_xy, -vy / safe_vxy, 0.0)
            ly = xp.where(has_xy, vx / safe_vxy, 1.0)
            # e_Y = v_hat x (lx, ly, 0) = (-vhz * ly, vhz * lx, vhx * ly - vhy * lx)
            sy_x = -vhz * ly
            sy_y = vhz * lx
            sy_z = vhx * ly - vhy * lx
            sy_norm = xp.maximum(xp.sqrt(sy_x * sy_x + sy_y * sy_y + sy_z * sy_z), 1.0e-9)
            sy_x = xp.where(has_xy, sy_x / sy_norm, 0.0)
            sy_y = xp.where(has_xy, sy_y / sy_norm, 0.0)
            sy_z = xp.where(has_xy, sy_z / sy_norm, 0.0)

            fbx = -drag_n * vhx + lift_n * lx + side_n * sy_x
            fby = -drag_n * vhy + lift_n * ly + side_n * sy_y
            fbz = -drag_n * vhz + side_n * sy_z

            # Exact body-frame alpha_dot = (-vx * dv_by + vy * dv_bx) / (vx^2 + vy^2) for unsteady downwash lag
            abx = fbx / m - r10 * self.g
            aby = fby / m - r11 * self.g
            dv_bx = abx + r * vy - q * vz
            dv_by = aby + p * vz - r * vx
            vxy_sq = xp.maximum(vx * vx + vy * vy, 0.25)
            alpha_dot = xp.where(moving, xp.minimum(xp.maximum((-vx * dv_by + vy * dv_bx) / vxy_sq, -25.0), 25.0), 0.0)
            alpha_dot_hat = alpha_dot * c_ref / (2.0 * safe_speed)

            # Analytical roll-yaw cross-coupling in (+X fwd, +Y up, +Z right) body frame
            cl_r_term = -0.25 * cl * yaw_hat
            cn_p_term = 0.125 * cl * p_hat
            cm = cm_static + cm_q_arr * pitch_hat + cm_adot_arr * alpha_dot_hat
            c_roll = cl_roll0 + cl_beta * beta + cl_p_arr * p_hat + cl_r_term
            c_yaw = cn_yaw0 + cn_beta * beta + cn_r_arr * yaw_hat + cn_p_term

            # f_world = R @ f_body
            fwx = r00 * fbx + r01 * fby + r02 * fbz
            fwy = r10 * fbx + r11 * fby + r12 * fbz
            fwz = r20 * fbx + r21 * fby + r22 * fbz

            tx = xp.where(moving, q_dyn * s_ref * b_ref * c_roll, 0.0)
            ty = xp.where(moving, q_dyn * s_ref * b_ref * c_yaw, 0.0)
            tz = xp.where(moving, q_dyn * s_ref * c_ref * cm, 0.0)

            # Full 3x3 Euler rigid-body equations: I * d(omega)/dt = tau - omega x (I * omega)
            hx = I_mat[:, 0, 0] * p + I_mat[:, 0, 1] * q + I_mat[:, 0, 2] * r
            hy = I_mat[:, 1, 0] * p + I_mat[:, 1, 1] * q + I_mat[:, 1, 2] * r
            hz = I_mat[:, 2, 0] * p + I_mat[:, 2, 1] * q + I_mat[:, 2, 2] * r

            rhs_x = tx - (q * hz - r * hy)
            rhs_y = ty - (r * hx - p * hz)
            rhs_z = tz - (p * hy - q * hx)

            dp = I_inv[:, 0, 0] * rhs_x + I_inv[:, 0, 1] * rhs_y + I_inv[:, 0, 2] * rhs_z
            dq = I_inv[:, 1, 0] * rhs_x + I_inv[:, 1, 1] * rhs_y + I_inv[:, 1, 2] * rhs_z
            dr = I_inv[:, 2, 0] * rhs_x + I_inv[:, 2, 1] * rhs_y + I_inv[:, 2, 2] * rhs_z

            d = xp.empty_like(state)
            d[:, 0:3] = vel
            d[:, 3] = fwx / m
            d[:, 4] = fwy / m - self.g
            d[:, 5] = fwz / m
            d[:, 6] = dqw
            d[:, 7] = dqx
            d[:, 8] = dqy
            d[:, 9] = dqz
            d[:, 10] = dp
            d[:, 11] = dq
            d[:, 12] = dr
            return d, cl / xp.maximum(cd, 1e-6), alpha, vx

        active = xp.ones(B, dtype=bool)
        flight_t = xp.zeros(B, dtype=xp.float64)
        max_alt = xp.asarray(alts, dtype=xp.float64)
        max_roll = xp.abs(xp.asarray(rolls, dtype=xp.float64))
        steady_steps = xp.zeros(B, dtype=xp.int64)
        steady_ld_sum = xp.zeros(B, dtype=xp.float64)
        skim_steps = xp.zeros(B, dtype=xp.int64)
        total_steps = xp.zeros(B, dtype=xp.int64)
        landed = xp.zeros(B, dtype=bool)
        crashed = xp.zeros(B, dtype=bool)
        diverged = xp.zeros(B, dtype=bool)

        deg_per_rad = 180.0 / math.pi
        # Dryden spatial turbulence length scales [m] for indoor/low-altitude paper airplanes
        L_u = 3.0
        L_vw = 1.5
        zero_roll_gust = xp.zeros(B, dtype=xp.float64)
        q_eff_c = 0.25 * self.rho * s_ref
        lam_dt_coeff_arr = xp.maximum(xp.maximum(xp.maximum(xp.maximum(q_eff_c * (b_ref * b_ref) * xp.abs(cl_p_arr) * xp.abs(I_inv[:, 0, 0]), q_eff_c * (c_ref * c_ref) * (xp.abs(cm_q_arr) + xp.abs(cm_adot_arr)) * xp.abs(I_inv[:, 2, 2])), q_eff_c * (b_ref * b_ref) * xp.abs(cn_r_arr) * xp.abs(I_inv[:, 1, 1])), (0.5 * self.rho * s_ref) * (xp.maximum(xp.abs(cl_alpha), 2.0) + cd0 + 2.0) / m), xp.maximum(xp.sqrt(0.5 * self.rho * s_ref * c_ref * xp.abs(cm_alpha) * xp.abs(I_inv[:, 2, 2])), xp.sqrt(0.5 * self.rho * s_ref * b_ref * xp.abs(cn_beta) * xp.abs(I_inv[:, 1, 1])))) * dt
        orig_idx = np.arange(B, dtype=np.intp)
        compacted = False

        max_wind_speed = max((math.hypot(float(w[0]), float(w[1]), float(w[2])) for w in winds), default=0.0)
        max_gust_amp = max((float(g_v) for g_v in gusts), default=0.0)
        v_air_upper = 80.0 + max_wind_speed + 6.0 * max_gust_amp
        all_nsub_one = bool(float(self.backend.to_numpy(xp.max(lam_dt_coeff_arr))) * v_air_upper <= 1.5)
        sync_stride = 64 if self.backend.is_gpu else 1
        for step_idx in range(steps):
            if step_idx % sync_stride == 0 and not bool(xp.any(active)):
                break
            if not self.backend.is_gpu and int(np.count_nonzero(active)) < int(0.75 * len(active)):
                if not compacted:
                    out_y, out_t, out_max_alt, out_max_roll, out_steady, out_ld_sum, out_skim, out_tot, out_land, out_crash, out_div, compacted = y.copy(), flight_t.copy(), max_alt.copy(), max_roll.copy(), steady_steps.copy(), steady_ld_sum.copy(), skim_steps.copy(), total_steps.copy(), landed.copy(), crashed.copy(), diverged.copy(), True
                else:
                    di = orig_idx[~active]
                    if len(di):
                        out_y[di], out_t[di], out_max_alt[di], out_max_roll[di], out_steady[di], out_ld_sum[di], out_skim[di], out_tot[di], out_land[di], out_crash[di], out_div[di] = y[~active], flight_t[~active], max_alt[~active], max_roll[~active], steady_steps[~active], steady_ld_sum[~active], skim_steps[~active], total_steps[~active], landed[~active], crashed[~active], diverged[~active]
                k = active
                orig_idx, y, base_wind, gust_amp, gust_s1, gust_s2, gust_state, roll_gust_state, zero_roll_gust = orig_idx[k], y[k], base_wind[k], gust_amp[k], gust_s1[k], gust_s2[k], gust_state[k], roll_gust_state[k], zero_roll_gust[k]
                m, s_ref, c_ref, b_ref, cl0, cl_alpha, cm0, cm_alpha, cd0, induced_k, cl_max, a_stall, cl_roll0, cn_yaw0, polhamus_kv, polhamus_cm_arr = m[k], s_ref[k], c_ref[k], b_ref[k], cl0[k], cl_alpha[k], cm0[k], cm_alpha[k], cd0[k], induced_k[k], cl_max[k], a_stall[k], cl_roll0[k], cn_yaw0[k], polhamus_kv[k], polhamus_cm_arr[k]
                cm_q_arr, cm_adot_arr, cl_p_arr, cn_r_arr, ref_speed_arr, cd0_re_exp_arr, cl_beta, cn_beta, cy_beta, I_mat, I_inv, inv_stall_span, x_ac_rel, sm_post, lam_dt_coeff_arr = cm_q_arr[k], cm_adot_arr[k], cl_p_arr[k], cn_r_arr[k], ref_speed_arr[k], cd0_re_exp_arr[k], cl_beta[k], cn_beta[k], cy_beta[k], I_mat[k], I_inv[k], inv_stall_span[k], x_ac_rel[k], sm_post[k], lam_dt_coeff_arr[k]
                flight_t, max_alt, max_roll, steady_steps, steady_ld_sum, skim_steps, total_steps, active, landed, crashed, diverged = flight_t[k], max_alt[k], max_roll[k], steady_steps[k], steady_ld_sum[k], skim_steps[k], total_steps[k], active[k], landed[k], crashed[k], diverged[k]

            if noise_all is not None:
                n_step = noise_all[step_idx, orig_idx] if compacted else noise_all[step_idx]
                v_air = xp.maximum(xp.sqrt(xp.sum((y[:, 3:6] - base_wind) ** 2, axis=1)), 1.5)
                tau_u = xp.maximum(L_u / v_air, 4.0 * dt)
                tau_vw = xp.maximum(L_vw / v_air, 4.0 * dt)
                # Longitudinal u: 1st-order Dryden filter
                dec_u = xp.exp(-dt / tau_u)
                sig_u = xp.sqrt(xp.maximum(1.0 - dec_u * dec_u, 0.0))
                gust_state[:, 0] = dec_u * gust_state[:, 0] + sig_u * gust_amp * n_step[:, 0]
                # Vertical & lateral (v, w): exact 2nd-order Dryden shaping filter with numerator zero
                dec_vw = xp.exp(-dt / tau_vw)
                sig_vw = xp.sqrt(xp.maximum(1.0 - dec_vw * dec_vw, 0.0))
                for ax in (1, 2):
                    gust_s1[:, ax] = dec_vw * gust_s1[:, ax] + sig_vw * gust_amp * n_step[:, ax]
                    gust_s2[:, ax] = dec_vw * gust_s2[:, ax] + (1.0 - dec_vw) * gust_s1[:, ax]
                    gust_state[:, ax] = dryden_c1 * gust_s1[:, ax] + dryden_c2 * gust_s2[:, ax]
                # Decorrelated spanwise roll-gust channel (isotropic turbulence: <w_g * dw_g/dz> = 0)
                roll_gust_state = dec_vw * roll_gust_state + sig_vw * gust_amp * n_step[:, 3]
                roll_gust = 0.25 * roll_gust_state / L_vw
            else:
                roll_gust = zero_roll_gust

            wind_now = base_wind + gust_state

            # Adaptive RK4 sub-stepping using precomputed rotational + translational stiffness coefficient
            if all_nsub_one:
                max_n_sub = 1
                sub_dt_col = dt
            else:
                v_air_now = xp.sqrt(xp.sum((y[:, 3:6] - wind_now) ** 2, axis=1))
                lam_dt = xp.where(active, lam_dt_coeff_arr * v_air_now, 0.0)
                n_sub_arr = _compute_n_sub_vectorized(xp, lam_dt)
                max_n_sub = int(self.backend.to_numpy(xp.max(n_sub_arr)))
                sub_dt_col = (dt / n_sub_arr.astype(xp.float64))[:, None]

            y_cur = y
            k1, ld1, alpha1, vx1 = deriv_batch(y_cur, wind_now, roll_gust)
            for sub_idx in range(max_n_sub):
                if sub_idx > 0:
                    k1, _, _, _ = deriv_batch(y_cur, wind_now, roll_gust)
                k2, _, _, _ = deriv_batch(y_cur + 0.5 * sub_dt_col * k1, wind_now, roll_gust)
                k3, _, _, _ = deriv_batch(y_cur + 0.5 * sub_dt_col * k2, wind_now, roll_gust)
                k4, _, _, _ = deriv_batch(y_cur + sub_dt_col * k3, wind_now, roll_gust)
                y_step = y_cur + (sub_dt_col / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                q_n = xp.maximum(xp.sqrt(xp.sum(y_step[:, 6:10] ** 2, axis=1, keepdims=True)), 1.0e-12)
                y_step[:, 6:10] = y_step[:, 6:10] / q_n
                y_cur = y_step if sub_idx == 0 else xp.where((n_sub_arr > sub_idx)[:, None], y_step, y_cur)
            y_next = y_cur

            v_norm = xp.sqrt(xp.sum(y_next[:, 3:6] ** 2, axis=1))
            w_norm = xp.sqrt(xp.sum(y_next[:, 10:13] ** 2, axis=1))
            finite_ok = xp.all(xp.isfinite(y_next), axis=1)
            bad_now = active & ((~finite_ok) | (v_norm > 80.0) | (w_norm > 90.0))
            diverged = diverged | bad_now
            still_ok = active & (~bad_now)

            y = xp.where(still_ok[:, None], y_next, y)
            flight_t = xp.where(still_ok, flight_t + dt, flight_t)
            total_steps = xp.where(still_ok, total_steps + 1, total_steps)

            alt = y[:, 1]
            max_alt = xp.where(still_ok, xp.maximum(max_alt, alt), max_alt)

            # Extract Euler roll & pitch cleanly from unit quaternion (no gimbal singularity)
            qw_s, qx_s, qy_s, qz_s = y[:, 6], y[:, 7], y[:, 8], y[:, 9]
            r10_s = 2.0 * (qx_s * qy_s + qw_s * qz_s)
            r11_s = 1.0 - 2.0 * (qx_s * qx_s + qz_s * qz_s)
            r12_s = 2.0 * (qy_s * qz_s - qw_s * qx_s)
            roll_rad = xp.arctan2(-r12_s, r11_s)
            pitch_rad = xp.arcsin(xp.minimum(xp.maximum(r10_s, -1.0), 1.0))

            roll_deg = xp.abs(roll_rad) * deg_per_rad
            max_roll = xp.where(still_ok, xp.maximum(max_roll, roll_deg), max_roll)

            pitch_deg = xp.abs(pitch_rad) * deg_per_rad
            is_steady = still_ok & (xp.abs(alpha1) * deg_per_rad < 15.0) & (roll_deg < 35.0) & (pitch_deg < 35.0) & (vx1 > 1.0)
            steady_steps = xp.where(is_steady, steady_steps + 1, steady_steps)
            steady_ld_sum = xp.where(is_steady, steady_ld_sum + xp.minimum(xp.maximum(ld1, 0.0), 25.0), steady_ld_sum)
            skim_steps = xp.where(still_ok & (alt < 0.15), skim_steps + 1, skim_steps)

            hit_ground = still_ok & (alt <= 0.0)
            is_crash = hit_ground & ((v_norm > 20.0) | (pitch_deg > 45.0) | (roll_deg > 85.0) | (y[:, 4] < -4.0))
            is_land = hit_ground & (~is_crash)
            crashed = crashed | is_crash
            landed = landed | is_land
            y[:, 1] = xp.where(hit_ground, 0.0, y[:, 1])

            active = still_ok & (~hit_ground)

        if compacted:
            out_y[orig_idx], out_t[orig_idx], out_max_alt[orig_idx], out_max_roll[orig_idx], out_steady[orig_idx], out_ld_sum[orig_idx], out_skim[orig_idx], out_tot[orig_idx], out_land[orig_idx], out_crash[orig_idx], out_div[orig_idx] = y, flight_t, max_alt, max_roll, steady_steps, steady_ld_sum, skim_steps, total_steps, landed, crashed, diverged
            y, flight_t, max_alt, max_roll, steady_steps, steady_ld_sum, skim_steps, total_steps, landed, crashed, diverged = out_y, out_t, out_max_alt, out_max_roll, out_steady, out_ld_sum, out_skim, out_tot, out_land, out_crash, out_div

        # Transfer final summary arrays back to host once
        y_h = self.backend.to_numpy(y)
        t_h = self.backend.to_numpy(flight_t)
        max_alt_h = self.backend.to_numpy(max_alt)
        max_roll_h = self.backend.to_numpy(max_roll)
        steady_h = self.backend.to_numpy(steady_steps)
        ld_sum_h = self.backend.to_numpy(steady_ld_sum)
        skim_h = self.backend.to_numpy(skim_steps)
        tot_h = np.maximum(self.backend.to_numpy(total_steps), 1)
        land_h = self.backend.to_numpy(landed)
        crash_h = self.backend.to_numpy(crashed)
        div_h = self.backend.to_numpy(diverged)

        summaries: List[FlightSummary] = []
        for i in range(B):
            dist = math.hypot(float(y_h[i, 0]), float(y_h[i, 2]))
            s_frac = float(steady_h[i]) / float(tot_h[i])
            skim_frac = float(skim_h[i]) / float(tot_h[i])
            roll_pen = max(0.0, 1.0 - float(max_roll_h[i]) / 90.0)
            raw_stab = 0.5 * float(sm_norm[i]) + 0.3 * s_frac + 0.2 * roll_pen
            stab = max(0.0, min(1.0, raw_stab)) if math.isfinite(raw_stab) else 0.0
            eff_ld = float(ld_sum_h[i]) / float(steady_h[i]) if steady_h[i] > 0 else 0.0
            st = "diverged" if div_h[i] else ("crashed" if crash_h[i] else ("landed" if land_h[i] else "timeout"))
            summaries.append(
                FlightSummary(
                    flight_time_s=float(t_h[i]),
                    distance_m=dist,
                    max_altitude_m=float(max_alt_h[i]),
                    max_ld_ratio=eff_ld,
                    steady_glide_fraction=s_frac,
                    stability=stab,
                    max_abs_roll_deg=float(max_roll_h[i]),
                    ground_skim_fraction=skim_frac,
                    landed=bool(land_h[i]),
                    crashed=bool(crash_h[i]),
                    diverged=bool(div_h[i]),
                    status=st,
                )
            )
        return summaries

    def _simulate_batch_c99(
        self, c99_fn: Any, B: int, steps: int, dt: float,
        masses_kg: Sequence[float], s_ref: np.ndarray, c_ref: np.ndarray, b_ref: np.ndarray,
        cl0: np.ndarray, cl_alpha: np.ndarray, cm0: np.ndarray, cm_alpha: np.ndarray,
        cd0: np.ndarray, induced_k: np.ndarray, cl_max: np.ndarray, a_stall: np.ndarray,
        cl_roll0: np.ndarray, cn_yaw0: np.ndarray, polhamus_kv: np.ndarray, polhamus_cm_arr: np.ndarray,
        cm_q_arr: np.ndarray, cm_adot_arr: np.ndarray, cl_p_arr: np.ndarray, cn_r_arr: np.ndarray,
        ref_speed_arr: np.ndarray, cd0_re_exp_arr: np.ndarray,
        cl_beta: np.ndarray, cn_beta: np.ndarray, cy_beta: np.ndarray, sm_norm: np.ndarray,
        I_mat_np: np.ndarray, I_inv_np: np.ndarray, y0_np: np.ndarray,
        winds: Sequence[Tuple[float, float, float]], gusts: Sequence[float], alts: Sequence[float], rolls: Sequence[float],
        gs1_np: np.ndarray, gs2_np: np.ndarray, gst_np: np.ndarray, rg_np: np.ndarray, noise_np: Optional[np.ndarray],
    ) -> List[FlightSummary]:
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)

        def _f64(arr: Any) -> np.ndarray:
            return np.ascontiguousarray(arr, dtype=np.float64)

        m_arr = _f64(masses_kg)
        sr_arr, cr_arr, br_arr = _f64(s_ref), _f64(c_ref), _f64(b_ref)
        cl0_a, cla_a, cm0_a, cma_a = _f64(cl0), _f64(cl_alpha), _f64(cm0), _f64(cm_alpha)
        cd0_a, ik_a, clm_a, ast_a = _f64(cd0), _f64(induced_k), _f64(cl_max), _f64(a_stall)
        clr_a, cny_a, pkv_a, pcm_a = _f64(cl_roll0), _f64(cn_yaw0), _f64(polhamus_kv), _f64(polhamus_cm_arr)
        cmq_a, cmad_a, clp_a, cnr_a = _f64(cm_q_arr), _f64(cm_adot_arr), _f64(cl_p_arr), _f64(cn_r_arr)
        rv_a, cd0e_a = _f64(ref_speed_arr), _f64(cd0_re_exp_arr)
        clb_a, cnb_a, cyb_a, smn_a = _f64(cl_beta), _f64(cn_beta), _f64(cy_beta), _f64(sm_norm)
        im_a, ii_a, y0_a = _f64(I_mat_np), _f64(I_inv_np), _f64(y0_np)
        w_a, g_a, al_a, ro_a = _f64(winds), _f64(gusts), _f64(alts), _f64(rolls)
        gs1_a, gs2_a, gst_a, rg_a = _f64(gs1_np), _f64(gs2_np), _f64(gst_np), _f64(rg_np)
        has_gust = 1 if noise_np is not None else 0
        ns_a = _f64(noise_np) if noise_np is not None else None

        out_ft = np.empty(B, dtype=np.float64)
        out_dist = np.empty(B, dtype=np.float64)
        out_ma = np.empty(B, dtype=np.float64)
        out_ld = np.empty(B, dtype=np.float64)
        out_sf = np.empty(B, dtype=np.float64)
        out_st = np.empty(B, dtype=np.float64)
        out_mr = np.empty(B, dtype=np.float64)
        out_sk = np.empty(B, dtype=np.float64)
        out_fl = np.empty(B, dtype=np.int32)

        c99_fn(
            int(B), int(steps), float(dt), float(self.rho), float(self.g), int(has_gust),
            m_arr.ctypes.data_as(c_dp), sr_arr.ctypes.data_as(c_dp), cr_arr.ctypes.data_as(c_dp), br_arr.ctypes.data_as(c_dp),
            cl0_a.ctypes.data_as(c_dp), cla_a.ctypes.data_as(c_dp), cm0_a.ctypes.data_as(c_dp), cma_a.ctypes.data_as(c_dp),
            cd0_a.ctypes.data_as(c_dp), ik_a.ctypes.data_as(c_dp), clm_a.ctypes.data_as(c_dp), ast_a.ctypes.data_as(c_dp),
            clr_a.ctypes.data_as(c_dp), cny_a.ctypes.data_as(c_dp), pkv_a.ctypes.data_as(c_dp), pcm_a.ctypes.data_as(c_dp),
            cmq_a.ctypes.data_as(c_dp), cmad_a.ctypes.data_as(c_dp), clp_a.ctypes.data_as(c_dp), cnr_a.ctypes.data_as(c_dp),
            rv_a.ctypes.data_as(c_dp), cd0e_a.ctypes.data_as(c_dp),
            clb_a.ctypes.data_as(c_dp), cnb_a.ctypes.data_as(c_dp), cyb_a.ctypes.data_as(c_dp), smn_a.ctypes.data_as(c_dp),
            im_a.ctypes.data_as(c_dp), ii_a.ctypes.data_as(c_dp),
            y0_a.ctypes.data_as(c_dp), w_a.ctypes.data_as(c_dp), g_a.ctypes.data_as(c_dp), al_a.ctypes.data_as(c_dp), ro_a.ctypes.data_as(c_dp),
            gs1_a.ctypes.data_as(c_dp), gs2_a.ctypes.data_as(c_dp), gst_a.ctypes.data_as(c_dp), rg_a.ctypes.data_as(c_dp),
            ns_a.ctypes.data_as(c_dp) if ns_a is not None else ctypes.cast(0, c_dp),
            out_ft.ctypes.data_as(c_dp), out_dist.ctypes.data_as(c_dp), out_ma.ctypes.data_as(c_dp), out_ld.ctypes.data_as(c_dp),
            out_sf.ctypes.data_as(c_dp), out_st.ctypes.data_as(c_dp), out_mr.ctypes.data_as(c_dp), out_sk.ctypes.data_as(c_dp),
            out_fl.ctypes.data_as(c_ip),
        )
        summaries: List[FlightSummary] = []
        for i in range(B):
            fl = int(out_fl[i])
            landed = bool(fl & 1)
            crashed = bool(fl & 2)
            diverged = bool(fl & 4)
            st = "diverged" if diverged else ("crashed" if crashed else ("landed" if landed else "timeout"))
            summaries.append(FlightSummary(
                flight_time_s=float(out_ft[i]),
                distance_m=float(out_dist[i]),
                max_altitude_m=float(out_ma[i]),
                max_ld_ratio=float(out_ld[i]),
                steady_glide_fraction=float(out_sf[i]),
                stability=float(out_st[i]),
                max_abs_roll_deg=float(out_mr[i]),
                ground_skim_fraction=float(out_sk[i]),
                landed=landed,
                crashed=crashed,
                diverged=diverged,
                status=st,
            ))
        return summaries

    def _simulate_batch_cpu_scalar(self, B: int, steps: int, dt: float, polars: Sequence[VLMPolar], masses_kg: Sequence[float], cl_beta_list: Sequence[float], I_mat_np: np.ndarray, I_inv_np: np.ndarray, y0_np: np.ndarray, winds: Sequence[Tuple[float, float, float]], gusts: Sequence[float], alts: Sequence[float], rolls: Sequence[float], sm_norm: np.ndarray, gs1_np: np.ndarray, gs2_np: np.ndarray, gst_np: np.ndarray, rg_np: np.ndarray, noise_np: Optional[np.ndarray]) -> List[FlightSummary]:
        sqrt, sin, cos, tan, atan2, asin, exp, ceil, isfinite, isnan, fabs = math.sqrt, math.sin, math.cos, math.tan, math.atan2, math.asin, math.exp, math.ceil, math.isfinite, math.isnan, math.fabs
        rho, g, deg_per_rad, d_c1, d_c2 = self.rho, self.g, 180.0 / math.pi, math.sqrt(1.5), (1.0 - math.sqrt(3.0)) / math.sqrt(2.0)
        summaries: List[FlightSummary] = []
        noise_list = noise_np.tolist() if noise_np is not None else None
        for i in range(B):
            pol, Im, Ii = polars[i], I_mat_np[i], I_inv_np[i]
            inv_m, s_ref, c_ref, b_ref = 1.0 / max(float(masses_kg[i]), 1e-4), float(pol.ref_area_m2), float(pol.ref_chord_m), float(pol.ref_span_m)
            cl0, cl_a, cd0, ind_k, cm0, cm_a, cl_mx, a_st = float(pol.cl0), float(pol.cl_alpha), float(pol.cd0), float(pol.induced_k), float(pol.cm0), float(pol.cm_alpha), float(pol.cl_max), math.radians(float(pol.stall_alpha_deg))
            cl_mx_nan = isnan(cl_mx)
            cl_cap = cl_mx if cl_mx_nan else (0.0 if cl_mx < 0.0 else cl_mx)
            neg_cl_cap = -cl_cap
            cl_pl_2 = min(1.0, max(cl_mx, 0.0) * (0.85 / 0.769800358919501)) * 2.0
            inv_st = 1.0 / max(math.radians(45.0) - a_st, 1e-6)
            pkv, pcm = float(getattr(pol, "polhamus_kv", 0.0)), float(getattr(pol, "polhamus_cm_coeff", 0.08))
            ref_v, cd0_e = max(float(getattr(pol, "ref_speed_mps", 8.0)), 1.5), float(getattr(pol, "cd0_re_exp", 0.35))
            cl_p, cm_q, cm_ad, cn_r = float(getattr(pol, "cl_p", -0.50)), float(getattr(pol, "cm_q", -0.95)), float(getattr(pol, "cm_alpha_dot", -0.20)), float(getattr(pol, "cn_r", -0.22))
            cl_b, cn_b, cy_b, cl_r0, cn_y0 = float(cl_beta_list[i]), float(pol.cn_beta), float(pol.cy_beta), float(pol.cl_roll0), float(pol.cn_yaw0)
            x_ac = cm_a / max(cl_a, 0.2)
            x_ac_pcm = x_ac + pcm
            sm_raw = -x_ac / 0.18
            sm_p = 0.0 if cm_a >= 0.0 else (0.0 if sm_raw < 0.0 else (1.0 if sm_raw > 1.0 else sm_raw))
            cm_pl_c = -0.35 * sm_p
            half_rho_s, half_b, half_c = 0.5 * rho * s_ref, 0.5 * b_ref, 0.5 * c_ref
            im00, im01, im02, im10, im11, im12, im20, im21, im22 = float(Im[0, 0]), float(Im[0, 1]), float(Im[0, 2]), float(Im[1, 0]), float(Im[1, 1]), float(Im[1, 2]), float(Im[2, 0]), float(Im[2, 1]), float(Im[2, 2])
            ii00, ii01, ii02, ii10, ii11, ii12, ii20, ii21, ii22 = float(Ii[0, 0]), float(Ii[0, 1]), float(Ii[0, 2]), float(Ii[1, 0]), float(Ii[1, 1]), float(Ii[1, 2]), float(Ii[2, 0]), float(Ii[2, 1]), float(Ii[2, 2])
            lp_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cl_p) * fabs(ii00)
            lq_c = 0.25 * rho * s_ref * c_ref * c_ref * (fabs(cm_q) + fabs(cm_ad)) * fabs(ii22)
            lr_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cn_r) * fabs(ii11)
            wp_c = half_rho_s * c_ref * fabs(cm_a) * fabs(ii22)
            wy_c = half_rho_s * b_ref * fabs(cn_b) * fabs(ii11)
            lv_c = half_rho_s * ((float("nan") if isnan(cl_a) else (fabs(cl_a) if fabs(cl_a) > 2.0 else 2.0)) + cd0 + 2.0) * inv_m
            stiff_k = (
                (float("nan") if (isnan(lp_c) or isnan(lq_c) or isnan(lr_c) or isnan(lv_c) or isnan(wp_c) or isnan(wy_c)) else float("inf"))
                if not isfinite(lp_c * 0.0 + lq_c * 0.0 + lr_c * 0.0 + lv_c * 0.0 + wp_c * 0.0 + wy_c * 0.0)
                else max(lp_c, lq_c, lr_c, lv_c, sqrt(wp_c), sqrt(wy_c)) * dt
            )
            y0i = y0_np[i]
            px, py, pz, vwx, vwy, vwz, qw, qx, qy, qz, p, q, r = float(y0i[0]), float(y0i[1]), float(y0i[2]), float(y0i[3]), float(y0i[4]), float(y0i[5]), float(y0i[6]), float(y0i[7]), float(y0i[8]), float(y0i[9]), float(y0i[10]), float(y0i[11]), float(y0i[12])
            bwx, bwy, bwz, g_amp = float(winds[i][0]), float(winds[i][1]), float(winds[i][2]), float(gusts[i])
            gs1_y, gs1_z, gs2_y, gs2_z = float(gs1_np[i, 1]), float(gs1_np[i, 2]), float(gs2_np[i, 1]), float(gs2_np[i, 2])
            gx, gy, gz, rg_s = float(gst_np[i, 0]), float(gst_np[i, 1]), float(gst_np[i, 2]), float(rg_np[i])
            flight_t, max_alt, max_roll, steady_s, steady_ld, skim_s, tot_s, landed, crashed, diverged = 0.0, float(alts[i]), fabs(float(rolls[i])), 0, 0.0, 0, 0, False, False, False

            def _d(svx: float, svy: float, svz: float, sqw: float, sqx: float, sqy: float, sqz: float, sp: float, sq: float, sr: float, wx: float, wy: float, wz: float, rg: float) -> Tuple[float, ...]:
                qn = sqrt(sqw * sqw + sqx * sqx + sqy * sqy + sqz * sqz)
                inv_qn = 1.0 / (1.0e-12 if qn < 1.0e-12 else qn)
                nw, nx, ny, nz = sqw * inv_qn, sqx * inv_qn, sqy * inv_qn, sqz * inv_qn
                r00, r01, r02 = 1.0 - 2.0 * (ny * ny + nz * nz), 2.0 * (nx * ny - nw * nz), 2.0 * (nx * nz + nw * ny)
                r10, r11, r12 = 2.0 * (nx * ny + nw * nz), 1.0 - 2.0 * (nx * nx + nz * nz), 2.0 * (ny * nz - nw * nx)
                r20, r21, r22 = 2.0 * (nx * nz - nw * ny), 2.0 * (ny * nz + nw * nx), 1.0 - 2.0 * (nx * nx + ny * ny)
                vax, vay, vaz = svx - wx, svy - wy, svz - wz
                vx = r00 * vax + r10 * vay + r20 * vaz
                vy = r01 * vax + r11 * vay + r21 * vaz
                vz = r02 * vax + r12 * vay + r22 * vaz
                vxy2 = vx * vx + vy * vy
                spd = sqrt(vxy2 + vz * vz)
                mov = spd >= 0.15
                s_spd = spd if mov else 1.0
                inv_s = 1.0 / s_spd
                vx_s = vx if (fabs(vx) > 1e-6 or fabs(vy) > 1e-6) else 1e-6
                alpha = atan2(-vy, vx_s)
                b_arg = vz * inv_s
                beta = asin(-0.999 if b_arg < -0.999 else (0.999 if b_arg > 0.999 else b_arg))
                sa, ca = sin(alpha), cos(alpha)
                re_r = (ref_v / (1.5 if s_spd < 1.5 else s_spd)) ** cd0_e
                cd0_d = cd0 * (0.70 if re_r < 0.70 else (1.85 if re_r > 1.85 else re_r))
                ts = (fabs(alpha) - a_st) * inv_st
                # Inlined attached/post-stall blend preserving cl_max=NaN propagation & ISS-304/ISS-602 parity
                if not cl_mx_nan and ts >= 1.0 and isfinite(alpha):
                    cl = cl_pl_2 * sa * ca * fabs(ca)
                    cd_t = cd0_d + 2.0 * sa * sa
                    cm_st = cm_pl_c * sa
                else:
                    cl_lin = cl0 + cl_a * alpha
                    if cl_mx_nan:
                        cl_lin_eff = float("nan")
                        cl_a_ = float("nan")
                    else:
                        cl_lin_eff = neg_cl_cap if cl_lin < neg_cl_cap else (cl_cap if cl_lin > cl_cap else cl_lin)
                        cl_sum = cl_lin_eff + pkv * (sa * sa) * fabs(ca) * (1.0 if alpha >= 0.0 else -1.0)
                        cl_a_ = neg_cl_cap if cl_sum < neg_cl_cap else (cl_cap if cl_sum > cl_cap else cl_sum)
                    cl_v = cl_a_ - cl_lin_eff
                    cd_v = 0.0 if cl_v == 0.0 else fabs(cl_v * tan(-1.2 if alpha < -1.2 else (1.2 if alpha > 1.2 else alpha)))
                    cd_a_ = cd0_d + ind_k * (cl_lin_eff * cl_lin_eff) + cd_v
                    cm_a_ = cm0 + cm_a * alpha + x_ac_pcm * cl_v
                    if ts <= 0.0:
                        cl, cd_t, cm_st = cl_a_, cd_a_, cm_a_
                    else:
                        ws = ts * ts * (3.0 - 2.0 * ts)
                        omw = 1.0 - ws
                        cl = omw * cl_a_ + ws * (cl_pl_2 * sa * ca * fabs(ca))
                        cd_t = omw * cd_a_ + ws * (cd0_d + 2.0 * sa * sa)
                        cm_st = omw * cm_a_ + ws * (cm_pl_c * sa)
                cd = cd0_d if cd_t < cd0_d else cd_t
                if cd < 0.01:
                    cd = 0.01
                q_s = half_rho_s * spd * spd if mov else 0.0
                vhx, vhy, vhz = vx * inv_s, vy * inv_s, vz * inv_s
                vxy = sqrt(vxy2)
                if vxy > 1e-6:
                    inv_vxy = 1.0 / vxy
                    lx, ly = -vy * inv_vxy, vx * inv_vxy
                    sx, sy, sz = -vhz * ly, vhz * lx, vhx * ly - vhy * lx
                    sn = sqrt(sx * sx + sy * sy + sz * sz)
                    inv_sn = 1.0 / (1e-9 if sn < 1e-9 else sn)
                else:
                    lx, ly, sx, sy, sz, inv_sn = 0.0, 1.0, 0.0, 0.0, 0.0, 1.0
                cy_s = cy_b * beta * inv_sn
                fbx = q_s * (-cd * vhx + cl * lx + cy_s * sx)
                fby = q_s * (-cd * vhy + cl * ly + cy_s * sy)
                fbz = q_s * (-cd * vhz + cy_s * sz)
                p_hat, y_hat, pt_hat = (sp + rg) * half_b * inv_s, sq * half_b * inv_s, sr * half_c * inv_s
                if mov:
                    ad_r = (-vx * (fby * inv_m - r11 * g + sp * vz - sr * vx) + vy * (fbx * inv_m - r10 * g + sr * vy - sq * vz)) / (0.25 if vxy2 < 0.25 else vxy2)
                    ad_c = (-25.0 if ad_r < -25.0 else (25.0 if ad_r > 25.0 else ad_r)) * half_c * inv_s
                else:
                    ad_c = 0.0
                # Single H = I @ omega evaluation (eliminates duplicate 3x3 matvec)
                hx = im00 * sp + im01 * sq + im02 * sr
                hy = im10 * sp + im11 * sq + im12 * sr
                hz = im20 * sp + im21 * sq + im22 * sr
                rx = q_s * b_ref * (cl_r0 + cl_b * beta + cl_p * p_hat - 0.25 * cl * y_hat) - (sq * hz - sr * hy)
                ry = q_s * b_ref * (cn_y0 + cn_b * beta + cn_r * y_hat + 0.125 * cl * p_hat) - (sr * hx - sp * hz)
                rz = q_s * c_ref * (cm_st + cm_q * pt_hat + cm_ad * ad_c) - (sp * hy - sq * hx)
                return (
                    svx, svy, svz,
                    (r00 * fbx + r01 * fby + r02 * fbz) * inv_m,
                    (r10 * fbx + r11 * fby + r12 * fbz) * inv_m - g,
                    (r20 * fbx + r21 * fby + r22 * fbz) * inv_m,
                    0.5 * (-nx * sp - ny * sq - nz * sr),
                    0.5 * (nw * sp + ny * sr - nz * sq),
                    0.5 * (nw * sq - nx * sr + nz * sp),
                    0.5 * (nw * sr + nx * sq - ny * sp),
                    ii00 * rx + ii01 * ry + ii02 * rz,
                    ii10 * rx + ii11 * ry + ii12 * rz,
                    ii20 * rx + ii21 * ry + ii22 * rz,
                    cl / (1e-6 if cd < 1e-6 else cd), alpha, vx,
                )

            for step_idx in range(steps):
                rg = 0.0
                if noise_list is not None:
                    ni = noise_list[step_idx][i]
                    dvx_g, dvy_g, dvz_g = vwx - bwx, vwy - bwy, vwz - bwz
                    va_g = sqrt(dvx_g * dvx_g + dvy_g * dvy_g + dvz_g * dvz_g)
                    va_gs = 1.5 if va_g < 1.5 else va_g
                    t_u = 3.0 / va_gs
                    t_vw = 1.5 / va_gs
                    du = exp(-dt / (4.0 * dt if t_u < 4.0 * dt else t_u))
                    dvw = exp(-dt / (4.0 * dt if t_vw < 4.0 * dt else t_vw))
                    s_du = sqrt(0.0 if 1.0 - du * du < 0.0 else 1.0 - du * du) * g_amp
                    s_dvw = sqrt(0.0 if 1.0 - dvw * dvw < 0.0 else 1.0 - dvw * dvw) * g_amp
                    gx = du * gx + s_du * ni[0]
                    gs1_y = dvw * gs1_y + s_dvw * ni[1]
                    gs1_z = dvw * gs1_z + s_dvw * ni[2]
                    rg_s = dvw * rg_s + s_dvw * ni[3]
                    gs2_y = dvw * gs2_y + (1.0 - dvw) * gs1_y
                    gs2_z = dvw * gs2_z + (1.0 - dvw) * gs1_z
                    rg = 0.25 * rg_s / 1.5
                    gy = d_c1 * gs1_y + d_c2 * gs2_y
                    gz = d_c1 * gs1_z + d_c2 * gs2_z
                wx, wy, wz = bwx + gx, bwy + gy, bwz + gz
                dvx_n, dvy_n, dvz_n = vwx - wx, vwy - wy, vwz - wz
                va_n = sqrt(dvx_n * dvx_n + dvy_n * dvy_n + dvz_n * dvz_n)
                l_dt = stiff_k * va_n
                n_sub = 1 if l_dt <= 1.5 else (128 if l_dt >= 192.0 else (2 if isnan(l_dt) else max(2, min(128, ceil(l_dt / 1.5)))))
                sdt, h, c6, ld1, alpha1, vx1, px0, pz0 = dt / float(n_sub), 0.5 * dt / float(n_sub), dt / (6.0 * float(n_sub)), 0.0, 0.0, 0.0, px, pz
                for sub_idx in range(n_sub):
                    k1 = _d(vwx, vwy, vwz, qw, qx, qy, qz, p, q, r, wx, wy, wz, rg)
                    k2 = _d(vwx + h * k1[3], vwy + h * k1[4], vwz + h * k1[5], qw + h * k1[6], qx + h * k1[7], qy + h * k1[8], qz + h * k1[9], p + h * k1[10], q + h * k1[11], r + h * k1[12], wx, wy, wz, rg)
                    k3 = _d(vwx + h * k2[3], vwy + h * k2[4], vwz + h * k2[5], qw + h * k2[6], qx + h * k2[7], qy + h * k2[8], qz + h * k2[9], p + h * k2[10], q + h * k2[11], r + h * k2[12], wx, wy, wz, rg)
                    k4 = _d(vwx + sdt * k3[3], vwy + sdt * k3[4], vwz + sdt * k3[5], qw + sdt * k3[6], qx + sdt * k3[7], qy + sdt * k3[8], qz + sdt * k3[9], p + sdt * k3[10], q + sdt * k3[11], r + sdt * k3[12], wx, wy, wz, rg)
                    if sub_idx == 0:
                        ld1, alpha1, vx1 = k1[13], k1[14], k1[15]
                    px += c6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                    py += c6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                    pz += c6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
                    vwx += c6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
                    vwy += c6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
                    vwz += c6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
                    qw += c6 * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6])
                    qx += c6 * (k1[7] + 2.0 * k2[7] + 2.0 * k3[7] + k4[7])
                    qy += c6 * (k1[8] + 2.0 * k2[8] + 2.0 * k3[8] + k4[8])
                    qz += c6 * (k1[9] + 2.0 * k2[9] + 2.0 * k3[9] + k4[9])
                    p += c6 * (k1[10] + 2.0 * k2[10] + 2.0 * k3[10] + k4[10])
                    q += c6 * (k1[11] + 2.0 * k2[11] + 2.0 * k3[11] + k4[11])
                    r += c6 * (k1[12] + 2.0 * k2[12] + 2.0 * k3[12] + k4[12])
                    qn2 = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                    inv_qn2 = 1.0 / (1.0e-12 if qn2 < 1.0e-12 else qn2)
                    qw, qx, qy, qz = qw * inv_qn2, qx * inv_qn2, qy * inv_qn2, qz * inv_qn2
                if not (
                    isfinite(px) and isfinite(py) and isfinite(pz)
                    and isfinite(vwx) and isfinite(vwy) and isfinite(vwz)
                    and isfinite(qw) and isfinite(qx) and isfinite(qy) and isfinite(qz)
                    and isfinite(p) and isfinite(q) and isfinite(r)
                ) or (vn := sqrt(vwx * vwx + vwy * vwy + vwz * vwz)) > 80.0 or sqrt(p * p + q * q + r * r) > 90.0:
                    diverged, px, pz = True, px0, pz0
                    break
                flight_t, tot_s, max_alt, r10s, r11s, r12s = flight_t + dt, tot_s + 1, (py if py > max_alt else max_alt), 2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)
                r_deg, p_deg = fabs(atan2(-r12s, r11s)) * deg_per_rad, fabs(asin(-1.0 if r10s < -1.0 else (1.0 if r10s > 1.0 else r10s))) * deg_per_rad
                max_roll, skim_s, steady_s, steady_ld = (r_deg if r_deg > max_roll else max_roll), skim_s + (1 if py < 0.15 else 0), steady_s + (1 if (is_st := fabs(alpha1) * deg_per_rad < 15.0 and r_deg < 35.0 and p_deg < 35.0 and vx1 > 1.0) else 0), steady_ld + ((0.0 if ld1 < 0.0 else (25.0 if ld1 > 25.0 else ld1)) if is_st else 0.0)
                if py <= 0.0:
                    crashed, landed, py = (vn > 20.0 or p_deg > 45.0 or r_deg > 85.0 or vwy < -4.0), not (vn > 20.0 or p_deg > 45.0 or r_deg > 85.0 or vwy < -4.0), 0.0
                    break
            summaries.append(FlightSummary(flight_time_s=flight_t, distance_m=math.hypot(px, pz), max_altitude_m=max_alt, max_ld_ratio=(steady_ld / steady_s if steady_s > 0 else 0.0), steady_glide_fraction=steady_s / float(tot_s or 1), stability=(max(0.0, min(1.0, _rs)) if isfinite(_rs := 0.5 * float(sm_norm[i]) + 0.3 * (steady_s / float(tot_s or 1)) + 0.2 * max(0.0, 1.0 - max_roll / 90.0)) else 0.0), max_abs_roll_deg=max_roll, ground_skim_fraction=skim_s / float(tot_s or 1), landed=landed, crashed=crashed, diverged=diverged, status=("diverged" if diverged else ("crashed" if crashed else ("landed" if landed else "timeout")))))
        return summaries

    def simulate(
        self,
        polar: VLMPolar,
        mass_kg: float,
        launch_speed_mps: float,
        launch_pitch_deg: float = 0.0,
        launch_roll_deg: float = 0.0,
        launch_yaw_deg: float = 0.0,
        launch_altitude_m: float = 1.5,
        duration_s: float = 6.0,
        dt: float = 0.002,
        wind_mps: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        gust_intensity: float = 0.0,
        seed: int = 42,
        inertia_kg_m2: Optional[Tuple[float, float, float]] = None,
        inertia_products_kg_m2: Optional[Tuple[float, float, float]] = None,
    ) -> FlightSummary:
        """Single-trajectory wrapper delegating to vectorized ``simulate_batch``."""
        return self.simulate_batch(
            polars=[polar],
            masses_kg=[mass_kg],
            launch_speeds_mps=[launch_speed_mps],
            launch_pitches_deg=[launch_pitch_deg],
            launch_rolls_deg=[launch_roll_deg],
            launch_yaws_deg=[launch_yaw_deg],
            launch_altitudes_m=[launch_altitude_m],
            duration_s=duration_s,
            dt=dt,
            winds_mps=[wind_mps],
            gust_intensities=[gust_intensity],
            seeds=[seed],
            inertias_kg_m2=[inertia_kg_m2] if inertia_kg_m2 is not None else None,
            inertia_products_kg_m2=[inertia_products_kg_m2] if inertia_products_kg_m2 is not None else None,
        )[0]
