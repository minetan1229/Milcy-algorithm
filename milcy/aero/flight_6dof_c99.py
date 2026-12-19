"""Optional on-demand C99 ctypes accelerator for CPU scalar 6DoF RK4 trajectories (Issues #103, #109).

Compiles a self-contained C99 shared library on first use with ``-ffp-contract=off`` and
``-fno-fast-math`` so floating-point contraction cannot cause cross-platform ULP drift vs
the Pure Python scalar kernel. Automatically falls back to Pure Python (returns ``None``)
whenever a C compiler is unavailable, compilation fails, or ``MILCY_DISABLE_C99_6DOF=1`` is set.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from milcy.aero.vlm import VLMPolar

C99_COMPILE_FLAGS: Tuple[str, ...] = (
    "-O3",
    "-std=c99",
    "-ffp-contract=off",
    "-fno-fast-math",
)

_C99_RK4_SOURCE = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define MILCY_EXPORT __declspec(dllexport)
#else
#define MILCY_EXPORT
#endif

static inline double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

typedef struct {
    double inv_m, s_ref, c_ref, b_ref;
    double cl0, cl_a, cd0, ind_k, cm0, cm_a;
    double cl_cap, neg_cl_cap, cl_pl_2, a_st, inv_st;
    double pkv, ref_v, cd0_e, cd0_l, cd0_rf, cd0_co;
    double cl_p, cm_q, cm_ad, cn_r, cl_b, cn_b, cy_b, cl_r0, cn_y0;
    double x_ac_pcm, cm_pl_c, half_rho_s, half_b, half_c, stiff_k;
    double im00, im01, im02, im10, im11, im12, im20, im21, im22;
    double ii00, ii01, ii02, ii10, ii11, ii12, ii20, ii21, ii22;
    double inv_my, m_over_my;
    double f_inv_v2, f_cd0_d, f_clb_d, f_indk_d;
    int cl_mx_nan;
    int has_cd0_c;
} TrajParams;

static inline void deriv_scalar(
    const TrajParams *tp,
    double g,
    double svx, double svy, double svz,
    double sqw, double sqx, double sqy, double sqz,
    double sp, double sq, double sr,
    double wx, double wy, double wz, double rg,
    double k_out[16]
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
    double beta = asin(clamp_d(vz * inv_s, -0.999, 0.999));
    double sa = sin(alpha), ca = cos(alpha);

    double v_r = tp->ref_v / (s_spd < 1.5 ? 1.5 : s_spd);
    double re_r = pow(v_r, tp->cd0_e);
    double s_e = clamp_d(re_r, 0.70, 1.85);
    double cd0_d;
    if (tp->has_cd0_c) {
        double s_l = clamp_d(sqrt(v_r), 0.70, 1.85);
        cd0_d = tp->cd0_l * s_l + tp->cd0_rf * s_e + tp->cd0_co;
        if (cd0_d < 0.008) cd0_d = 0.008;
    } else {
        cd0_d = tp->cd0 * s_e;
    }
    double ind_k_e = tp->ind_k;
    double cl_b_e = tp->cl_b;
    if (tp->f_inv_v2 > 0.0) {
        double fq_s = mov ? (spd * spd * tp->f_inv_v2) : 0.0;
        if (fq_s > 1.5) fq_s = 1.5;
        cd0_d += fq_s * tp->f_cd0_d;
        ind_k_e = tp->ind_k + fq_s * tp->f_indk_d;
        cl_b_e = clamp_d(tp->cl_b + fq_s * tp->f_clb_d, -0.60, 0.20);
    }

    double ts = (fabs(alpha) - tp->a_st) * tp->inv_st;
    double cl, cd_t, cm_st;
    if (!tp->cl_mx_nan && ts >= 1.0 && isfinite(alpha)) {
        cl = tp->cl_pl_2 * sa * ca * fabs(ca);
        cd_t = cd0_d + 2.0 * sa * sa;
        cm_st = tp->cm_pl_c * sa;
    } else {
        double cl_lin = tp->cl0 + tp->cl_a * alpha;
        double cl_lin_eff, cl_a_;
        if (tp->cl_mx_nan) {
            cl_lin_eff = NAN;
            cl_a_ = NAN;
        } else {
            cl_lin_eff = clamp_d(cl_lin, tp->neg_cl_cap, tp->cl_cap);
            double cl_sum = cl_lin_eff + tp->pkv * (sa * sa) * fabs(ca) * (alpha >= 0.0 ? 1.0 : -1.0);
            cl_a_ = clamp_d(cl_sum, tp->neg_cl_cap, tp->cl_cap);
        }
        double cl_v = cl_a_ - cl_lin_eff;
        double cd_v = (cl_v == 0.0) ? 0.0 : fabs(cl_v * tan(clamp_d(alpha, -1.2, 1.2)));
        double cd_a_ = cd0_d + ind_k_e * (cl_lin_eff * cl_lin_eff) + cd_v;
        double cm_a_ = tp->cm0 + tp->cm_a * alpha + tp->x_ac_pcm * cl_v;
        if (ts <= 0.0) {
            cl = cl_a_;
            cd_t = cd_a_;
            cm_st = cm_a_;
        } else {
            double ws = ts * ts * (3.0 - 2.0 * ts);
            double omw = 1.0 - ws;
            cl = omw * cl_a_ + ws * (tp->cl_pl_2 * sa * ca * fabs(ca));
            cd_t = omw * cd_a_ + ws * (cd0_d + 2.0 * sa * sa);
            cm_st = omw * cm_a_ + ws * (tp->cm_pl_c * sa);
        }
    }

    double cd = (cd_t < cd0_d) ? cd0_d : cd_t;
    if (cd < 0.01) cd = 0.01;

    double q_s = mov ? (tp->half_rho_s * spd * spd) : 0.0;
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
        lx = 0.0; ly = 1.0; sx = 0.0; sy = 0.0; sz = 1.0; inv_sn = 1.0;
    }

    double cy_s = tp->cy_b * beta * inv_sn;
    double fbx = q_s * (-cd * vhx + cl * lx + cy_s * sx);
    double fby = q_s * (-cd * vhy + cl * ly + cy_s * sy);
    double fbz = q_s * (-cd * vhz + cy_s * sz);

    int has_am = (tp->inv_my != tp->inv_m);
    double ma_c = has_am ? (1.0 / tp->inv_my - 1.0 / tp->inv_m) : 0.0;
    double fbx_e = has_am ? (fbx + ma_c * sr * vy) : fbx;
    double fby_e = has_am ? (fby + ma_c * (sr * vx - sp * vz)) : fby;
    double fbz_e = has_am ? (fbz - ma_c * sp * vy) : fbz;

    double p_hat = (sp + rg) * tp->half_b * inv_s;
    double y_hat = sq * tp->half_b * inv_s;
    double pt_hat = sr * tp->half_c * inv_s;
    double ad_c;
    if (mov) {
        double denom = (vxy2 < 0.25) ? 0.25 : vxy2;
        double ad_r = (
            -vx * (fby_e * tp->inv_my - tp->m_over_my * r11 * g + sp * vz - sr * vx)
            + vy * (fbx_e * tp->inv_m - r10 * g + sr * vy - sq * vz)
        ) / denom;
        ad_c = clamp_d(ad_r, -25.0, 25.0) * tp->half_c * inv_s;
    } else {
        ad_c = 0.0;
    }

    double hx = tp->im00 * sp + tp->im01 * sq + tp->im02 * sr;
    double hy = tp->im10 * sp + tp->im11 * sq + tp->im12 * sr;
    double hz = tp->im20 * sp + tp->im21 * sq + tp->im22 * sr;

    double rx = q_s * tp->b_ref * (tp->cl_r0 + cl_b_e * beta + tp->cl_p * p_hat - 0.25 * cl * y_hat) - (sq * hz - sr * hy);
    double ry = q_s * tp->b_ref * (tp->cn_y0 + tp->cn_b * beta + tp->cn_r * y_hat + 0.125 * cl * p_hat) - (sr * hx - sp * hz);
    double rz = q_s * tp->c_ref * (cm_st + tp->cm_q * pt_hat + tp->cm_ad * ad_c) - (sp * hy - sq * hx);

    k_out[0] = svx;
    k_out[1] = svy;
    k_out[2] = svz;
    double gyc = (1.0 - tp->m_over_my) * g * r11;
    k_out[3] = has_am ? (r00 * fbx_e * tp->inv_m + r01 * fby_e * tp->inv_my + r02 * fbz_e * tp->inv_m + r01 * gyc) : (r00 * fbx + r01 * fby + r02 * fbz) * tp->inv_m;
    k_out[4] = has_am ? (r10 * fbx_e * tp->inv_m + r11 * fby_e * tp->inv_my + r12 * fbz_e * tp->inv_m - g + r11 * gyc) : (r10 * fbx + r11 * fby + r12 * fbz) * tp->inv_m - g;
    k_out[5] = has_am ? (r20 * fbx_e * tp->inv_m + r21 * fby_e * tp->inv_my + r22 * fbz_e * tp->inv_m + r21 * gyc) : (r20 * fbx + r21 * fby + r22 * fbz) * tp->inv_m;
    k_out[6] = 0.5 * (-nx * sp - ny * sq - nz * sr);
    k_out[7] = 0.5 * (nw * sp + ny * sr - nz * sq);
    k_out[8] = 0.5 * (nw * sq - nx * sr + nz * sp);
    k_out[9] = 0.5 * (nw * sr + nx * sq - ny * sp);
    k_out[10] = tp->ii00 * rx + tp->ii01 * ry + tp->ii02 * rz;
    k_out[11] = tp->ii10 * rx + tp->ii11 * ry + tp->ii12 * rz;
    k_out[12] = tp->ii20 * rx + tp->ii21 * ry + tp->ii22 * rz;
    k_out[13] = cl / (cd < 1.0e-6 ? 1.0e-6 : cd);
    k_out[14] = alpha;
    k_out[15] = vx;
}

MILCY_EXPORT void simulate_batch_rk4_c99(
    int B,
    int steps,
    double dt,
    double g,
    const double *params_flat,
    const int32_t *flags_flat,
    const double *y0_flat,
    const double *gust_flat,
    const double *noise_flat,
    double *out_f,
    int32_t *out_i
) {
    const double deg_per_rad = 180.0 / 3.14159265358979323846;
    const double d_c1 = sqrt(1.5);
    const double d_c2 = (1.0 - sqrt(3.0)) / sqrt(2.0);

    for (int i = 0; i < B; ++i) {
        const double *pr = params_flat + (size_t)i * 60;
        const int32_t *fl = flags_flat + (size_t)i * 2;
        TrajParams tp;
        tp.inv_m = pr[0]; tp.s_ref = pr[1]; tp.c_ref = pr[2]; tp.b_ref = pr[3];
        tp.cl0 = pr[4]; tp.cl_a = pr[5]; tp.cd0 = pr[6]; tp.ind_k = pr[7];
        tp.cm0 = pr[8]; tp.cm_a = pr[9];
        tp.cl_cap = pr[10]; tp.neg_cl_cap = pr[11]; tp.cl_pl_2 = pr[12];
        tp.a_st = pr[13]; tp.inv_st = pr[14];
        tp.pkv = pr[15]; tp.ref_v = pr[16]; tp.cd0_e = pr[17];
        tp.cd0_l = pr[18]; tp.cd0_rf = pr[19]; tp.cd0_co = pr[20];
        tp.cl_p = pr[21]; tp.cm_q = pr[22]; tp.cm_ad = pr[23]; tp.cn_r = pr[24];
        tp.cl_b = pr[25]; tp.cn_b = pr[26]; tp.cy_b = pr[27];
        tp.cl_r0 = pr[28]; tp.cn_y0 = pr[29];
        tp.x_ac_pcm = pr[30]; tp.cm_pl_c = pr[31];
        tp.half_rho_s = pr[32]; tp.half_b = pr[33]; tp.half_c = pr[34]; tp.stiff_k = pr[35];
        tp.im00 = pr[36]; tp.im01 = pr[37]; tp.im02 = pr[38];
        tp.im10 = pr[39]; tp.im11 = pr[40]; tp.im12 = pr[41];
        tp.im20 = pr[42]; tp.im21 = pr[43]; tp.im22 = pr[44];
        tp.ii00 = pr[45]; tp.ii01 = pr[46]; tp.ii02 = pr[47];
        tp.ii10 = pr[48]; tp.ii11 = pr[49]; tp.ii12 = pr[50];
        tp.ii20 = pr[51]; tp.ii21 = pr[52]; tp.ii22 = pr[53];
        tp.inv_my = pr[54]; tp.m_over_my = pr[55];
        tp.f_inv_v2 = pr[56]; tp.f_cd0_d = pr[57]; tp.f_clb_d = pr[58]; tp.f_indk_d = pr[59];
        tp.cl_mx_nan = (int)fl[0];
        tp.has_cd0_c = (int)fl[1];

        const double *y0 = y0_flat + (size_t)i * 13;
        double px = y0[0], py = y0[1], pz = y0[2];
        double vwx = y0[3], vwy = y0[4], vwz = y0[5];
        double qw = y0[6], qx = y0[7], qy = y0[8], qz = y0[9];
        double p = y0[10], q = y0[11], r = y0[12];

        const double *gi = gust_flat + (size_t)i * 14;
        double bwx = gi[0], bwy = gi[1], bwz = gi[2], g_amp = gi[3];
        double gs1_y = gi[4], gs1_z = gi[5], gs2_y = gi[6], gs2_z = gi[7];
        double gx = gi[8], gy = gi[9], gz = gi[10], rg_s = gi[11];
        double max_alt = gi[12], max_roll = gi[13];

        double flight_t = 0.0, steady_ld = 0.0;
        int32_t steady_s = 0, skim_s = 0, tot_s = 0;
        int32_t landed = 0, crashed = 0, diverged = 0;

        double k1[16], k2[16], k3[16], k4[16];

        for (int step_idx = 0; step_idx < steps; ++step_idx) {
            double rg = 0.0;
            if (noise_flat != NULL) {
                const double *ni = noise_flat + ((size_t)step_idx * (size_t)B + (size_t)i) * 4;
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
            double l_dt = tp.stiff_k * va_n;
            int n_sub;
            if (l_dt <= 1.5) {
                n_sub = 1;
            } else if (l_dt >= 192.0) {
                n_sub = 128;
            } else if (isnan(l_dt)) {
                n_sub = 2;
            } else {
                int c = (int)ceil(l_dt / 1.5);
                n_sub = c < 2 ? 2 : (c > 128 ? 128 : c);
            }
            double sdt = dt / (double)n_sub;
            double h = 0.5 * dt / (double)n_sub;
            double c6 = dt / (6.0 * (double)n_sub);
            double ld1 = 0.0, alpha1 = 0.0, vx1 = 0.0;
            double px0 = px, pz0 = pz;

            for (int sub_idx = 0; sub_idx < n_sub; ++sub_idx) {
                deriv_scalar(&tp, g, vwx, vwy, vwz, qw, qx, qy, qz, p, q, r, wx, wy, wz, rg, k1);
                deriv_scalar(&tp, g, vwx + h * k1[3], vwy + h * k1[4], vwz + h * k1[5],
                             qw + h * k1[6], qx + h * k1[7], qy + h * k1[8], qz + h * k1[9],
                             p + h * k1[10], q + h * k1[11], r + h * k1[12], wx, wy, wz, rg, k2);
                deriv_scalar(&tp, g, vwx + h * k2[3], vwy + h * k2[4], vwz + h * k2[5],
                             qw + h * k2[6], qx + h * k2[7], qy + h * k2[8], qz + h * k2[9],
                             p + h * k2[10], q + h * k2[11], r + h * k2[12], wx, wy, wz, rg, k3);
                deriv_scalar(&tp, g, vwx + sdt * k3[3], vwy + sdt * k3[4], vwz + sdt * k3[5],
                             qw + sdt * k3[6], qx + sdt * k3[7], qy + sdt * k3[8], qz + sdt * k3[9],
                             p + sdt * k3[10], q + sdt * k3[11], r + sdt * k3[12], wx, wy, wz, rg, k4);
                if (sub_idx == 0) {
                    ld1 = k1[13];
                    alpha1 = k1[14];
                    vx1 = k1[15];
                }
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
            double p_deg = fabs(asin(clamp_d(r10s, -1.0, 1.0))) * deg_per_rad;
            if (r_deg > max_roll) max_roll = r_deg;
            if (py < 0.15) skim_s += 1;
            int is_st = (fabs(alpha1) * deg_per_rad < 15.0 && r_deg < 35.0 && p_deg < 35.0 && vx1 > 1.0);
            if (is_st) {
                steady_s += 1;
                steady_ld += clamp_d(ld1, 0.0, 25.0);
            }
            if (py <= 0.0) {
                int is_crash = (vn > 20.0 || p_deg > 45.0 || r_deg > 85.0 || vwy < -4.0);
                crashed = is_crash ? 1 : 0;
                landed = is_crash ? 0 : 1;
                py = 0.0;
                break;
            }
        }

        double *of = out_f + (size_t)i * 6;
        of[0] = flight_t;
        of[1] = px;
        of[2] = pz;
        of[3] = max_alt;
        of[4] = max_roll;
        of[5] = steady_ld;

        int32_t *oi = out_i + (size_t)i * 6;
        oi[0] = steady_s;
        oi[1] = skim_s;
        oi[2] = tot_s;
        oi[3] = landed;
        oi[4] = crashed;
        oi[5] = diverged;
    }
}
"""

_KERNEL_LOCK = threading.Lock()
_KERNEL_CACHE: Dict[str, Optional[ctypes.CDLL]] = {}


def _shared_lib_suffix() -> str:
    if sys.platform == "win32":
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _find_compiler(compiler: Optional[str] = None) -> Optional[str]:
    if compiler is not None:
        return shutil.which(compiler)
    env_cc = os.environ.get("MILCY_C99_CC") or os.environ.get("CC")
    candidates = ([env_cc] if env_cc else []) + ["cc", "gcc", "clang"]
    for cand in candidates:
        if cand:
            resolved = shutil.which(cand)
            if resolved:
                return resolved
    return None


def _build_compile_command(cc_path: str, src_path: Path, lib_path: Path) -> List[str]:
    cmd = [cc_path, *C99_COMPILE_FLAGS]
    if sys.platform != "win32":
        cmd.append("-fPIC")
    cmd.extend(["-shared", str(src_path), "-o", str(lib_path)])
    if sys.platform != "win32":
        cmd.append("-lm")
    return cmd


def get_c99_rk4_kernel(
    *,
    compiler: Optional[str] = None,
    force_rebuild: bool = False,
) -> Optional[ctypes.CDLL]:
    """Build (on demand) and load the optional C99 6DoF RK4 shared library, or return None on fallback."""
    if os.environ.get("MILCY_DISABLE_C99_6DOF") == "1":
        return None
    cache_key = compiler or "__default__"
    with _KERNEL_LOCK:
        if not force_rebuild and cache_key in _KERNEL_CACHE:
            return _KERNEL_CACHE[cache_key]

        cc_path = _find_compiler(compiler)
        if not cc_path:
            _KERNEL_CACHE[cache_key] = None
            return None

        digest = hashlib.sha256(
            f"{sys.platform}|{cc_path}|{' '.join(C99_COMPILE_FLAGS)}|{_C99_RK4_SOURCE}".encode("utf-8")
        ).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / "milcy_c99_cache"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            lib_path = cache_dir / f"libmilcy_rk4_{digest}{_shared_lib_suffix()}"
            if force_rebuild or not lib_path.exists():
                pid = os.getpid()
                src_path = cache_dir / f"milcy_rk4_{digest}_{pid}.c"
                tmp_lib = cache_dir / f"libmilcy_rk4_{digest}_{pid}{_shared_lib_suffix()}"
                src_path.write_text(_C99_RK4_SOURCE, encoding="utf-8")
                cmd = _build_compile_command(cc_path, src_path, tmp_lib)
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
                try:
                    src_path.unlink(missing_ok=True)
                except OSError:
                    pass
                if proc.returncode != 0 or not tmp_lib.exists():
                    try:
                        tmp_lib.unlink(missing_ok=True)
                    except OSError:
                        pass
                    _KERNEL_CACHE[cache_key] = None
                    return None
                os.replace(tmp_lib, lib_path)

            lib = ctypes.CDLL(str(lib_path))
            c_d_ptr = ctypes.POINTER(ctypes.c_double)
            c_i_ptr = ctypes.POINTER(ctypes.c_int32)
            fn = lib.simulate_batch_rk4_c99
            fn.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_double,
                c_d_ptr,
                c_i_ptr,
                c_d_ptr,
                c_d_ptr,
                c_d_ptr,
                c_d_ptr,
                c_i_ptr,
            ]
            fn.restype = None
            _KERNEL_CACHE[cache_key] = lib
            return lib
        except Exception:
            _KERNEL_CACHE[cache_key] = None
            return None


def run_c99_scalar_batch(
    *,
    B: int,
    steps: int,
    dt: float,
    rho: float,
    g: float,
    polars: Sequence[VLMPolar],
    masses_kg: Sequence[float],
    cl_beta_list: Sequence[float],
    I_mat_np: np.ndarray,
    I_inv_np: np.ndarray,
    y0_np: np.ndarray,
    winds: Sequence[Tuple[float, float, float]],
    gusts: Sequence[float],
    alts: Sequence[float],
    rolls: Sequence[float],
    gs1_np: np.ndarray,
    gs2_np: np.ndarray,
    gst_np: np.ndarray,
    rg_np: np.ndarray,
    noise_np: Optional[np.ndarray],
    compiler: Optional[str] = None,
    enable_added_mass: bool = False,
    flex_np: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Execute the batch of scalar RK4 trajectories in C99; returns (out_f, out_i) or None if unavailable."""
    lib = get_c99_rk4_kernel(compiler=compiler)
    if lib is None:
        return None

    isfinite, isnan, fabs, sqrt = math.isfinite, math.isnan, math.fabs, math.sqrt
    params = np.empty((B, 60), dtype=np.float64)
    flags = np.empty((B, 2), dtype=np.int32)
    gust_arr = np.empty((B, 14), dtype=np.float64)

    from milcy.aero.flight_6dof import _resolve_cd0_components, compute_low_ar_added_mass_inertia
    for i in range(B):
        pol, Im, Ii = polars[i], I_mat_np[i], I_inv_np[i]
        m_i = max(float(masses_kg[i]), 1e-4)
        inv_m, s_ref, c_ref, b_ref = 1.0 / m_i, float(pol.ref_area_m2), float(pol.ref_chord_m), float(pol.ref_span_m)
        inv_my = 1.0 / (m_i + (compute_low_ar_added_mass_inertia(rho, s_ref, c_ref, b_ref)[0] if enable_added_mass else 0.0))
        m_over_my = m_i * inv_my
        cl0, cl_a, cd0, ind_k = float(pol.cl0), float(pol.cl_alpha), float(pol.cd0), float(pol.induced_k)
        cm0, cm_a, cl_mx = float(pol.cm0), float(pol.cm_alpha), float(pol.cl_max)
        a_st = math.radians(float(pol.stall_alpha_deg))
        cl_mx_nan = isnan(cl_mx)
        cl_cap = cl_mx if cl_mx_nan else (0.0 if cl_mx < 0.0 else cl_mx)
        neg_cl_cap = -cl_cap
        cl_pl_2 = min(1.0, max(cl_mx, 0.0) * (0.85 / 0.769800358919501)) * 2.0
        inv_st = 1.0 / max(math.radians(45.0) - a_st, 1e-6)
        pkv = float(getattr(pol, "polhamus_kv", 0.0))
        pcm = float(getattr(pol, "polhamus_cm_coeff", 0.08))
        ref_v = max(float(getattr(pol, "ref_speed_mps", 8.0)), 1.5)
        cd0_e = float(getattr(pol, "cd0_re_exp", 0.35))

        has_cd0_c, cd0_l, cd0_rf, cd0_co = _resolve_cd0_components(pol)
        cl_p = float(getattr(pol, "cl_p", -0.50))
        cm_q = float(getattr(pol, "cm_q", -0.95))
        cm_ad = float(getattr(pol, "cm_alpha_dot", -0.20))
        cn_r = float(getattr(pol, "cn_r", -0.22))
        cl_b = float(cl_beta_list[i])
        cn_b, cy_b, cl_r0, cn_y0 = float(pol.cn_beta), float(pol.cy_beta), float(pol.cl_roll0), float(pol.cn_yaw0)
        x_ac = cm_a / max(cl_a, 0.2)
        x_ac_pcm = x_ac + pcm
        sm_raw = -x_ac / 0.18
        sm_p = 0.0 if cm_a >= 0.0 else (0.0 if sm_raw < 0.0 else (1.0 if sm_raw > 1.0 else sm_raw))
        cm_pl_c = -0.35 * sm_p
        half_rho_s, half_b, half_c = 0.5 * rho * s_ref, 0.5 * b_ref, 0.5 * c_ref

        im00, im01, im02 = float(Im[0, 0]), float(Im[0, 1]), float(Im[0, 2])
        im10, im11, im12 = float(Im[1, 0]), float(Im[1, 1]), float(Im[1, 2])
        im20, im21, im22 = float(Im[2, 0]), float(Im[2, 1]), float(Im[2, 2])
        ii00, ii01, ii02 = float(Ii[0, 0]), float(Ii[0, 1]), float(Ii[0, 2])
        ii10, ii11, ii12 = float(Ii[1, 0]), float(Ii[1, 1]), float(Ii[1, 2])
        ii20, ii21, ii22 = float(Ii[2, 0]), float(Ii[2, 1]), float(Ii[2, 2])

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

        params[i] = (
            inv_m, s_ref, c_ref, b_ref,
            cl0, cl_a, cd0, ind_k, cm0, cm_a,
            cl_cap, neg_cl_cap, cl_pl_2, a_st, inv_st,
            pkv, ref_v, cd0_e, cd0_l, cd0_rf, cd0_co,
            cl_p, cm_q, cm_ad, cn_r, cl_b, cn_b, cy_b, cl_r0, cn_y0,
            x_ac_pcm, cm_pl_c, half_rho_s, half_b, half_c, stiff_k,
            im00, im01, im02, im10, im11, im12, im20, im21, im22,
            ii00, ii01, ii02, ii10, ii11, ii12, ii20, ii21, ii22, inv_my, m_over_my,
            float(flex_np[i, 0]) if flex_np is not None else 0.0,
            float(flex_np[i, 1]) if flex_np is not None else 0.0,
            float(flex_np[i, 2]) if flex_np is not None else 0.0,
            float(flex_np[i, 3]) if flex_np is not None else 0.0,
        )
        flags[i, 0] = 1 if cl_mx_nan else 0
        flags[i, 1] = 1 if has_cd0_c else 0
        gust_arr[i] = (
            float(winds[i][0]), float(winds[i][1]), float(winds[i][2]), float(gusts[i]),
            float(gs1_np[i, 1]), float(gs1_np[i, 2]), float(gs2_np[i, 1]), float(gs2_np[i, 2]),
            float(gst_np[i, 0]), float(gst_np[i, 1]), float(gst_np[i, 2]), float(rg_np[i]),
            float(alts[i]), fabs(float(rolls[i])),
        )

    y0_c = np.ascontiguousarray(y0_np, dtype=np.float64)
    noise_c = np.ascontiguousarray(noise_np, dtype=np.float64) if noise_np is not None else None
    out_f = np.empty((B, 6), dtype=np.float64)
    out_i = np.empty((B, 6), dtype=np.int32)

    c_d_ptr = ctypes.POINTER(ctypes.c_double)
    c_i_ptr = ctypes.POINTER(ctypes.c_int32)
    lib.simulate_batch_rk4_c99(
        int(B),
        int(steps),
        float(dt),
        float(g),
        params.ctypes.data_as(c_d_ptr),
        flags.ctypes.data_as(c_i_ptr),
        y0_c.ctypes.data_as(c_d_ptr),
        gust_arr.ctypes.data_as(c_d_ptr),
        noise_c.ctypes.data_as(c_d_ptr) if noise_c is not None else ctypes.cast(0, c_d_ptr),
        out_f.ctypes.data_as(c_d_ptr),
        out_i.ctypes.data_as(c_i_ptr),
    )
    return out_f, out_i
