"""Optional C99 ctypes accelerator for CPU batch 6-DoF RK4 integration.

Compiles a self-contained C99 shared library on first use (cached by SHA-256 of
source + compile flags) with strict IEEE-754 semantics (``-fno-fast-math``,
``-ffp-contract=off``) and explicit NaN-preserving comparisons (no ``fmax``/``fmin``).
Falls back silently to ``None`` if ``gcc`` is unavailable or compilation fails.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from milcy.aero.vlm import VLMPolar

_COMPILE_FLAGS: Tuple[str, ...] = (
    "-O3",
    "-std=c99",
    "-shared",
    "-fPIC",
    "-fno-fast-math",
    "-ffp-contract=off",
)

_C99_SOURCE = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline double clamp_nan(double x, double lo, double hi) {
    if (isnan(x)) return x;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline double max_nan(double a, double b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return (a > b) ? a : b;
}

typedef struct {
    double inv_m, s_ref, c_ref, b_ref;
    double cl0, cl_a, cd0, ind_k, cm0, cm_a, cl_mx, a_st;
    int cl_mx_nan;
    double cl_cap, neg_cl_cap, cl_pl_2, inv_st;
    double pkv, pcm, ref_v, cd0_e;
    int has_cd0_c;
    double cd0_l, cd0_rf, cd0_co;
    double cl_p, cm_q, cm_ad, cn_r;
    double cl_b, cn_b, cy_b, cl_r0, cn_y0;
    double x_ac_pcm, cm_pl_c;
    double half_rho_s, half_b, half_c;
    double rho, g;
    double im[9];
    double ii[9];
} PolarCtx;

static inline void eval_deriv(
    const PolarCtx *c,
    double svx, double svy, double svz,
    double sqw, double sqx, double sqy, double sqz,
    double sp, double sq, double sr,
    double wx, double wy, double wz, double rg,
    double out[16]
) {
    double qn = sqrt(sqw * sqw + sqx * sqx + sqy * sqy + sqz * sqz);
    double inv_qn = 1.0 / ((qn < 1.0e-12) ? 1.0e-12 : qn);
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
    double beta = asin(clamp_nan(vz * inv_s, -0.999, 0.999));

    double sa = sin(alpha), ca = cos(alpha);
    double v_r = c->ref_v / ((s_spd < 1.5) ? 1.5 : s_spd);
    double re_r = pow(v_r, c->cd0_e);
    double s_e = clamp_nan(re_r, 0.70, 1.85);
    double cd0_d;
    if (c->has_cd0_c) {
        double s_l = clamp_nan(sqrt(v_r), 0.70, 1.85);
        cd0_d = c->cd0_l * s_l + c->cd0_rf * s_e + c->cd0_co;
        if (cd0_d < 0.008) cd0_d = 0.008;
    } else {
        cd0_d = c->cd0 * s_e;
    }

    double ts = (fabs(alpha) - c->a_st) * c->inv_st;
    double cl, cd_t, cm_st;
    if (!c->cl_mx_nan && ts >= 1.0 && isfinite(alpha)) {
        cl = c->cl_pl_2 * sa * ca * fabs(ca);
        cd_t = cd0_d + 2.0 * sa * sa;
        cm_st = c->cm_pl_c * sa;
    } else {
        double cl_lin = c->cl0 + c->cl_a * alpha;
        double cl_lin_eff, cl_a_;
        if (c->cl_mx_nan) {
            cl_lin_eff = NAN;
            cl_a_ = NAN;
        } else {
            cl_lin_eff = clamp_nan(cl_lin, c->neg_cl_cap, c->cl_cap);
            double cl_sum = cl_lin_eff + c->pkv * (sa * sa) * fabs(ca) * ((alpha >= 0.0) ? 1.0 : -1.0);
            cl_a_ = clamp_nan(cl_sum, c->neg_cl_cap, c->cl_cap);
        }
        double cl_v = cl_a_ - cl_lin_eff;
        double cd_v = (cl_v == 0.0) ? 0.0 : fabs(cl_v * tan(clamp_nan(alpha, -1.2, 1.2)));
        double cd_a_ = cd0_d + c->ind_k * (cl_lin_eff * cl_lin_eff) + cd_v;
        double cm_a_ = c->cm0 + c->cm_a * alpha + c->x_ac_pcm * cl_v;
        if (ts <= 0.0) {
            cl = cl_a_;
            cd_t = cd_a_;
            cm_st = cm_a_;
        } else {
            double ws = ts * ts * (3.0 - 2.0 * ts);
            double omw = 1.0 - ws;
            cl = omw * cl_a_ + ws * (c->cl_pl_2 * sa * ca * fabs(ca));
            cd_t = omw * cd_a_ + ws * (cd0_d + 2.0 * sa * sa);
            cm_st = omw * cm_a_ + ws * (c->cm_pl_c * sa);
        }
    }

    double cd = max_nan(max_nan(cd_t, cd0_d), 0.01);
    double q_s = mov ? (c->half_rho_s * spd * spd) : 0.0;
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
        inv_sn = 1.0 / ((sn < 1.0e-9) ? 1.0e-9 : sn);
    } else {
        lx = 0.0; ly = 1.0; sx = 0.0; sy = 0.0; sz = 1.0; inv_sn = 1.0;
    }

    double cy_s = c->cy_b * beta * inv_sn;
    double fbx = q_s * (-cd * vhx + cl * lx + cy_s * sx);
    double fby = q_s * (-cd * vhy + cl * ly + cy_s * sy);
    double fbz = q_s * (-cd * vhz + cy_s * sz);

    double p_hat = (sp + rg) * c->half_b * inv_s;
    double y_hat = sq * c->half_b * inv_s;
    double pt_hat = sr * c->half_c * inv_s;
    double ad_c = 0.0;
    if (mov) {
        double denom = (vxy2 < 0.25) ? 0.25 : vxy2;
        double ad_r = (-vx * (fby * c->inv_m - r11 * c->g + sp * vz - sr * vx)
                     + vy * (fbx * c->inv_m - r10 * c->g + sr * vy - sq * vz)) / denom;
        ad_c = clamp_nan(ad_r, -25.0, 25.0) * c->half_c * inv_s;
    }

    double hx = c->im[0] * sp + c->im[1] * sq + c->im[2] * sr;
    double hy = c->im[3] * sp + c->im[4] * sq + c->im[5] * sr;
    double hz = c->im[6] * sp + c->im[7] * sq + c->im[8] * sr;

    double rx = q_s * c->b_ref * (c->cl_r0 + c->cl_b * beta + c->cl_p * p_hat - 0.25 * cl * y_hat) - (sq * hz - sr * hy);
    double ry = q_s * c->b_ref * (c->cn_y0 + c->cn_b * beta + c->cn_r * y_hat + 0.125 * cl * p_hat) - (sr * hx - sp * hz);
    double rz = q_s * c->c_ref * (cm_st + c->cm_q * pt_hat + c->cm_ad * ad_c) - (sp * hy - sq * hx);

    out[0] = svx;
    out[1] = svy;
    out[2] = svz;
    out[3] = (r00 * fbx + r01 * fby + r02 * fbz) * c->inv_m;
    out[4] = (r10 * fbx + r11 * fby + r12 * fbz) * c->inv_m - c->g;
    out[5] = (r20 * fbx + r21 * fby + r22 * fbz) * c->inv_m;
    out[6] = 0.5 * (-nx * sp - ny * sq - nz * sr);
    out[7] = 0.5 * (nw * sp + ny * sr - nz * sq);
    out[8] = 0.5 * (nw * sq - nx * sr + nz * sp);
    out[9] = 0.5 * (nw * sr + nx * sq - ny * sp);
    out[10] = c->ii[0] * rx + c->ii[1] * ry + c->ii[2] * rz;
    out[11] = c->ii[3] * rx + c->ii[4] * ry + c->ii[5] * rz;
    out[12] = c->ii[6] * rx + c->ii[7] * ry + c->ii[8] * rz;
    out[13] = cl / ((cd < 1.0e-6) ? 1.0e-6 : cd);
    out[14] = alpha;
    out[15] = vx;
}

void simulate_batch_rk4_c99(
    int32_t B,
    int32_t steps,
    double dt,
    double rho,
    double g,
    const double *params,
    const double *I_mat,
    const double *I_inv,
    const double *y0,
    const double *winds,
    const double *gusts,
    const double *alts,
    const double *rolls,
    const double *gs1_in,
    const double *gs2_in,
    const double *gst_in,
    const double *rg_in,
    const double *noise,
    int32_t has_noise,
    double *out_f64,
    int32_t *out_flags
) {
    const double pi = 3.14159265358979323846;
    const double deg_per_rad = 180.0 / pi;
    const double rad45 = 45.0 * pi / 180.0;
    const double d_c1 = sqrt(1.5);
    const double d_c2 = (1.0 - sqrt(3.0)) / sqrt(2.0);

    for (int32_t i = 0; i < B; ++i) {
        const double *pr = params + (size_t)i * 29;
        PolarCtx ctx;
        ctx.rho = rho;
        ctx.g = g;
        double mass_i = (pr[0] < 1.0e-4) ? 1.0e-4 : pr[0];
        ctx.inv_m = 1.0 / mass_i;
        ctx.s_ref = pr[1];
        ctx.c_ref = pr[2];
        ctx.b_ref = pr[3];
        ctx.cl0 = pr[4];
        ctx.cl_a = pr[5];
        ctx.cd0 = pr[6];
        ctx.ind_k = pr[7];
        ctx.cm0 = pr[8];
        ctx.cm_a = pr[9];
        ctx.cl_mx = pr[10];
        ctx.a_st = pr[11];
        ctx.cl_mx_nan = isnan(ctx.cl_mx) ? 1 : 0;
        ctx.cl_cap = ctx.cl_mx_nan ? ctx.cl_mx : ((ctx.cl_mx < 0.0) ? 0.0 : ctx.cl_mx);
        ctx.neg_cl_cap = -ctx.cl_cap;
        double cl_pl_raw = max_nan(ctx.cl_mx, 0.0) * (0.85 / 0.769800358919501);
        ctx.cl_pl_2 = ((cl_pl_raw > 1.0) ? 1.0 : cl_pl_raw) * 2.0;
        double st_span = rad45 - ctx.a_st;
        ctx.inv_st = 1.0 / ((st_span < 1.0e-6) ? 1.0e-6 : st_span);
        ctx.pkv = pr[12];
        ctx.pcm = pr[13];
        ctx.ref_v = (pr[14] < 1.5) ? 1.5 : pr[14];
        ctx.cd0_e = pr[15];
        ctx.has_cd0_c = (pr[16] > 0.5) ? 1 : 0;
        ctx.cd0_l = pr[17];
        ctx.cd0_rf = pr[18];
        ctx.cd0_co = pr[19];
        ctx.cl_p = pr[20];
        ctx.cm_q = pr[21];
        ctx.cm_ad = pr[22];
        ctx.cn_r = pr[23];
        ctx.cl_b = pr[24];
        ctx.cn_b = pr[25];
        ctx.cy_b = pr[26];
        ctx.cl_r0 = pr[27];
        ctx.cn_y0 = pr[28];

        double cl_a_safe = (ctx.cl_a < 0.2) ? 0.2 : ctx.cl_a;
        double x_ac = ctx.cm_a / cl_a_safe;
        ctx.x_ac_pcm = x_ac + ctx.pcm;
        double sm_raw = -x_ac / 0.18;
        double sm_p = (ctx.cm_a >= 0.0) ? 0.0 : clamp_nan(sm_raw, 0.0, 1.0);
        ctx.cm_pl_c = -0.35 * sm_p;
        ctx.half_rho_s = 0.5 * rho * ctx.s_ref;
        ctx.half_b = 0.5 * ctx.b_ref;
        ctx.half_c = 0.5 * ctx.c_ref;

        const double *im_src = I_mat + (size_t)i * 9;
        const double *ii_src = I_inv + (size_t)i * 9;
        for (int k = 0; k < 9; ++k) {
            ctx.im[k] = im_src[k];
            ctx.ii[k] = ii_src[k];
        }

        double lp_c = 0.25 * rho * ctx.s_ref * ctx.b_ref * ctx.b_ref * fabs(ctx.cl_p) * fabs(ctx.ii[0]);
        double lq_c = 0.25 * rho * ctx.s_ref * ctx.c_ref * ctx.c_ref * (fabs(ctx.cm_q) + fabs(ctx.cm_ad)) * fabs(ctx.ii[8]);
        double lr_c = 0.25 * rho * ctx.s_ref * ctx.b_ref * ctx.b_ref * fabs(ctx.cn_r) * fabs(ctx.ii[4]);
        double wp_c = ctx.half_rho_s * ctx.c_ref * fabs(ctx.cm_a) * fabs(ctx.ii[8]);
        double wy_c = ctx.half_rho_s * ctx.b_ref * fabs(ctx.cn_b) * fabs(ctx.ii[4]);
        double cl_a_term = isnan(ctx.cl_a) ? NAN : ((fabs(ctx.cl_a) > 2.0) ? fabs(ctx.cl_a) : 2.0);
        double lv_c = ctx.half_rho_s * (cl_a_term + ctx.cd0 + 2.0) * ctx.inv_m;
        double stiff_k;
        if (!isfinite(lp_c * 0.0 + lq_c * 0.0 + lr_c * 0.0 + lv_c * 0.0 + wp_c * 0.0 + wy_c * 0.0)) {
            stiff_k = (isnan(lp_c) || isnan(lq_c) || isnan(lr_c) || isnan(lv_c) || isnan(wp_c) || isnan(wy_c)) ? NAN : INFINITY;
        } else {
            double m1 = max_nan(max_nan(lp_c, lq_c), max_nan(lr_c, lv_c));
            double m2 = max_nan(sqrt(wp_c), sqrt(wy_c));
            stiff_k = max_nan(m1, m2) * dt;
        }

        const double *y0i = y0 + (size_t)i * 13;
        double px = y0i[0], py = y0i[1], pz = y0i[2];
        double vwx = y0i[3], vwy = y0i[4], vwz = y0i[5];
        double qw = y0i[6], qx = y0i[7], qy = y0i[8], qz = y0i[9];
        double p = y0i[10], q = y0i[11], r = y0i[12];

        double bwx = winds[(size_t)i * 3 + 0];
        double bwy = winds[(size_t)i * 3 + 1];
        double bwz = winds[(size_t)i * 3 + 2];
        double g_amp = gusts[i];

        double gs1_y = gs1_in[(size_t)i * 3 + 1];
        double gs1_z = gs1_in[(size_t)i * 3 + 2];
        double gs2_y = gs2_in[(size_t)i * 3 + 1];
        double gs2_z = gs2_in[(size_t)i * 3 + 2];
        double gx = gst_in[(size_t)i * 3 + 0];
        double gy = gst_in[(size_t)i * 3 + 1];
        double gz = gst_in[(size_t)i * 3 + 2];
        double rg_s = rg_in[i];

        double flight_t = 0.0;
        double max_alt = alts[i];
        double max_roll = fabs(rolls[i]);
        int64_t steady_s = 0;
        double steady_ld = 0.0;
        int64_t skim_s = 0;
        int64_t tot_s = 0;
        int32_t landed = 0, crashed = 0, diverged = 0;

        double k1[16], k2[16], k3[16], k4[16];

        for (int32_t step_idx = 0; step_idx < steps; ++step_idx) {
            double rg = 0.0;
            if (has_noise) {
                const double *ni = noise + ((size_t)step_idx * (size_t)B + (size_t)i) * 4;
                double dvx_g = vwx - bwx, dvy_g = vwy - bwy, dvz_g = vwz - bwz;
                double va_g = sqrt(dvx_g * dvx_g + dvy_g * dvy_g + dvz_g * dvz_g);
                double va_gs = (va_g < 1.5) ? 1.5 : va_g;
                double t_u = 3.0 / va_gs;
                double t_vw = 1.5 / va_gs;
                double du = exp(-dt / ((t_u < 4.0 * dt) ? (4.0 * dt) : t_u));
                double dvw = exp(-dt / ((t_vw < 4.0 * dt) ? (4.0 * dt) : t_vw));
                double u_var = 1.0 - du * du;
                double vw_var = 1.0 - dvw * dvw;
                double s_du = sqrt((u_var < 0.0) ? 0.0 : u_var) * g_amp;
                double s_dvw = sqrt((vw_var < 0.0) ? 0.0 : vw_var) * g_amp;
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
            if (l_dt <= 1.5) {
                n_sub = 1;
            } else if (l_dt >= 192.0) {
                n_sub = 128;
            } else if (isnan(l_dt)) {
                n_sub = 2;
            } else {
                int ns = (int)ceil(l_dt / 1.5);
                if (ns < 2) ns = 2;
                if (ns > 128) ns = 128;
                n_sub = ns;
            }

            double sdt = dt / (double)n_sub;
            double h = 0.5 * dt / (double)n_sub;
            double c6 = dt / (6.0 * (double)n_sub);
            double ld1 = 0.0, alpha1 = 0.0, vx1 = 0.0;
            double px0 = px, pz0 = pz;

            for (int sub_idx = 0; sub_idx < n_sub; ++sub_idx) {
                eval_deriv(&ctx, vwx, vwy, vwz, qw, qx, qy, qz, p, q, r, wx, wy, wz, rg, k1);
                eval_deriv(&ctx,
                    vwx + h * k1[3], vwy + h * k1[4], vwz + h * k1[5],
                    qw + h * k1[6], qx + h * k1[7], qy + h * k1[8], qz + h * k1[9],
                    p + h * k1[10], q + h * k1[11], r + h * k1[12],
                    wx, wy, wz, rg, k2);
                eval_deriv(&ctx,
                    vwx + h * k2[3], vwy + h * k2[4], vwz + h * k2[5],
                    qw + h * k2[6], qx + h * k2[7], qy + h * k2[8], qz + h * k2[9],
                    p + h * k2[10], q + h * k2[11], r + h * k2[12],
                    wx, wy, wz, rg, k3);
                eval_deriv(&ctx,
                    vwx + sdt * k3[3], vwy + sdt * k3[4], vwz + sdt * k3[5],
                    qw + sdt * k3[6], qx + sdt * k3[7], qy + sdt * k3[8], qz + sdt * k3[9],
                    p + sdt * k3[10], q + sdt * k3[11], r + sdt * k3[12],
                    wx, wy, wz, rg, k4);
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
                double inv_qn2 = 1.0 / ((qn2 < 1.0e-12) ? 1.0e-12 : qn2);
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
            double p_deg = fabs(asin(clamp_nan(r10s, -1.0, 1.0))) * deg_per_rad;

            if (r_deg > max_roll) max_roll = r_deg;
            if (py < 0.15) skim_s += 1;
            if (fabs(alpha1) * deg_per_rad < 15.0 && r_deg < 35.0 && p_deg < 35.0 && vx1 > 1.0) {
                steady_s += 1;
                steady_ld += clamp_nan(ld1, 0.0, 25.0);
            }
            if (py <= 0.0) {
                int32_t is_cr = (vn > 20.0 || p_deg > 45.0 || r_deg > 85.0 || vwy < -4.0) ? 1 : 0;
                crashed = is_cr;
                landed = is_cr ? 0 : 1;
                py = 0.0;
                break;
            }
        }

        double tot_d = (tot_s > 0) ? (double)tot_s : 1.0;
        double *of = out_f64 + (size_t)i * 7;
        of[0] = flight_t;
        of[1] = hypot(px, pz);
        of[2] = max_alt;
        of[3] = (steady_s > 0) ? (steady_ld / (double)steady_s) : 0.0;
        of[4] = (double)steady_s / tot_d;
        of[5] = max_roll;
        of[6] = (double)skim_s / tot_d;

        int32_t *fl = out_flags + (size_t)i * 3;
        fl[0] = landed;
        fl[1] = crashed;
        fl[2] = diverged;
    }
}
"""

_LIB_LOCK = threading.Lock()
_LIB_LOADED = False
_LIB_FN: Optional[Any] = None


def _resolve_cache_dir() -> Path:
    preferred = Path.home() / ".cache" / "milcy"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / f".probe_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "milcy_c99_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _get_c99_kernel() -> Optional[Any]:
    """Compile (if not cached) and load the C99 RK4 batch kernel; return None on any failure."""
    global _LIB_LOADED, _LIB_FN
    if _LIB_LOADED:
        return _LIB_FN
    with _LIB_LOCK:
        if _LIB_LOADED:
            return _LIB_FN
        _LIB_LOADED = True
        gcc_bin = shutil.which("gcc")
        if gcc_bin is None:
            return None
        key_bytes = (_C99_SOURCE + "\n" + " ".join(_COMPILE_FLAGS) + " -lm").encode("utf-8")
        digest = hashlib.sha256(key_bytes).hexdigest()[:16]
        try:
            cache_dir = _resolve_cache_dir()
            so_path = cache_dir / f"flight_6dof_rk4_{digest}.so"
            if not so_path.exists():
                token = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
                tmp_c = cache_dir / f"flight_6dof_rk4_{digest}_{token}.c"
                tmp_so = cache_dir / f"flight_6dof_rk4_{digest}_{token}.tmp.so"
                try:
                    tmp_c.write_text(_C99_SOURCE, encoding="utf-8")
                    cmd = [gcc_bin, *_COMPILE_FLAGS, str(tmp_c), "-o", str(tmp_so), "-lm"]
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
                    if proc.returncode != 0 or not tmp_so.exists():
                        tmp_so.unlink(missing_ok=True)
                        return None
                    os.replace(tmp_so, so_path)
                finally:
                    tmp_c.unlink(missing_ok=True)
                    if tmp_so.exists():
                        tmp_so.unlink(missing_ok=True)

            lib = ctypes.CDLL(str(so_path))
            fn = lib.simulate_batch_rk4_c99
            c_dbl_p = ctypes.POINTER(ctypes.c_double)
            c_i32_p = ctypes.POINTER(ctypes.c_int32)
            fn.argtypes = [
                ctypes.c_int32,  # B
                ctypes.c_int32,  # steps
                ctypes.c_double,  # dt
                ctypes.c_double,  # rho
                ctypes.c_double,  # g
                c_dbl_p,  # params (B, 29)
                c_dbl_p,  # I_mat (B, 3, 3)
                c_dbl_p,  # I_inv (B, 3, 3)
                c_dbl_p,  # y0 (B, 13)
                c_dbl_p,  # winds (B, 3)
                c_dbl_p,  # gusts (B,)
                c_dbl_p,  # alts (B,)
                c_dbl_p,  # rolls (B,)
                c_dbl_p,  # gs1 (B, 3)
                c_dbl_p,  # gs2 (B, 3)
                c_dbl_p,  # gst (B, 3)
                c_dbl_p,  # rg (B,)
                c_dbl_p,  # noise (steps, B, 4) or NULL
                ctypes.c_int32,  # has_noise
                c_dbl_p,  # out_f64 (B, 7)
                c_i32_p,  # out_flags (B, 3)
            ]
            fn.restype = None
            _LIB_FN = fn
            return _LIB_FN
        except Exception:
            return None


def is_c99_available() -> bool:
    """Return True if the compiled C99 6-DoF kernel is loaded and ready."""
    return _get_c99_kernel() is not None


def simulate_batch_c99(
    B: int,
    steps: int,
    dt: float,
    rho: float,
    g: float,
    polars: Sequence[VLMPolar],
    masses_kg: Sequence[float],
    cl_beta_list: Sequence[float],
    cd0_comp_resolved: Sequence[Tuple[bool, float, float, float]],
    I_mat_np: np.ndarray,
    I_inv_np: np.ndarray,
    y0_np: np.ndarray,
    winds: Sequence[Tuple[float, float, float]],
    gusts: Sequence[float],
    alts: Sequence[float],
    rolls: Sequence[float],
    sm_norm: np.ndarray,
    gs1_np: np.ndarray,
    gs2_np: np.ndarray,
    gst_np: np.ndarray,
    rg_np: np.ndarray,
    noise_np: Optional[np.ndarray],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Run C99 6-DoF batch RK4 kernel. Returns (out_f64[B,7], out_flags[B,3]) or None if unavailable."""
    if B <= 0 or steps <= 0:
        return None
    fn = _get_c99_kernel()
    if fn is None:
        return None

    params = np.empty((B, 29), dtype=np.float64)
    for i in range(B):
        pol = polars[i]
        has_c, c_l, c_rf, c_co = cd0_comp_resolved[i]
        params[i, 0] = float(masses_kg[i])
        params[i, 1] = float(pol.ref_area_m2)
        params[i, 2] = float(pol.ref_chord_m)
        params[i, 3] = float(pol.ref_span_m)
        params[i, 4] = float(pol.cl0)
        params[i, 5] = float(pol.cl_alpha)
        params[i, 6] = float(pol.cd0)
        params[i, 7] = float(pol.induced_k)
        params[i, 8] = float(pol.cm0)
        params[i, 9] = float(pol.cm_alpha)
        params[i, 10] = float(pol.cl_max)
        params[i, 11] = math.radians(float(pol.stall_alpha_deg))
        params[i, 12] = float(getattr(pol, "polhamus_kv", 0.0))
        params[i, 13] = float(getattr(pol, "polhamus_cm_coeff", 0.08))
        params[i, 14] = float(getattr(pol, "ref_speed_mps", 8.0))
        params[i, 15] = float(getattr(pol, "cd0_re_exp", 0.35))
        params[i, 16] = 1.0 if has_c else 0.0
        params[i, 17] = c_l
        params[i, 18] = c_rf
        params[i, 19] = c_co
        params[i, 20] = float(getattr(pol, "cl_p", -0.50))
        params[i, 21] = float(getattr(pol, "cm_q", -0.95))
        params[i, 22] = float(getattr(pol, "cm_alpha_dot", -0.20))
        params[i, 23] = float(getattr(pol, "cn_r", -0.22))
        params[i, 24] = float(cl_beta_list[i])
        params[i, 25] = float(pol.cn_beta)
        params[i, 26] = float(pol.cy_beta)
        params[i, 27] = float(pol.cl_roll0)
        params[i, 28] = float(pol.cn_yaw0)

    params_c = np.ascontiguousarray(params, dtype=np.float64)
    I_mat_c = np.ascontiguousarray(I_mat_np, dtype=np.float64)
    I_inv_c = np.ascontiguousarray(I_inv_np, dtype=np.float64)
    y0_c = np.ascontiguousarray(y0_np, dtype=np.float64)
    winds_c = np.ascontiguousarray(winds, dtype=np.float64)
    gusts_c = np.ascontiguousarray(gusts, dtype=np.float64)
    alts_c = np.ascontiguousarray(alts, dtype=np.float64)
    rolls_c = np.ascontiguousarray(rolls, dtype=np.float64)
    gs1_c = np.ascontiguousarray(gs1_np, dtype=np.float64)
    gs2_c = np.ascontiguousarray(gs2_np, dtype=np.float64)
    gst_c = np.ascontiguousarray(gst_np, dtype=np.float64)
    rg_c = np.ascontiguousarray(rg_np, dtype=np.float64)

    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    if noise_np is not None:
        noise_c = np.ascontiguousarray(noise_np, dtype=np.float64)
        noise_ptr = noise_c.ctypes.data_as(c_dbl_p)
        has_noise = 1
    else:
        noise_c = None
        noise_ptr = ctypes.cast(0, c_dbl_p)
        has_noise = 0

    out_f64 = np.empty((B, 7), dtype=np.float64)
    out_flags = np.empty((B, 3), dtype=np.int32)

    fn(
        ctypes.c_int32(B),
        ctypes.c_int32(steps),
        ctypes.c_double(dt),
        ctypes.c_double(rho),
        ctypes.c_double(g),
        params_c.ctypes.data_as(c_dbl_p),
        I_mat_c.ctypes.data_as(c_dbl_p),
        I_inv_c.ctypes.data_as(c_dbl_p),
        y0_c.ctypes.data_as(c_dbl_p),
        winds_c.ctypes.data_as(c_dbl_p),
        gusts_c.ctypes.data_as(c_dbl_p),
        alts_c.ctypes.data_as(c_dbl_p),
        rolls_c.ctypes.data_as(c_dbl_p),
        gs1_c.ctypes.data_as(c_dbl_p),
        gs2_c.ctypes.data_as(c_dbl_p),
        gst_c.ctypes.data_as(c_dbl_p),
        rg_c.ctypes.data_as(c_dbl_p),
        noise_ptr,
        ctypes.c_int32(has_noise),
        out_f64.ctypes.data_as(c_dbl_p),
        out_flags.ctypes.data_as(c_i32_p),
    )
    _ = (sm_norm, noise_c)
    return out_f64, out_flags
