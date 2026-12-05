/*
 * Exact IEEE-754 C99 6-DoF RK4 trajectory integrator kernel (ISS-704).
 *
 * Bit-faithful mirror of LightweightFlight6DoF._simulate_batch_cpu_scalar
 * including:
 *   - Singularity-free unit-quaternion RK4 kinematics with per-stage normalization
 *   - Full 3x3 symmetric inertia tensor Euler equations
 *   - Calibrated Polhamus vortex lift/drag/pitch coupling & smooth Hoerner post-stall blend
 *   - Wieselsberger ground-effect induced-drag reduction (k_GE >= 0.35)
 *   - Energy-passive roll/yaw cross-coupling scaling
 *   - Airspeed-dependent Dryden 2nd-order turbulence shaping filter (external RNG array)
 *   - Adaptive stiffness substepping and landing_vy_mps capture
 *
 * Compiled strictly without -ffast-math (-O3 -fno-fast-math -ffp-contract=off -std=c99).
 */

#include <math.h>
#include <stddef.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    /* Simulation constants */
    double rho;
    double g;
    double dt;
    int steps;
    int enable_ground_effect;
    int has_noise;

    /* Mass & reference geometry */
    double inv_m;
    double s_ref;
    double c_ref;
    double b_ref;
    double half_rho_s;
    double half_b;
    double half_c;
    double b_ge_safe;

    /* Aerodynamic polar parameters */
    double cl0;
    double cl_a;
    double cd0;
    double ind_k;
    double cm0;
    double cm_a;
    double cl_mx;
    int cl_mx_nan;
    double a_st;
    double inv_st;
    double pkv;
    double ref_v;
    double cd0_e;
    double cl_p;
    double cm_q;
    double cm_ad;
    double cn_r;
    double cl_b;
    double cn_b;
    double cy_b;
    double cl_r0;
    double cn_y0;
    double x_ac_v;
    double sm_p;
    double sm_norm_i;
    double cl_p_amp;
    double p_num;
    double lam_rate_dt;

    /* Full 3x3 symmetric inertia matrix I and its inverse I^{-1} */
    double im00, im01, im02;
    double im10, im11, im12;
    double im20, im21, im22;
    double ii00, ii01, ii02;
    double ii10, ii11, ii12;
    double ii20, ii21, ii22;

    /* Initial state */
    double px, py, pz;
    double vwx, vwy, vwz;
    double qw, qx, qy, qz;
    double max_roll_init;

    /* Wind & initial Dryden gust state */
    double bwx, bwy, bwz;
    double g_amp;
    double gx, gy, gz;
    double gs1_y, gs1_z, gs2_y, gs2_z;
    double rg_s;

    /* Contiguous (steps, 4) standard normal noise buffer (NULL if !has_noise) */
    const double *noise_ptr;
} TrajectoryParams;

typedef struct {
    double flight_time_s;
    double distance_m;
    double max_altitude_m;
    double max_ld_ratio;
    double steady_glide_fraction;
    double stability;
    double max_abs_roll_deg;
    double ground_skim_fraction;
    double landing_vy_mps;
    int landed;
    int crashed;
    int diverged;
} TrajectoryResult;

static inline void deriv_step(
    const TrajectoryParams *tp,
    double spy,
    double svx, double svy, double svz,
    double sqw, double sqx, double sqy, double sqz,
    double sp, double sq, double sr,
    double wx, double wy, double wz, double rg,
    double out[16]
) {
    const double qn = sqrt(sqw * sqw + sqx * sqx + sqy * sqy + sqz * sqz);
    const double inv_qn = 1.0 / (qn >= 1.0e-12 ? qn : 1.0e-12);
    const double nw = sqw * inv_qn;
    const double nx = sqx * inv_qn;
    const double ny = sqy * inv_qn;
    const double nz = sqz * inv_qn;
    const double nx2 = nx * nx;
    const double ny2 = ny * ny;
    const double nz2 = nz * nz;

    const double r00 = 1.0 - 2.0 * (ny2 + nz2);
    const double r01 = 2.0 * (nx * ny - nw * nz);
    const double r02 = 2.0 * (nx * nz + nw * ny);
    const double r10 = 2.0 * (nx * ny + nw * nz);
    const double r11 = 1.0 - 2.0 * (nx2 + nz2);
    const double r12 = 2.0 * (ny * nz - nw * nx);
    const double r20 = 2.0 * (nx * nz - nw * ny);
    const double r21 = 2.0 * (ny * nz + nw * nx);
    const double r22 = 1.0 - 2.0 * (nx2 + ny2);

    const double vax = svx - wx;
    const double vay = svy - wy;
    const double vaz = svz - wz;
    const double vx = r00 * vax + r10 * vay + r20 * vaz;
    const double vy = r01 * vax + r11 * vay + r21 * vaz;
    const double vz = r02 * vax + r12 * vay + r22 * vaz;

    const double vxy2 = vx * vx + vy * vy;
    const double spd = sqrt(vxy2 + vz * vz);
    const int mov = (spd >= 0.15) ? 1 : 0;
    const double s_spd = mov ? spd : 1.0;
    const double inv_s_spd = 1.0 / s_spd;
    const double vx_s = (fabs(vx) > 1.0e-6 || fabs(vy) > 1.0e-6) ? vx : 1.0e-6;
    const double alpha = atan2(-vy, vx_s);
    const double b_arg = vz * inv_s_spd;
    const double b_cl = (b_arg < -0.999) ? -0.999 : ((b_arg > 0.999) ? 0.999 : b_arg);
    const double beta = asin(b_cl);

    double ts = (fabs(alpha) - tp->a_st) * tp->inv_st;
    ts = (ts < 0.0) ? 0.0 : ((ts > 1.0) ? 1.0 : ts);
    const double ws = ts * ts * (3.0 - 2.0 * ts);
    const double sa = sin(alpha);
    const double ca = cos(alpha);
    const double re_r = pow(tp->ref_v / (s_spd < 1.5 ? 1.5 : s_spd), tp->cd0_e);
    const double cd0_d = tp->cd0 * (re_r < 0.70 ? 0.70 : (re_r > 1.85 ? 1.85 : re_r));

    const double cl_lin = tp->cl0 + tp->cl_a * alpha;
    const double cm_lin = tp->cm0 + tp->cm_a * alpha;
    const double cl_v_raw = tp->pkv * (sa * sa) * fabs(ca) * (alpha >= 0.0 ? 1.0 : -1.0);

    double cl_a_, cd_a_, cm_a_;
    if (tp->cl_mx_nan) {
        cl_a_ = NAN;
        cd_a_ = NAN;
        cm_a_ = NAN;
    } else {
        const double cl_raw = cl_lin + cl_v_raw;
        cl_a_ = (cl_raw < -tp->cl_mx) ? -tp->cl_mx : ((cl_raw > tp->cl_mx) ? tp->cl_mx : cl_raw);
        const double abs_raw = fabs(cl_raw);
        const double sat_sc = (abs_raw > tp->cl_mx)
            ? (fabs(cl_a_) / (abs_raw > 1.0e-12 ? abs_raw : 1.0e-12))
            : 1.0;
        const double cl_lin_eff = cl_lin * sat_sc;
        const double cl_v = cl_v_raw * sat_sc;
        const double a_cl = (alpha < -1.2) ? -1.2 : ((alpha > 1.2) ? 1.2 : alpha);
        double ind_k_eff = tp->ind_k;
        if (tp->enable_ground_effect) {
            const double h_ge_s = (spy > 0.01) ? spy : 0.01;
            const double r_ge_s = 16.0 * h_ge_s / tp->b_ge_safe;
            const double r_ge2_s = r_ge_s * r_ge_s;
            double k_ge_s = r_ge2_s / (1.0 + r_ge2_s);
            if (k_ge_s < 0.35) {
                k_ge_s = 0.35;
            }
            ind_k_eff = tp->ind_k * k_ge_s;
        }
        cd_a_ = cd0_d + ind_k_eff * (cl_lin_eff * cl_lin_eff) + fabs(cl_v_raw * tan(a_cl));
        cm_a_ = cm_lin * sat_sc + tp->x_ac_v * cl_v;
    }

    const double one_m_ws = 1.0 - ws;
    const double cl = one_m_ws * cl_a_ + ws * (tp->cl_p_amp * sa * ca * fabs(ca));
    const double cd_t = one_m_ws * cd_a_ + ws * (cd0_d + 2.0 * sa * sa);
    double cd = (cd_t < cd0_d) ? cd0_d : cd_t;
    if (cd < 0.01) {
        cd = 0.01;
    }
    const double cm_st = one_m_ws * cm_a_ + ws * (-0.35 * tp->sm_p * sa);

    const double q_s = mov ? (tp->half_rho_s * spd * spd) : 0.0;
    const double vhx = vx * inv_s_spd;
    const double vhy = vy * inv_s_spd;
    const double vhz = vz * inv_s_spd;
    const double vxy = sqrt(vxy2);

    double fbx, fby, fbz;
    if (vxy > 1.0e-6) {
        const double inv_vxy = 1.0 / vxy;
        const double lx = -vy * inv_vxy;
        const double ly = vx * inv_vxy;
        const double sx = -vhz * ly;
        const double sy = vhz * lx;
        const double sz = vhx * ly - vhy * lx;
        const double sn = sqrt(sx * sx + sy * sy + sz * sz);
        const double inv_sn = 1.0 / (sn >= 1.0e-9 ? sn : 1.0e-9);
        const double cy_f = tp->cy_b * beta * inv_sn;
        fbx = q_s * (-cd * vhx + cl * lx + cy_f * sx);
        fby = q_s * (-cd * vhy + cl * ly + cy_f * sy);
        fbz = q_s * (-cd * vhz + cy_f * sz);
    } else {
        fbx = q_s * (-cd * vhx);
        fby = q_s * (-cd * vhy + cl);
        fbz = q_s * (-cd * vhz + tp->cy_b * beta);
    }

    const double p_hat = (sp + rg) * tp->half_b * inv_s_spd;
    const double y_hat = sq * tp->half_b * inv_s_spd;
    const double pt_hat = sr * tp->half_c * inv_s_spd;

    double ad_hat = 0.0;
    if (mov) {
        const double ad_r = (
            -vx * (fby * tp->inv_m - r11 * tp->g + sp * vz - sr * vx)
            + vy * (fbx * tp->inv_m - r10 * tp->g + sr * vy - sq * vz)
        ) / (vxy2 < 0.25 ? 0.25 : vxy2);
        const double ad_c = (ad_r < -25.0) ? -25.0 : ((ad_r > 25.0) ? 25.0 : ad_r);
        ad_hat = ad_c * tp->half_c * inv_s_spd;
    }

    double p_sc = tp->p_num / (0.0625 * fabs(cl) + 1.0e-12);
    if (p_sc > 1.0) {
        p_sc = 1.0;
    }

    const double hx = tp->im00 * sp + tp->im01 * sq + tp->im02 * sr;
    const double hy = tp->im10 * sp + tp->im11 * sq + tp->im12 * sr;
    const double hz = tp->im20 * sp + tp->im21 * sq + tp->im22 * sr;
    const double q_sb = q_s * tp->b_ref;
    const double rx = q_sb * (tp->cl_r0 + tp->cl_b * beta + tp->cl_p * p_hat - 0.25 * cl * p_sc * y_hat) - (sq * hz - sr * hy);
    const double ry = q_sb * (tp->cn_y0 + tp->cn_b * beta + tp->cn_r * y_hat + 0.125 * cl * p_sc * p_hat) - (sr * hx - sp * hz);
    const double rz = q_s * tp->c_ref * (cm_st + tp->cm_q * pt_hat + tp->cm_ad * ad_hat) - (sp * hy - sq * hx);

    out[0] = svx;
    out[1] = svy;
    out[2] = svz;
    out[3] = (r00 * fbx + r01 * fby + r02 * fbz) * tp->inv_m;
    out[4] = (r10 * fbx + r11 * fby + r12 * fbz) * tp->inv_m - tp->g;
    out[5] = (r20 * fbx + r21 * fby + r22 * fbz) * tp->inv_m;
    out[6] = 0.5 * (-nx * sp - ny * sq - nz * sr);
    out[7] = 0.5 * (nw * sp + ny * sr - nz * sq);
    out[8] = 0.5 * (nw * sq - nx * sr + nz * sp);
    out[9] = 0.5 * (nw * sr + nx * sq - ny * sp);
    out[10] = tp->ii00 * rx + tp->ii01 * ry + tp->ii02 * rz;
    out[11] = tp->ii10 * rx + tp->ii11 * ry + tp->ii12 * rz;
    out[12] = tp->ii20 * rx + tp->ii21 * ry + tp->ii22 * rz;
    out[13] = cl / (cd < 1.0e-6 ? 1.0e-6 : cd);
    out[14] = alpha;
    out[15] = vx;
}

void simulate_trajectories_c99(
    int count,
    const TrajectoryParams *params,
    TrajectoryResult *results
) {
    const double deg_per_rad = 180.0 / M_PI;
    const double d_c1 = sqrt(1.5);
    const double d_c2 = (1.0 - sqrt(3.0)) / sqrt(2.0);

    for (int idx = 0; idx < count; ++idx) {
        const TrajectoryParams *tp = &params[idx];
        const double dt = tp->dt;
        const double four_dt = 4.0 * dt;
        const int steps = tp->steps;

        double px = tp->px, py = tp->py, pz = tp->pz;
        double vwx = tp->vwx, vwy = tp->vwy, vwz = tp->vwz;
        double qw = tp->qw, qx = tp->qx, qy = tp->qy, qz = tp->qz;
        double p = 0.0, q = 0.0, r = 0.0;

        const double bwx = tp->bwx, bwy = tp->bwy, bwz = tp->bwz;
        const double g_amp = tp->g_amp;
        double gx = tp->gx, gy = tp->gy, gz = tp->gz;
        double gs1_y = tp->gs1_y, gs1_z = tp->gs1_z;
        double gs2_y = tp->gs2_y, gs2_z = tp->gs2_z;
        double rg_s = tp->rg_s;

        double flight_t = 0.0;
        double max_alt = py;
        double max_roll = tp->max_roll_init;
        int steady_s = 0;
        double steady_ld = 0.0;
        int skim_s = 0;
        int tot_s = 0;
        int landed = 0;
        int crashed = 0;
        int diverged = 0;
        double landing_vy_s = 0.0;

        double k1[16], k2[16], k3[16], k4[16];

        for (int step_idx = 0; step_idx < steps; ++step_idx) {
            double rg = 0.0;
            if (tp->has_noise && tp->noise_ptr != NULL) {
                const double *ni = &tp->noise_ptr[(size_t)step_idx * 4u];
                const double d_vx = vwx - bwx;
                const double d_vy = vwy - bwy;
                const double d_vz = vwz - bwz;
                const double va_g = sqrt(d_vx * d_vx + d_vy * d_vy + d_vz * d_vz);
                const double va_gs = (va_g < 1.5) ? 1.5 : va_g;
                const double tau_u = 3.0 / va_gs;
                const double tau_vw = 1.5 / va_gs;
                const double du = exp(-dt / (tau_u < four_dt ? four_dt : tau_u));
                const double dvw = exp(-dt / (tau_vw < four_dt ? four_dt : tau_vw));
                const double u_rem = 1.0 - du * du;
                const double vw_rem = 1.0 - dvw * dvw;
                const double su_g = sqrt(u_rem < 0.0 ? 0.0 : u_rem) * g_amp;
                const double svw_g = sqrt(vw_rem < 0.0 ? 0.0 : vw_rem) * g_amp;
                const double one_m_dvw = 1.0 - dvw;
                gx = du * gx + su_g * ni[0];
                gs1_y = dvw * gs1_y + svw_g * ni[1];
                gs1_z = dvw * gs1_z + svw_g * ni[2];
                rg_s = dvw * rg_s + svw_g * ni[3];
                gs2_y = dvw * gs2_y + one_m_dvw * gs1_y;
                gs2_z = dvw * gs2_z + one_m_dvw * gs1_z;
                rg = 0.25 * rg_s / 1.5;
                gy = d_c1 * gs1_y + d_c2 * gs2_y;
                gz = d_c1 * gs1_z + d_c2 * gs2_z;
            }
            const double wx = bwx + gx;
            const double wy = bwy + gy;
            const double wz = bwz + gz;
            const double dvx_n = vwx - wx;
            const double dvy_n = vwy - wy;
            const double dvz_n = vwz - wz;
            const double va_n = sqrt(dvx_n * dvx_n + dvy_n * dvy_n + dvz_n * dvz_n);
            const double l_dt = tp->lam_rate_dt * va_n;

            int n_sub;
            if (l_dt <= 1.5) {
                n_sub = 1;
            } else if (l_dt >= 192.0) {
                n_sub = 128;
            } else if (isnan(l_dt)) {
                n_sub = 2;
            } else {
                int c_val = (int)ceil(l_dt / 1.5);
                n_sub = (c_val < 2) ? 2 : ((c_val > 128) ? 128 : c_val);
            }

            const double inv_ns = 1.0 / (double)n_sub;
            const double sdt = dt * inv_ns;
            const double h = 0.5 * sdt;
            const double c6 = sdt / 6.0;
            double ld1 = 0.0, alpha1 = 0.0, vx1 = 0.0;
            const double px0 = px, pz0 = pz;

            for (int sub_idx = 0; sub_idx < n_sub; ++sub_idx) {
                deriv_step(tp, py, vwx, vwy, vwz, qw, qx, qy, qz, p, q, r, wx, wy, wz, rg, k1);
                deriv_step(
                    tp, py + h * k1[1],
                    vwx + h * k1[3], vwy + h * k1[4], vwz + h * k1[5],
                    qw + h * k1[6], qx + h * k1[7], qy + h * k1[8], qz + h * k1[9],
                    p + h * k1[10], q + h * k1[11], r + h * k1[12],
                    wx, wy, wz, rg, k2
                );
                deriv_step(
                    tp, py + h * k2[1],
                    vwx + h * k2[3], vwy + h * k2[4], vwz + h * k2[5],
                    qw + h * k2[6], qx + h * k2[7], qy + h * k2[8], qz + h * k2[9],
                    p + h * k2[10], q + h * k2[11], r + h * k2[12],
                    wx, wy, wz, rg, k3
                );
                deriv_step(
                    tp, py + sdt * k3[1],
                    vwx + sdt * k3[3], vwy + sdt * k3[4], vwz + sdt * k3[5],
                    qw + sdt * k3[6], qx + sdt * k3[7], qy + sdt * k3[8], qz + sdt * k3[9],
                    p + sdt * k3[10], q + sdt * k3[11], r + sdt * k3[12],
                    wx, wy, wz, rg, k4
                );
                if (sub_idx == 0) {
                    ld1 = k1[13];
                    alpha1 = k1[14];
                    vx1 = k1[15];
                }
                px += c6 * (k1[0] + 2.0 * (k2[0] + k3[0]) + k4[0]);
                py += c6 * (k1[1] + 2.0 * (k2[1] + k3[1]) + k4[1]);
                pz += c6 * (k1[2] + 2.0 * (k2[2] + k3[2]) + k4[2]);
                vwx += c6 * (k1[3] + 2.0 * (k2[3] + k3[3]) + k4[3]);
                vwy += c6 * (k1[4] + 2.0 * (k2[4] + k3[4]) + k4[4]);
                vwz += c6 * (k1[5] + 2.0 * (k2[5] + k3[5]) + k4[5]);
                qw += c6 * (k1[6] + 2.0 * (k2[6] + k3[6]) + k4[6]);
                qx += c6 * (k1[7] + 2.0 * (k2[7] + k3[7]) + k4[7]);
                qy += c6 * (k1[8] + 2.0 * (k2[8] + k3[8]) + k4[8]);
                qz += c6 * (k1[9] + 2.0 * (k2[9] + k3[9]) + k4[9]);
                p += c6 * (k1[10] + 2.0 * (k2[10] + k3[10]) + k4[10]);
                q += c6 * (k1[11] + 2.0 * (k2[11] + k3[11]) + k4[11]);
                r += c6 * (k1[12] + 2.0 * (k2[12] + k3[12]) + k4[12]);

                const double qn2 = sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
                const double inv_qn2 = 1.0 / (qn2 >= 1.0e-12 ? qn2 : 1.0e-12);
                qw *= inv_qn2;
                qx *= inv_qn2;
                qy *= inv_qn2;
                qz *= inv_qn2;
            }

            const double vn = sqrt(vwx * vwx + vwy * vwy + vwz * vwz);
            const double state_sum = px + py + pz + vwx + vwy + vwz + qw + qx + qy + qz + p + q + r;
            if (!isfinite(state_sum) || vn > 80.0 || sqrt(p * p + q * q + r * r) > 90.0) {
                diverged = 1;
                px = px0;
                pz = pz0;
                break;
            }

            flight_t += dt;
            tot_s += 1;
            if (py > max_alt) {
                max_alt = py;
            }

            const double r10s = 2.0 * (qx * qy + qw * qz);
            const double r11s = 1.0 - 2.0 * (qx * qx + qz * qz);
            const double r12s = 2.0 * (qy * qz - qw * qx);
            const double r_deg = fabs(atan2(-r12s, r11s)) * deg_per_rad;
            const double r10_cl = (r10s < -1.0) ? -1.0 : ((r10s > 1.0) ? 1.0 : r10s);
            const double p_deg = fabs(asin(r10_cl)) * deg_per_rad;

            if (r_deg > max_roll) {
                max_roll = r_deg;
            }
            if (py < 0.15) {
                skim_s += 1;
            }
            if (fabs(alpha1) * deg_per_rad < 15.0 && r_deg < 35.0 && p_deg < 35.0 && vx1 > 1.0) {
                steady_s += 1;
                steady_ld += (ld1 < 0.0) ? 0.0 : ((ld1 > 25.0) ? 25.0 : ld1);
            }
            if (py <= 0.0) {
                const int is_crash = (vn > 20.0 || p_deg > 45.0 || r_deg > 85.0 || vwy < -4.0) ? 1 : 0;
                landing_vy_s = vwy;
                crashed = is_crash;
                landed = !is_crash;
                py = 0.0;
                break;
            }
        }

        const double denom = (double)(tot_s > 0 ? tot_s : 1);
        const double s_frac = (double)steady_s / denom;
        double roll_pen = 1.0 - max_roll / 90.0;
        if (roll_pen < 0.0) {
            roll_pen = 0.0;
        }
        double stab = 0.5 * tp->sm_norm_i + 0.3 * s_frac + 0.2 * roll_pen;
        if (stab < 0.0) {
            stab = 0.0;
        } else if (stab > 1.0) {
            stab = 1.0;
        }

        TrajectoryResult *res = &results[idx];
        res->flight_time_s = flight_t;
        res->distance_m = hypot(px, pz);
        res->max_altitude_m = max_alt;
        res->max_ld_ratio = (steady_s > 0) ? (steady_ld / (double)steady_s) : 0.0;
        res->steady_glide_fraction = s_frac;
        res->stability = stab;
        res->max_abs_roll_deg = max_roll;
        res->ground_skim_fraction = (double)skim_s / denom;
        res->landing_vy_mps = landing_vy_s;
        res->landed = landed;
        res->crashed = crashed;
        res->diverged = diverged;
    }
}
