/* Exact C99 mirror of LightweightFlight6DoF._simulate_batch_cpu_scalar.
 * Compiled strictly with: -O3 -fno-fast-math -ffp-contract=off -shared -fPIC
 */
#include <math.h>
#include <stddef.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define N_PARAMS 48
#define N_OUT 11

typedef struct {
    double inv_m, s_ref, c_ref, b_ref;
    double cl0, cl_a, cd0, ind_k, cm0, cm_a, cl_mx, a_st, inv_st;
    double pkv, pcm, ref_v, cd0_e;
    double cl_p, cm_q, cm_ad, cn_r, cl_b, cn_b, cy_b, cl_r0, cn_y0;
    double x_ac_pcm, sm_p, half_rho_s, cn90;
    double cd0_fric, cd0_form;
    double half_b, half_c, rho, g;
    double im00, im01, im02, im10, im11, im12, im20, im21, im22;
    double ii00, ii01, ii02, ii10, ii11, ii12, ii20, ii21, ii22;
    int cl_mx_nan, has_split;
} AeroParams;

static inline void eval_deriv(
    const AeroParams *ap,
    double svx, double svy, double svz,
    double sqw, double sqx, double sqy, double sqz,
    double sp, double sq, double sr,
    double wx, double wy, double wz, double rg,
    double out[16]
) {
    double qn = sqrt(sqw * sqw + sqx * sqx + sqy * sqy + sqz * sqz);
    double inv_qn = (qn < 1.0e-12) ? (1.0 / 1.0e-12) : (1.0 / qn);
    double nw = sqw * inv_qn;
    double nx = sqx * inv_qn;
    double ny = sqy * inv_qn;
    double nz = sqz * inv_qn;

    double r00 = 1.0 - 2.0 * (ny * ny + nz * nz);
    double r01 = 2.0 * (nx * ny - nw * nz);
    double r02 = 2.0 * (nx * nz + nw * ny);
    double r10 = 2.0 * (nx * ny + nw * nz);
    double r11 = 1.0 - 2.0 * (nx * nx + nz * nz);
    double r12 = 2.0 * (ny * nz - nw * nx);
    double r20 = 2.0 * (nx * nz - nw * ny);
    double r21 = 2.0 * (ny * nz + nw * nx);
    double r22 = 1.0 - 2.0 * (nx * nx + ny * ny);

    double vax = svx - wx;
    double vay = svy - wy;
    double vaz = svz - wz;

    double vx = r00 * vax + r10 * vay + r20 * vaz;
    double vy = r01 * vax + r11 * vay + r21 * vaz;
    double vz = r02 * vax + r12 * vay + r22 * vaz;

    double vxy2 = vx * vx + vy * vy;
    double spd = sqrt(vxy2 + vz * vz);
    double vx_s = (fabs(vx) > 1.0e-6 || fabs(vy) > 1.0e-6) ? vx : 1.0e-6;
    int mov = (spd >= 0.15);
    double s_spd = mov ? spd : 1.0;
    double alpha = atan2(-vy, vx_s);
    double inv_s = 1.0 / s_spd;

    double s_re = (s_spd < 0.5) ? 0.5 : s_spd;
    double vr_raw = ap->ref_v / s_re;
    double cd0_d;
    if (ap->has_split) {
        double vr_c = (vr_raw < 0.40) ? 0.40 : ((vr_raw > 8.0) ? 8.0 : vr_raw);
        double cd0_d_r = ap->cd0_fric * sqrt(vr_c) + ap->cd0_form * pow(vr_c, ap->cd0_e);
        cd0_d = (cd0_d_r < 0.008) ? 0.008 : cd0_d_r;
    } else {
        double re_r = pow(vr_raw, ap->cd0_e);
        double re_c = (re_r < 0.70) ? 0.70 : ((re_r > 2.25) ? 2.25 : re_r);
        cd0_d = ap->cd0 * re_c;
    }

    double b_arg = vz * inv_s;
    double b_c = (b_arg < -0.999) ? -0.999 : ((b_arg > 0.999) ? 0.999 : b_arg);
    double beta = asin(b_c);
    double ts_raw = (fabs(alpha) - ap->a_st) * ap->inv_st;
    double ts = (ts_raw < 0.0) ? 0.0 : ((ts_raw > 1.0) ? 1.0 : ts_raw);
    double sa = sin(alpha);
    double ca = cos(alpha);

    double cl_lin = ap->cl0 + ap->cl_a * alpha;
    double cl_mx = ap->cl_mx;
    double cl_lin_eff;
    if (ap->cl_mx_nan) {
        cl_lin_eff = NAN;
    } else {
        cl_lin_eff = (cl_lin < -cl_mx) ? -cl_mx : ((cl_lin > cl_mx) ? cl_mx : cl_lin);
    }
    double cl_sum = cl_lin_eff + ap->pkv * (sa * sa) * fabs(ca) * ((alpha >= 0.0) ? 1.0 : -1.0);
    double cl_a_ = (cl_sum < -cl_mx) ? -cl_mx : ((cl_sum > cl_mx) ? cl_mx : cl_sum);
    double cl_v = cl_a_ - cl_lin_eff;

    double cd_i_tot = ap->ind_k * (cl_a_ * cl_a_);
    double alpha_c = (alpha < -1.2) ? -1.2 : ((alpha > 1.2) ? 1.2 : alpha);
    double cd_i_spl = ap->ind_k * (cl_lin_eff * cl_lin_eff) + fabs(cl_v * tan(alpha_c));
    double cd_i_val = (isnan(cd_i_tot) || isnan(cd_i_spl)) ? NAN : ((cd_i_tot >= cd_i_spl) ? cd_i_tot : cd_i_spl);

    double ws = ts * ts * (3.0 - 2.0 * ts);
    double cd_a_ = cd0_d + cd_i_val;
    double cm_a_ = ap->cm0 + ap->cm_a * alpha + ap->x_ac_pcm * cl_v;
    double cl_pl_r = ap->cn90 * sa * ca * fabs(ca);
    double cl_pl;
    if (ap->cl_mx_nan) {
        cl_pl = NAN;
    } else {
        cl_pl = (cl_pl_r < -cl_mx) ? -cl_mx : ((cl_pl_r > cl_mx) ? cl_mx : cl_pl_r);
    }

    double cl = (1.0 - ws) * cl_a_ + ws * cl_pl;
    double cd_t = (1.0 - ws) * cd_a_ + ws * (cd0_d + ap->cn90 * sa * sa);
    double cm_st = (1.0 - ws) * cm_a_ + ws * (-0.35 * ap->sm_p * sa);
    double q_s = mov ? (ap->half_rho_s * spd * spd) : 0.0;
    double vhx = vx * inv_s;
    double vhy = vy * inv_s;
    double vhz = vz * inv_s;

    double lx, ly, sx, sy, sz;
    if (vxy2 > 1.0e-12) {
        double vxy = sqrt(vxy2);
        double inv_vxy = 1.0 / vxy;
        lx = -vy * inv_vxy;
        ly = vx * inv_vxy;
        sx = -vhz * ly;
        sy = vhz * lx;
        sz = vxy * inv_s;
    } else {
        lx = 0.0;
        ly = 1.0;
        sx = 0.0;
        sy = 0.0;
        sz = 1.0;
    }

    double cd_base = (cd_t < cd0_d) ? cd0_d : cd_t;
    double cd = (cd_base < 0.01) ? 0.01 : cd_base;
    double p_hat = (sp + rg) * ap->half_b * inv_s;
    double y_hat = sq * ap->half_b * inv_s;
    double pt_hat = sr * ap->half_c * inv_s;
    double cy_b_beta = ap->cy_b * beta;

    double fbx = q_s * (-cd * vhx + cl * lx + cy_b_beta * sx);
    double fby = q_s * (-cd * vhy + cl * ly + cy_b_beta * sy);
    double fbz = q_s * (-cd * vhz + cy_b_beta * sz);

    double ad_r = mov
        ? (-vx * (fby * ap->inv_m - r11 * ap->g + sp * vz - sr * vx)
           + vy * (fbx * ap->inv_m - r10 * ap->g + sr * vy - sq * vz))
          / ((vxy2 < 0.25) ? 0.25 : vxy2)
        : 0.0;
    double ad_c = (ad_r < -25.0) ? -25.0 : ((ad_r > 25.0) ? 25.0 : ad_r);

    double hx = ap->im00 * sp + ap->im01 * sq + ap->im02 * sr;
    double hy = ap->im10 * sp + ap->im11 * sq + ap->im12 * sr;
    double hz = ap->im20 * sp + ap->im21 * sq + ap->im22 * sr;

    double rx = q_s * ap->b_ref * (ap->cl_r0 + ap->cl_b * beta + ap->cl_p * p_hat - 0.25 * cl * y_hat) - (sq * hz - sr * hy);
    double ry = q_s * ap->b_ref * (ap->cn_y0 + ap->cn_b * beta + ap->cn_r * y_hat + 0.125 * cl * p_hat) - (sr * hx - sp * hz);
    double rz = q_s * ap->c_ref * (cm_st + ap->cm_q * pt_hat + ap->cm_ad * (mov ? (ad_c * ap->half_c * inv_s) : 0.0)) - (sp * hy - sq * hx);

    out[0] = svx;
    out[1] = svy;
    out[2] = svz;
    out[3] = (r00 * fbx + r01 * fby + r02 * fbz) * ap->inv_m;
    out[4] = (r10 * fbx + r11 * fby + r12 * fbz) * ap->inv_m - ap->g;
    out[5] = (r20 * fbx + r21 * fby + r22 * fbz) * ap->inv_m;
    out[6] = 0.5 * (-nx * sp - ny * sq - nz * sr);
    out[7] = 0.5 * (nw * sp + ny * sr - nz * sq);
    out[8] = 0.5 * (nw * sq - nx * sr + nz * sp);
    out[9] = 0.5 * (nw * sr + nx * sq - ny * sp);
    out[10] = ap->ii00 * rx + ap->ii01 * ry + ap->ii02 * rz;
    out[11] = ap->ii10 * rx + ap->ii11 * ry + ap->ii12 * rz;
    out[12] = ap->ii20 * rx + ap->ii21 * ry + ap->ii22 * rz;
    out[13] = cl / ((cd < 1.0e-6) ? 1.0e-6 : cd);
    out[14] = alpha;
    out[15] = vx;
}

void simulate_batch_c99(
    int B,
    int steps,
    double dt,
    double rho,
    double g,
    const double *params,
    const double *y0,
    const double *I_mat,
    const double *I_inv,
    const double *winds,
    const double *noise,
    double *out
) {
    const double deg_per_rad = 180.0 / M_PI;
    const double d_c1 = sqrt(1.5);
    const double d_c2 = (1.0 - sqrt(3.0)) / sqrt(2.0);

    for (int i = 0; i < B; ++i) {
        const double *pr = params + (size_t)i * N_PARAMS;
        const double *im = I_mat + (size_t)i * 9;
        const double *ii = I_inv + (size_t)i * 9;
        const double *yi = y0 + (size_t)i * 13;
        const double *wi = winds + (size_t)i * 3;
        double *oo = out + (size_t)i * N_OUT;

        AeroParams ap;
        ap.inv_m = pr[0];
        ap.s_ref = pr[1];
        ap.c_ref = pr[2];
        ap.b_ref = pr[3];
        ap.cl0 = pr[4];
        ap.cl_a = pr[5];
        ap.cd0 = pr[6];
        ap.ind_k = pr[7];
        ap.cm0 = pr[8];
        ap.cm_a = pr[9];
        ap.cl_mx = pr[10];
        ap.a_st = pr[11];
        ap.inv_st = pr[12];
        ap.pkv = pr[13];
        ap.pcm = pr[14];
        ap.ref_v = pr[15];
        ap.cd0_e = pr[16];
        ap.cl_p = pr[17];
        ap.cm_q = pr[18];
        ap.cm_ad = pr[19];
        ap.cn_r = pr[20];
        ap.cl_b = pr[21];
        ap.cn_b = pr[22];
        ap.cy_b = pr[23];
        ap.cl_r0 = pr[24];
        ap.cn_y0 = pr[25];
        ap.x_ac_pcm = pr[26];
        ap.sm_p = pr[27];
        ap.half_rho_s = pr[28];
        ap.cn90 = pr[29];
        ap.has_split = (pr[30] != 0.0);
        ap.cd0_fric = pr[31];
        ap.cd0_form = pr[32];
        double ii_norm = pr[33];
        double g_amp = pr[34];
        double alt0 = pr[35];
        double roll0_abs = pr[36];
        double sm_norm_i = pr[37];
        int init_bad = (pr[38] != 0.0);
        double gs1_y = pr[39];
        double gs1_z = pr[40];
        double gs2_y = pr[41];
        double gs2_z = pr[42];
        double gx = pr[43];
        double gy = pr[44];
        double gz = pr[45];
        double rg_s = pr[46];
        int has_noise = (pr[47] != 0.0);

        ap.half_b = 0.5 * ap.b_ref;
        ap.half_c = 0.5 * ap.c_ref;
        ap.rho = rho;
        ap.g = g;
        ap.cl_mx_nan = isnan(ap.cl_mx);

        ap.im00 = im[0]; ap.im01 = im[1]; ap.im02 = im[2];
        ap.im10 = im[3]; ap.im11 = im[4]; ap.im12 = im[5];
        ap.im20 = im[6]; ap.im21 = im[7]; ap.im22 = im[8];

        ap.ii00 = ii[0]; ap.ii01 = ii[1]; ap.ii02 = ii[2];
        ap.ii10 = ii[3]; ap.ii11 = ii[4]; ap.ii12 = ii[5];
        ap.ii20 = ii[6]; ap.ii21 = ii[7]; ap.ii22 = ii[8];

        double lp_c = 0.25 * rho * ap.s_ref * ap.b_ref * ap.b_ref * fabs(ap.cl_p) * ii_norm;
        double lq_c = 0.25 * rho * ap.s_ref * ap.c_ref * ap.c_ref * (fabs(ap.cm_q) + fabs(ap.cm_ad)) * ii_norm;
        double lr_c = 0.25 * rho * ap.s_ref * ap.b_ref * ap.b_ref * fabs(ap.cn_r) * ii_norm;
        double lv_c = rho * ap.s_ref * ((!isnan(ap.cd0) && ap.cd0 < 2.0) ? 2.0 : ap.cd0) * ap.inv_m;
        double wp_c = ap.half_rho_s * ap.c_ref * fabs(ap.cm_a) * ii_norm;
        double wy_c = ap.half_rho_s * ap.b_ref * fabs(ap.cn_b) * ii_norm;
        double wr_c = ap.half_rho_s * ap.b_ref * fabs(ap.cl_b) * ii_norm;

        double lam_dt_coeff;
        if (!isfinite(lp_c * 0.0 + lq_c * 0.0 + lr_c * 0.0 + lv_c * 0.0 + wp_c * 0.0 + wy_c * 0.0 + wr_c * 0.0)) {
            if (isnan(lp_c) || isnan(lq_c) || isnan(lr_c) || isnan(lv_c) || isnan(wp_c) || isnan(wy_c) || isnan(wr_c)) {
                lam_dt_coeff = NAN;
            } else {
                lam_dt_coeff = INFINITY;
            }
        } else {
            double m1 = (lp_c > lq_c) ? lp_c : lq_c;
            double m2 = (lr_c > lv_c) ? lr_c : lv_c;
            double swp = sqrt(wp_c), swy = sqrt(wy_c), swr = sqrt(wr_c);
            double m3 = (swp > swy) ? swp : swy;
            double m4 = (m3 > swr) ? m3 : swr;
            double m12 = (m1 > m2) ? m1 : m2;
            lam_dt_coeff = ((m12 > m4) ? m12 : m4) * dt;
        }

        double px = yi[0], py = yi[1], pz = yi[2];
        double vwx = yi[3], vwy = yi[4], vwz = yi[5];
        double qw = yi[6], qx = yi[7], qy = yi[8], qz = yi[9];
        double p = yi[10], q = yi[11], r = yi[12];
        double bwx = wi[0], bwy = wi[1], bwz = wi[2];

        double flight_t = 0.0;
        double max_alt = init_bad ? 0.0 : alt0;
        double max_roll = init_bad ? 0.0 : roll0_abs;
        long steady_s = 0;
        double steady_ld = 0.0;
        long skim_s = 0;
        long tot_s = 0;
        int landed = 0;
        int crashed = 0;
        int diverged = init_bad ? 1 : 0;

        int n_steps = diverged ? 0 : steps;
        for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
            double rg = 0.0;
            if (has_noise) {
                const double *ni = noise + ((size_t)step_idx * (size_t)B + (size_t)i) * 4;
                double dvx = vwx - bwx, dvy = vwy - bwy, dvz = vwz - bwz;
                double va_g = sqrt(dvx * dvx + dvy * dvy + dvz * dvz);
                double va_safe = (va_g < 1.5) ? 1.5 : va_g;
                double tu = 3.0 / va_safe;
                double tvw = 1.5 / va_safe;
                double du = exp(-dt / ((tu < 4.0 * dt) ? 4.0 * dt : tu));
                double dvw = exp(-dt / ((tvw < 4.0 * dt) ? 4.0 * dt : tvw));
                double su = sqrt((1.0 - du * du < 0.0) ? 0.0 : (1.0 - du * du));
                double svw = sqrt((1.0 - dvw * dvw < 0.0) ? 0.0 : (1.0 - dvw * dvw));
                gx = du * gx + su * g_amp * ni[0];
                gs1_y = dvw * gs1_y + svw * g_amp * ni[1];
                gs1_z = dvw * gs1_z + svw * g_amp * ni[2];
                rg_s = dvw * rg_s + svw * g_amp * ni[3];
                gs2_y = dvw * gs2_y + (1.0 - dvw) * gs1_y;
                gs2_z = dvw * gs2_z + (1.0 - dvw) * gs1_z;
                rg = 0.25 * rg_s / 1.5;
                gy = d_c1 * gs1_y + d_c2 * gs2_y;
                gz = d_c1 * gs1_z + d_c2 * gs2_z;
            }
            double wx = bwx + gx, wy = bwy + gy, wz = bwz + gz;
            double va_n = sqrt((vwx - wx) * (vwx - wx) + (vwy - wy) * (vwy - wy) + (vwz - wz) * (vwz - wz));
            double l_dt = lam_dt_coeff * va_n;
            int n_sub;
            if (l_dt <= 1.5) {
                n_sub = 1;
            } else if (l_dt >= 192.0) {
                n_sub = 128;
            } else if (isnan(l_dt)) {
                n_sub = 2;
            } else {
                int c = (int)ceil(l_dt / 1.5);
                n_sub = (c < 2) ? 2 : ((c > 128) ? 128 : c);
            }

            double sdt = dt / (double)n_sub;
            double h = 0.5 * dt / (double)n_sub;
            double c6 = dt / (6.0 * (double)n_sub);
            double ld1 = 0.0, alpha1 = 0.0, vx1 = 0.0;
            double px0 = px, py0 = py, pz0 = pz;

            for (int sub_idx = 0; sub_idx < n_sub; ++sub_idx) {
                double k1[16], k2[16], k3[16], k4[16];
                eval_deriv(&ap, vwx, vwy, vwz, qw, qx, qy, qz, p, q, r, wx, wy, wz, rg, k1);
                eval_deriv(&ap,
                    vwx + h * k1[3], vwy + h * k1[4], vwz + h * k1[5],
                    qw + h * k1[6], qx + h * k1[7], qy + h * k1[8], qz + h * k1[9],
                    p + h * k1[10], q + h * k1[11], r + h * k1[12],
                    wx, wy, wz, rg, k2);
                eval_deriv(&ap,
                    vwx + h * k2[3], vwy + h * k2[4], vwz + h * k2[5],
                    qw + h * k2[6], qx + h * k2[7], qy + h * k2[8], qz + h * k2[9],
                    p + h * k2[10], q + h * k2[11], r + h * k2[12],
                    wx, wy, wz, rg, k3);
                eval_deriv(&ap,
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
                double inv_qn2 = (qn2 < 1.0e-12) ? (1.0 / 1.0e-12) : (1.0 / qn2);
                qw *= inv_qn2;
                qx *= inv_qn2;
                qy *= inv_qn2;
                qz *= inv_qn2;
            }

            double fin_chk = px * 0.0 + py * 0.0 + pz * 0.0 + vwx * 0.0 + vwy * 0.0 + vwz * 0.0
                + qw * 0.0 + qx * 0.0 + qy * 0.0 + qz * 0.0 + p * 0.0 + q * 0.0 + r * 0.0;
            double vn2 = vwx * vwx + vwy * vwy + vwz * vwz;
            if (!isfinite(fin_chk) || vn2 > 6400.0 || (p * p + q * q + r * r) > 8100.0) {
                diverged = 1;
                px = px0;
                pz = pz0;
                break;
            }

            tot_s += 1;
            if (py > max_alt) max_alt = py;
            double r10s = 2.0 * (qx * qy + qw * qz);
            double r11s = 1.0 - 2.0 * (qx * qx + qz * qz);
            double r12s = 2.0 * (qy * qz - qw * qx);
            double r_deg = fabs(atan2(-r12s, r11s)) * deg_per_rad;
            double r10c = (r10s < -1.0) ? -1.0 : ((r10s > 1.0) ? 1.0 : r10s);
            double p_deg = fabs(asin(r10c)) * deg_per_rad;
            if (r_deg > max_roll) max_roll = r_deg;
            if (py < 0.15) skim_s += 1;
            int is_st = (fabs(alpha1) * deg_per_rad < 15.0 && r_deg < 35.0 && p_deg < 35.0 && vx1 > 1.0);
            if (is_st) {
                steady_s += 1;
                double ld_c = (ld1 < 0.0) ? 0.0 : ((ld1 > 25.0) ? 25.0 : ld1);
                steady_ld += ld_c;
            }
            if (py <= 0.0) {
                double denom_y = py0 - py;
                double frac_raw = (py0 > 0.0 && denom_y > 1.0e-12) ? (py0 / denom_y) : 0.0;
                double frac_l = (frac_raw < 0.0) ? 0.0 : ((frac_raw > 1.0) ? 1.0 : frac_raw);
                flight_t += frac_l * dt;
                px = px0 + frac_l * (px - px0);
                pz = pz0 + frac_l * (pz - pz0);
                int is_cr = (vn2 > 400.0 || p_deg > 45.0 || r_deg > 85.0 || vwy < -4.0);
                crashed = is_cr ? 1 : 0;
                landed = is_cr ? 0 : 1;
                py = 0.0;
                break;
            }
            flight_t += dt;
        }

        double denom_tot = (double)(tot_s ? tot_s : 1);
        double s_frac = (double)steady_s / denom_tot;
        double skim_frac = (double)skim_s / denom_tot;
        double sm_safe = (diverged || !isfinite(sm_norm_i)) ? 0.0 : ((sm_norm_i < 0.0) ? 0.0 : ((sm_norm_i > 1.0) ? 1.0 : sm_norm_i));
        double roll_pen = 1.0 - max_roll / 90.0;
        if (roll_pen < 0.0) roll_pen = 0.0;
        double stab_raw = 0.5 * sm_safe + 0.3 * s_frac + 0.2 * roll_pen;
        double stab = diverged ? 0.0 : ((stab_raw < 0.0) ? 0.0 : ((stab_raw > 1.0) ? 1.0 : stab_raw));

        oo[0] = flight_t;
        oo[1] = hypot(px, pz);
        oo[2] = max_alt;
        oo[3] = (steady_s > 0) ? (steady_ld / (double)steady_s) : 0.0;
        oo[4] = s_frac;
        oo[5] = stab;
        oo[6] = max_roll;
        oo[7] = skim_frac;
        oo[8] = (double)landed;
        oo[9] = (double)crashed;
        oo[10] = (double)diverged;
    }
}
