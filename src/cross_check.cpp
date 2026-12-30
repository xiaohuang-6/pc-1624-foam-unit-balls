// Zero-dependency ISO C++17 analytical cross-check for Theorems 1-3 of PC-1624.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o cross_check src/cross_check.cpp

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

constexpr double PI = 3.14159265358979323846264338327950288;

double draped_trimmed_area(double d) {
    const double s2 = std::sqrt(2.0);
    const double xt = 2.0 - 2.0 / (2.0 - d);
    const double zt = std::sqrt(2.0 - (2.0 - xt) * (2.0 - xt));
    const double L_seg = std::hypot(xt - d, zt);
    const double A_seg = (d + xt) * L_seg;
    const double th2 = std::acos((2.0 - xt) / s2);
    const double th1 = PI / 4.0;
    const double A_arc = 4.0 * s2 * (th1 - th2) - 4.0 * (std::sin(th1) - std::sin(th2));
    auto F = [&](double z) { return 0.5 * z * std::sqrt(2.0 - z * z) + std::asin(z / s2); };
    const double int_seg = 0.5 * (d + xt) * zt;
    const double int_arc = 2.0 * (1.0 - zt) - (F(1.0) - F(zt));
    const double A_vert = 8.0 * s2 * (1.0 - int_seg - int_arc);
    return 4.0 * d * d + A_vert + 8.0 * (A_seg + A_arc);
}

double flat_trap_area(double d) {
    return 4.0 * d * d + 8.0 * (d + 1.0) * std::sqrt((1.0 - d) * (1.0 - d) + 1.0) + 4.0 * std::sqrt(2.0) * (1.0 - d);
}

double k4_area_over_r2(const std::array<double, 6>& om) {
    // a,b,c,d,e,f
    const double a = om[0], b = om[1], c = om[2], d = om[3], e = om[4], f = om[5];
    const std::array<double, 7> cw = {
        a + b + c, a + d + e, b + d + f, c + e + f,
        b + c + d + e, a + c + d + f, a + b + e + f
    };
    const std::array<double, 7> qw = {
        d * e + d * f + e * f, b * c + b * f + c * f, a * c + a * e + c * e, a * b + a * d + b * d,
        a * f, b * e, c * d
    };
    const std::array<std::array<double, 3>, 6> roots = {{
        {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, -1, 0}, {1, 0, -1}, {0, 1, -1}
    }};
    const std::array<std::array<double, 3>, 7> z = {{
        {1, 1, 1}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 1, 1}, {1, 0, 1}, {1, 1, 0}
    }};
    double A[3][3] = {};
    for (int k = 0; k < 6; ++k)
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                A[i][j] += om[k] * roots[k][i] * roots[k][j];
    const double detA =
        A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
        A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
        A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    const double sc = std::cbrt(detA);
    double N = 0.0, mu = 0.0;
    for (int i = 0; i < 7; ++i) {
        double w2 = 0.0;
        for (int r = 0; r < 3; ++r)
            for (int s = 0; s < 3; ++s)
                w2 += z[i][r] * (A[r][s] / sc) * z[i][s];
        double wi = std::sqrt(w2);
        N += qw[i] * wi;
        if (qw[i] > 0.0) mu = std::max(mu, wi / cw[i]);
    }
    return 8.0 * mu * mu * N;
}

double bct_sup_area(double t) {
    const double a = std::sqrt(2.0), c = std::sqrt(2.0) * t;
    return 4.0 * std::sqrt(2.0) * a * (c - a * a / (2.0 * c)) + 4.0 * a * a * std::sqrt(1.0 + (a * a) / (c * c));
}

} // namespace

int main() {
    const double s2 = std::sqrt(2.0);
    const double s3 = std::sqrt(3.0);
    const double s5 = std::sqrt(5.0);
    const double phi = 0.5 * (1.0 + s5);

    // T1 constants
    const double S_ball = 4.0 * PI;
    const double S_bezdek = 24.0 / s3;
    const double V_fcc = 4.0 * s2;
    const double S_isop_fcc = std::cbrt(36.0 * PI) * std::pow(V_fcc, 2.0 / 3.0);
    const double S_dodec = 60.0 * std::tan(PI / 5.0) / (phi * phi);
    const double S_cn_vol = 3.0 * std::cbrt(2.0) * (1.0 + 2.0 * s3);
    const double S_rd = 12.0 * s2;
    const double S_to = 4.0 * (2.0 * s3 + 1.0);
    const double alpha_rd = S_rd / (8.0 * PI);

    // Verify exact 1D numerical quadrature for draped vertical-wall integral (64-pt Gauss-Legendre / Simpson)
    const int M = 2000;
    const double d_test = 0.05;
    const double xt = 2.0 - 2.0 / (2.0 - d_test);
    const double zt = std::sqrt(2.0 - (2.0 - xt) * (2.0 - xt));
    auto x_curve = [&](double z) {
        if (z <= zt) return d_test + (xt - d_test) * (z / zt);
        return 2.0 - std::sqrt(2.0 - z * z);
    };
    auto dx_dz = [&](double z) {
        if (z <= zt) return (xt - d_test) / zt;
        return z / std::sqrt(2.0 - z * z);
    };
    // Composite Simpson integration of tilted area 8 * int_0^1 2*x(z)*sqrt(1+x'(z)^2) dz
    // and vertical area 4 * 2*sqrt(2) * int_0^1 (1 - x(z)) dz
    auto simpson = [&](auto fn, double a, double b) {
        double h = (b - a) / M;
        double sum = fn(a) + fn(b);
        for (int i = 1; i < M; ++i) sum += ((i % 2 == 0) ? 2.0 : 4.0) * fn(a + i * h);
        return sum * h / 3.0;
    };
    double A_tilt_num = 8.0 * (
        simpson([&](double z) { return 2.0 * x_curve(z) * std::sqrt(1.0 + dx_dz(z) * dx_dz(z)); }, 0.0, zt) +
        simpson([&](double z) { return 2.0 * x_curve(z) * std::sqrt(1.0 + dx_dz(z) * dx_dz(z)); }, zt, 1.0)
    );
    double A_vert_num = 8.0 * s2 * (
        simpson([&](double z) { return 1.0 - x_curve(z); }, 0.0, zt) +
        simpson([&](double z) { return 1.0 - x_curve(z); }, zt, 1.0)
    );
    double A_closed = draped_trimmed_area(d_test);
    double A_quad = 4.0 * d_test * d_test + A_tilt_num + A_vert_num;
    double err_t2_quad = std::abs(A_closed - A_quad);

    // Golden-section minimum of draped_trimmed_area(d)
    const double gr = 0.5 * (s5 - 1.0);
    double a = 0.001, b = 0.40;
    for (int it = 0; it < 120; ++it) {
        double c = b - gr * (b - a), d = a + gr * (b - a);
        if (draped_trimmed_area(c) < draped_trimmed_area(d)) b = d; else a = c;
    }
    const double d_trim_star = 0.5 * (a + b);
    const double A_trim_star = draped_trimmed_area(d_trim_star);

    // Golden-section minimum of flat_trap_area(d)
    a = 0.001; b = 0.25;
    for (int it = 0; it < 120; ++it) {
        double c = b - gr * (b - a), d = a + gr * (b - a);
        if (flat_trap_area(c) < flat_trap_area(d)) b = d; else a = c;
    }
    const double d_flat_star = 0.5 * (a + b);
    const double A_flat_star = flat_trap_area(d_flat_star);

    // T3: K_4 FCC, BCC, and BCT corner slopes
    const double k4_fcc = k4_area_over_r2({0, 1, 1, 1, 1, 0});
    const double k4_bcc = k4_area_over_r2({1, 1, 1, 1, 1, 1});
    const double h = 1e-6;
    const double t0 = 1.0;
    const double left_slope = (k4_area_over_r2({0, 1, 1, 1, 1, 0}) -
                               k4_area_over_r2({1 - (t0 - h) * (t0 - h), (t0 - h) * (t0 - h), (t0 - h) * (t0 - h),
                                                (t0 - h) * (t0 - h), (t0 - h) * (t0 - h), 1 - (t0 - h) * (t0 - h)})) / h;
    const double right_slope = (bct_sup_area(t0 + h) - bct_sup_area(t0)) / h;

    // Cavities
    const double cav_sph = 8.0 * PI - 12.0 * std::acos(1.0 / 3.0);
    const double cav_cub = 48.0 - 24.0 * s2;
    const double cav_oct = 8.0 * s3 - 4.0 * s2;

    std::cout << std::fixed << std::setprecision(15);
    std::cout << "{\n"
              << "  \"S_ball\": " << S_ball << ",\n"
              << "  \"S_bezdek\": " << S_bezdek << ",\n"
              << "  \"S_isop_fcc\": " << S_isop_fcc << ",\n"
              << "  \"S_dodec\": " << S_dodec << ",\n"
              << "  \"S_cn_vol\": " << S_cn_vol << ",\n"
              << "  \"S_rd\": " << S_rd << ",\n"
              << "  \"S_to\": " << S_to << ",\n"
              << "  \"alpha_rd\": " << alpha_rd << ",\n"
              << "  \"flat_d_star\": " << d_flat_star << ",\n"
              << "  \"flat_A_star\": " << A_flat_star << ",\n"
              << "  \"draped_d_star\": " << d_trim_star << ",\n"
              << "  \"draped_A_star\": " << A_trim_star << ",\n"
              << "  \"draped_dA_star\": " << (A_trim_star - S_rd) << ",\n"
              << "  \"draped_quad_err\": " << std::scientific << std::setprecision(6) << err_t2_quad << ",\n"
              << std::fixed << std::setprecision(15)
              << "  \"cav_sphere_net\": " << cav_sph << ",\n"
              << "  \"cav_cube_net\": " << cav_cub << ",\n"
              << "  \"cav_oct_net\": " << cav_oct << ",\n"
              << "  \"k4_fcc\": " << k4_fcc << ",\n"
              << "  \"k4_bcc\": " << k4_bcc << ",\n"
              << "  \"bct_left_slope\": " << left_slope << ",\n"
              << "  \"bct_right_slope\": " << right_slope << "\n"
              << "}\n";
    return 0;
}
