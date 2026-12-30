// Zero-dependency ISO C++17 periodic non-manifold Plateau-foam minimal-surface solver
// with exact unit-ball obstacle constraints and certified facet-clearance bounds.
//
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o foam_solver src/foam_solver.cpp
//
// Solves: minimize (2 / NB) * sum_f Area(t_f) / R^2
//         subject to |x - (B[b] + w * P)| >= R for every point x on the foam.
//
// Supports:
//   --mesh <path>          input ASCII .mesh file
//   --refine <L>           number of 1-to-4 midpoint subdivisions (0..5)
//   --iters <N>            max BB-PGD iterations per stage (default 4000)
//   --tol <eps>            KKT projected-gradient inf-norm tolerance (default 1e-10)
//   --no-balls             disable unit-ball obstacle (sanity/Kelvin check)
//   --vol-fixed            project onto initial cell volumes (for Kelvin equal-volume check)
//   --scale a b c          multiply lattice rows/cols diagonally by (a,b,c) (tetragonal/orthorhombic)
//   --shear sxy sxz syz    upper-triangular shear applied to Cartesian coords
//   --keep-R               keep original R instead of shrinking/setting R = d_min/2
//   --json <path>          optional output JSON summary path
//   --quiet                suppress per-iteration trace

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    Vec3() = default;
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
};

inline double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline double norm2(const Vec3& a) { return dot(a, a); }
inline double norm(const Vec3& a) { return std::sqrt(norm2(a)); }

struct Mat3 {
    // Rows r[0], r[1], r[2]
    std::array<Vec3, 3> r;
    Vec3 row_mul(double i, double j, double k) const {
        return r[0] * i + r[1] * j + r[2] * k;
    }
    Vec3 row_mul_i(const std::array<int, 3>& w) const {
        return row_mul(static_cast<double>(w[0]), static_cast<double>(w[1]), static_cast<double>(w[2]));
    }
    double det() const {
        return dot(r[0], cross(r[1], r[2]));
    }
    Mat3 inv() const {
        double d = det();
        Mat3 m;
        Vec3 c0 = cross(r[1], r[2]);
        Vec3 c1 = cross(r[2], r[0]);
        Vec3 c2 = cross(r[0], r[1]);
        // columns of inv are c0/d, c1/d, c2/d
        m.r[0] = {c0.x / d, c1.x / d, c2.x / d};
        m.r[1] = {c0.y / d, c1.y / d, c2.y / d};
        m.r[2] = {c0.z / d, c1.z / d, c2.z / d};
        return m;
    }
    Vec3 vec_mul_right(const Vec3& v) const {
        // v * M (row vector times matrix)
        return r[0] * v.x + r[1] * v.y + r[2] * v.z;
    }
};

struct Tri {
    int v[3] = {0, 0, 0};
    std::array<int, 3> w[3];
    int b_pos = 0, b_neg = 0;
    int pid = 0;
    std::array<int, 3> wp = {0, 0, 0};
    std::array<int, 3> wn = {0, 0, 0};
};

// Exact closest point on triangle (a, b, c) to point p (Christer Ericson, Real-Time Collision Detection).
double dist_point_triangle(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    Vec3 ab = b - a;
    Vec3 ac = c - a;
    Vec3 ap = p - a;
    double d1 = dot(ab, ap);
    double d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return norm(p - a);

    Vec3 bp = p - b;
    double d3 = dot(ab, bp);
    double d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return norm(p - b);

    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        double v = d1 / (d1 - d3);
        return norm(p - (a + ab * v));
    }

    Vec3 cp = p - c;
    double d5 = dot(ab, cp);
    double d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return norm(p - c);

    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        double w = d2 / (d2 - d6);
        return norm(p - (a + ac * w));
    }

    double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return norm(p - (b + (c - b) * w));
    }

    double denom = 1.0 / (va + vb + vc);
    double v = vb * denom;
    double w = vc * denom;
    return norm(p - (a + ab * v + ac * w));
}

struct BallRef {
    int bi = 0;
    std::array<int, 3> w = {0, 0, 0};
    Vec3 c;
};

struct Foam {
    Mat3 P, P_inv;
    double R = 0.0;
    std::vector<Vec3> B;
    std::vector<Vec3> V;
    std::vector<Tri> T;
    // vertex classification: 0=interior, 1=triple-junction, 2=quad-vertex (4 edges)
    std::vector<int> vtype;
    // neighbor lists for smoothing (vid, dw) where neighbor pos = V[vid] + dw*P
    std::vector<std::vector<std::pair<int, std::array<int, 3>>>> vnbr_same;
    std::vector<std::vector<std::pair<int, std::array<int, 3>>>> vnbr_triple;
    // candidate ball centers near each vertex
    std::vector<std::vector<BallRef>> vballs;
    // unique ball images in bounding box for exact clearance check
    std::vector<BallRef> all_near_balls;
    std::vector<double> target_vols;

    bool load(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) return false;
        std::string tok;
        while (fin >> tok) {
            if (tok == "P") {
                for (int i = 0; i < 3; ++i) fin >> P.r[i].x >> P.r[i].y >> P.r[i].z;
                P_inv = P.inv();
            } else if (tok == "R") {
                fin >> R;
            } else if (tok == "NB") {
                int nb = 0; fin >> nb; B.reserve(nb);
            } else if (tok == "B") {
                Vec3 b; fin >> b.x >> b.y >> b.z; B.push_back(b);
            } else if (tok == "NV") {
                int nv = 0; fin >> nv; V.reserve(nv);
            } else if (tok == "V") {
                Vec3 v; fin >> v.x >> v.y >> v.z; V.push_back(v);
            } else if (tok == "NT") {
                int nt = 0; fin >> nt; T.reserve(nt);
            } else if (tok == "T") {
                Tri t;
                fin >> t.v[0] >> t.v[1] >> t.v[2];
                for (int k = 0; k < 3; ++k) fin >> t.w[k][0] >> t.w[k][1] >> t.w[k][2];
                fin >> t.b_pos >> t.b_neg >> t.pid;
                fin >> t.wp[0] >> t.wp[1] >> t.wp[2];
                fin >> t.wn[0] >> t.wn[1] >> t.wn[2];
                T.push_back(t);
            }
        }
        return !B.empty() && !V.empty() && !T.empty();
    }

    std::array<int, 3> nearest_wrap(const Vec3& x, const Vec3& v_ref) const {
        Vec3 df = P_inv.vec_mul_right(x - v_ref);
        return {
            static_cast<int>(std::llround(df.x)),
            static_cast<int>(std::llround(df.y)),
            static_cast<int>(std::llround(df.z))
        };
    }

    double min_ball_center_dist() const {
        double best = std::numeric_limits<double>::infinity();
        const int nb = static_cast<int>(B.size());
        for (int i = 0; i < nb; ++i) {
            for (int j = 0; j < nb; ++j) {
                Vec3 df = P_inv.vec_mul_right(B[i] - B[j]);
                int ci = static_cast<int>(std::llround(df.x));
                int cj = static_cast<int>(std::llround(df.y));
                int ck = static_cast<int>(std::llround(df.z));
                for (int a = ci - 2; a <= ci + 2; ++a)
                    for (int b = cj - 2; b <= cj + 2; ++b)
                        for (int c = ck - 2; c <= ck + 2; ++c) {
                            if (i == j && a == 0 && b == 0 && c == 0) continue;
                            Vec3 p = B[j] + P.row_mul(a, b, c);
                            double d = norm(p - B[i]);
                            if (d < best) best = d;
                        }
            }
        }
        return best;
    }

    void apply_linear_deform(const Mat3& M, bool keep_R) {
        // Apply Cartesian transform M (row-wise: x_new = x * M^T, i.e., x' = M * x)
        auto xform = [&](const Vec3& p) -> Vec3 {
            return {dot(M.r[0], p), dot(M.r[1], p), dot(M.r[2], p)};
        };
        for (int i = 0; i < 3; ++i) P.r[i] = xform(P.r[i]);
        P_inv = P.inv();
        for (auto& b : B) b = xform(b);
        for (auto& v : V) v = xform(v);
        if (!keep_R) {
            double dmin = min_ball_center_dist();
            R = 0.5 * dmin;
        }
    }

    void refine_once() {
        using EdgeKey = std::tuple<int, int, int, int, int>;
        auto make_key = [](int a, const std::array<int, 3>& wa, int b, const std::array<int, 3>& wb) -> EdgeKey {
            std::array<int, 3> dw1 = {wb[0] - wa[0], wb[1] - wa[1], wb[2] - wa[2]};
            std::array<int, 3> dw0 = {wa[0] - wb[0], wa[1] - wb[1], wa[2] - wb[2]};
            EdgeKey k1{a, b, dw1[0], dw1[1], dw1[2]};
            EdgeKey k2{b, a, dw0[0], dw0[1], dw0[2]};
            return (k1 <= k2) ? k1 : k2;
        };

        std::map<EdgeKey, int> mid_id;
        std::vector<Tri> Tnew;
        Tnew.reserve(T.size() * 4);

        auto get_mid = [&](int a, const std::array<int, 3>& wa, int b, const std::array<int, 3>& wb)
            -> std::pair<int, std::array<int, 3>> {
            Vec3 xa = V[a] + P.row_mul_i(wa);
            Vec3 xb = V[b] + P.row_mul_i(wb);
            Vec3 xm = (xa + xb) * 0.5;
            EdgeKey key = make_key(a, wa, b, wb);
            auto it = mid_id.find(key);
            int vid = -1;
            if (it == mid_id.end()) {
                Vec3 f = P_inv.vec_mul_right(xm);
                std::array<int, 3> w0 = {
                    static_cast<int>(std::floor(f.x + 0.5)),
                    static_cast<int>(std::floor(f.y + 0.5)),
                    static_cast<int>(std::floor(f.z + 0.5))
                };
                Vec3 v_red = xm - P.row_mul_i(w0);
                vid = static_cast<int>(V.size());
                V.push_back(v_red);
                mid_id[key] = vid;
                return {vid, w0};
            } else {
                vid = it->second;
                std::array<int, 3> w = nearest_wrap(xm, V[vid]);
                return {vid, w};
            }
        };

        for (const auto& t : T) {
            auto [m01, w01] = get_mid(t.v[0], t.w[0], t.v[1], t.w[1]);
            auto [m12, w12] = get_mid(t.v[1], t.w[1], t.v[2], t.w[2]);
            auto [m20, w20] = get_mid(t.v[2], t.w[2], t.v[0], t.w[0]);

            auto push = [&](int a, std::array<int, 3> wa,
                            int b, std::array<int, 3> wb,
                            int c, std::array<int, 3> wc) {
                Tri nt;
                nt.v[0] = a; nt.v[1] = b; nt.v[2] = c;
                nt.w[0] = wa; nt.w[1] = wb; nt.w[2] = wc;
                nt.b_pos = t.b_pos; nt.b_neg = t.b_neg;
                nt.pid = t.pid;
                nt.wp = t.wp; nt.wn = t.wn;
                Tnew.push_back(nt);
            };
            push(t.v[0], t.w[0], m01, w01, m20, w20);
            push(m01, w01, t.v[1], t.w[1], m12, w12);
            push(m20, w20, m12, w12, t.v[2], t.w[2]);
            push(m01, w01, m12, w12, m20, w20);
        }
        T.swap(Tnew);
    }

    void build_topology_and_obstacles(bool use_balls) {
        const int nv = static_cast<int>(V.size());
        std::vector<std::set<int>> v_pids(nv);
        for (const auto& t : T) {
            for (int k = 0; k < 3; ++k) v_pids[t.v[k]].insert(t.pid);
        }
        vtype.assign(nv, 0);
        for (int i = 0; i < nv; ++i) {
            int np = static_cast<int>(v_pids[i].size());
            if (np == 1) vtype[i] = 0;
            else if (np == 3) vtype[i] = 1;
            else vtype[i] = 2;
        }

        // Build adjacency lists for smoothing
        using Nbr = std::pair<int, std::array<int, 3>>;
        std::vector<std::set<Nbr>> adj_all(nv);
        std::map<std::tuple<int, int, int, int, int>, int> edge_pid_count;
        std::map<std::tuple<int, int, int, int, int>, std::set<int>> edge_pids;
        auto ekey = [](int a, const std::array<int, 3>& wa, int b, const std::array<int, 3>& wb) {
            std::array<int, 3> dw1 = {wb[0] - wa[0], wb[1] - wa[1], wb[2] - wa[2]};
            std::array<int, 3> dw0 = {wa[0] - wb[0], wa[1] - wb[1], wa[2] - wb[2]};
            std::tuple<int, int, int, int, int> k1{a, b, dw1[0], dw1[1], dw1[2]};
            std::tuple<int, int, int, int, int> k2{b, a, dw0[0], dw0[1], dw0[2]};
            return (k1 <= k2) ? k1 : k2;
        };
        for (const auto& t : T) {
            for (int k = 0; k < 3; ++k) {
                int a = t.v[k], b = t.v[(k + 1) % 3];
                auto wa = t.w[k], wb = t.w[(k + 1) % 3];
                std::array<int, 3> dw = {wb[0] - wa[0], wb[1] - wa[1], wb[2] - wa[2]};
                std::array<int, 3> ndw = {-dw[0], -dw[1], -dw[2]};
                adj_all[a].insert({b, dw});
                adj_all[b].insert({a, ndw});
                edge_pids[ekey(a, wa, b, wb)].insert(t.pid);
            }
        }
        vnbr_same.assign(nv, {});
        vnbr_triple.assign(nv, {});
        for (int i = 0; i < nv; ++i) {
            if (vtype[i] == 0) {
                for (const auto& nb : adj_all[i]) vnbr_same[i].push_back(nb);
            } else if (vtype[i] == 1) {
                for (const auto& nb : adj_all[i]) {
                    auto k = ekey(i, {0, 0, 0}, nb.first, nb.second);
                    if (edge_pids[k].size() == 3) vnbr_triple[i].push_back(nb);
                }
            }
        }

        // Candidate periodic ball images near each vertex (generous radius 1.8 * R)
        vballs.assign(nv, {});
        all_near_balls.clear();
        if (use_balls) {
            double rad_search = 1.85 * R;
            double cn0 = std::sqrt(P_inv.r[0].x * P_inv.r[0].x + P_inv.r[1].x * P_inv.r[1].x + P_inv.r[2].x * P_inv.r[2].x);
            double cn1 = std::sqrt(P_inv.r[0].y * P_inv.r[0].y + P_inv.r[1].y * P_inv.r[1].y + P_inv.r[2].y * P_inv.r[2].y);
            double cn2 = std::sqrt(P_inv.r[0].z * P_inv.r[0].z + P_inv.r[1].z * P_inv.r[1].z + P_inv.r[2].z * P_inv.r[2].z);
            int r0 = static_cast<int>(std::ceil(rad_search * cn0)) + 1;
            int r1 = static_cast<int>(std::ceil(rad_search * cn1)) + 1;
            int r2 = static_cast<int>(std::ceil(rad_search * cn2)) + 1;
            for (int i = 0; i < nv; ++i) {
                for (int bi = 0; bi < static_cast<int>(B.size()); ++bi) {
                    Vec3 df = P_inv.vec_mul_right(V[i] - B[bi]);
                    int ci = static_cast<int>(std::llround(df.x));
                    int cj = static_cast<int>(std::llround(df.y));
                    int ck = static_cast<int>(std::llround(df.z));
                    for (int a = ci - r0; a <= ci + r0; ++a)
                        for (int b = cj - r1; b <= cj + r1; ++b)
                            for (int c = ck - r2; c <= ck + r2; ++c) {
                                Vec3 bc = B[bi] + P.row_mul(a, b, c);
                                if (norm(V[i] - bc) <= rad_search) {
                                    vballs[i].push_back({bi, {a, b, c}, bc});
                                }
                            }
                }
            }
        }
    }

    // Refresh candidate balls near vertices (in case vertices drifted noticeably)
    void refresh_vballs(bool use_balls) {
        if (!use_balls) return;
        const int nv = static_cast<int>(V.size());
        double rad_search = 1.65 * R;
        double cn0 = std::sqrt(P_inv.r[0].x * P_inv.r[0].x + P_inv.r[1].x * P_inv.r[1].x + P_inv.r[2].x * P_inv.r[2].x);
        double cn1 = std::sqrt(P_inv.r[0].y * P_inv.r[0].y + P_inv.r[1].y * P_inv.r[1].y + P_inv.r[2].y * P_inv.r[2].y);
        double cn2 = std::sqrt(P_inv.r[0].z * P_inv.r[0].z + P_inv.r[1].z * P_inv.r[1].z + P_inv.r[2].z * P_inv.r[2].z);
        int r0 = static_cast<int>(std::ceil(rad_search * cn0)) + 1;
        int r1 = static_cast<int>(std::ceil(rad_search * cn1)) + 1;
        int r2 = static_cast<int>(std::ceil(rad_search * cn2)) + 1;
        for (int i = 0; i < nv; ++i) {
            vballs[i].clear();
            for (int bi = 0; bi < static_cast<int>(B.size()); ++bi) {
                Vec3 df = P_inv.vec_mul_right(V[i] - B[bi]);
                int ci = static_cast<int>(std::llround(df.x));
                int cj = static_cast<int>(std::llround(df.y));
                int ck = static_cast<int>(std::llround(df.z));
                for (int a = ci - r0; a <= ci + r0; ++a)
                    for (int b = cj - r1; b <= cj + r1; ++b)
                        for (int c = ck - r2; c <= ck + r2; ++c) {
                            Vec3 bc = B[bi] + P.row_mul(a, b, c);
                            if (norm(V[i] - bc) <= rad_search) {
                                vballs[i].push_back({bi, {a, b, c}, bc});
                            }
                        }
            }
        }
    }

    void project_onto_obstacles(std::vector<Vec3>& X, bool use_balls, double obs_R) const {
        if (!use_balls) return;
        const int nv = static_cast<int>(X.size());
        for (int i = 0; i < nv; ++i) {
            for (int pass = 0; pass < 3; ++pass) {
                bool moved = false;
                for (const auto& br : vballs[i]) {
                    Vec3 d = X[i] - br.c;
                    double l = norm(d);
                    if (l < obs_R) {
                        if (l > 1e-15) X[i] = br.c + d * (obs_R / l);
                        moved = true;
                    }
                }
                if (!moved) break;
            }
        }
    }

    double area_and_grad(const std::vector<Vec3>& X, std::vector<Vec3>& G) const {
        const int nv = static_cast<int>(X.size());
        G.assign(nv, {0.0, 0.0, 0.0});
        double total = 0.0;
        for (const auto& t : T) {
            Vec3 x0 = X[t.v[0]] + P.row_mul_i(t.w[0]);
            Vec3 x1 = X[t.v[1]] + P.row_mul_i(t.w[1]);
            Vec3 x2 = X[t.v[2]] + P.row_mul_i(t.w[2]);
            Vec3 e1 = x1 - x0;
            Vec3 e2 = x2 - x0;
            Vec3 cr = cross(e1, e2);
            double dbl = norm(cr);
            total += 0.5 * dbl;
            if (dbl > 1e-18) {
                Vec3 n = cr * (0.5 / dbl); // 0.5 * unit normal
                // d(Area)/dx0 = n x (x2 - x1), d(Area)/dx1 = n x (x0 - x2), d(Area)/dx2 = n x (x1 - x0)
                G[t.v[0]] += cross(n, x2 - x1);
                G[t.v[1]] += cross(n, x0 - x2);
                G[t.v[2]] += cross(n, x1 - x0);
            }
        }
        return total;
    }

    std::vector<double> cell_volumes(const std::vector<Vec3>& X) const {
        std::vector<double> vols(B.size(), 0.0);
        for (const auto& t : T) {
            Vec3 x0 = X[t.v[0]] + P.row_mul_i(t.w[0]);
            Vec3 x1 = X[t.v[1]] + P.row_mul_i(t.w[1]);
            Vec3 x2 = X[t.v[2]] + P.row_mul_i(t.w[2]);
            Vec3 cn = B[t.b_neg] + P.row_mul_i(t.wn);
            Vec3 cp = B[t.b_pos] + P.row_mul_i(t.wp);
            vols[t.b_neg] += dot(x0 - cn, cross(x1 - cn, x2 - cn)) / 6.0;
            vols[t.b_pos] -= dot(x0 - cp, cross(x1 - cp, x2 - cp)) / 6.0;
        }
        return vols;
    }

    void project_volumes(std::vector<Vec3>& X, bool use_balls, double obs_R) const {
        const int nb = static_cast<int>(B.size());
        if (nb == 1) return; // single cell volume is identically |det(P)|!
        const int nv = static_cast<int>(X.size());
        for (int it = 0; it < 6; ++it) {
            std::vector<double> vols = cell_volumes(X);
            double max_err = 0.0;
            for (int b = 0; b < nb; ++b) max_err = std::max(max_err, std::abs(vols[b] - target_vols[b]));
            if (max_err < 1e-13) break;
            // Compute volume gradients for each body (only need nb-1 independent constraints)
            std::vector<std::vector<Vec3>> dV(nb, std::vector<Vec3>(nv, {0, 0, 0}));
            for (const auto& t : T) {
                Vec3 x0 = X[t.v[0]] + P.row_mul_i(t.w[0]);
                Vec3 x1 = X[t.v[1]] + P.row_mul_i(t.w[1]);
                Vec3 x2 = X[t.v[2]] + P.row_mul_i(t.w[2]);
                Vec3 cr = cross(x1 - x0, x2 - x0); // points b_neg -> b_pos
                Vec3 gv = cr * (1.0 / 6.0);
                for (int k = 0; k < 3; ++k) {
                    dV[t.b_neg][t.v[k]] += gv;
                    dV[t.b_pos][t.v[k]] -= gv;
                }
            }
            // Simple Gauss-Seidel constraint projection
            for (int b = 0; b < nb - 1; ++b) {
                double err = vols[b] - target_vols[b];
                double g2 = 0.0;
                for (int i = 0; i < nv; ++i) g2 += norm2(dV[b][i]);
                if (g2 > 1e-20) {
                    double lam = err / g2;
                    for (int i = 0; i < nv; ++i) X[i] -= dV[b][i] * lam;
                }
            }
            project_onto_obstacles(X, use_balls, obs_R);
        }
    }

    // Compute projected KKT gradient (removing inward normal component at active obstacle constraints)
    void project_gradient(const std::vector<Vec3>& X, const std::vector<Vec3>& G,
                          std::vector<Vec3>& GP, bool use_balls, double obs_R, int& n_active) const {
        const int nv = static_cast<int>(X.size());
        GP = G;
        n_active = 0;
        if (!use_balls) return;
        const double active_tol = 1e-11 * obs_R;
        for (int i = 0; i < nv; ++i) {
            bool is_act = false;
            // Up to 2 passes for rare kissing-point double contact
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& br : vballs[i]) {
                    Vec3 d = X[i] - br.c;
                    double l = norm(d);
                    if (l <= obs_R + active_tol) {
                        Vec3 n = d * (1.0 / l);
                        double gn = dot(GP[i], n);
                        if (gn > 0.0) { // -GP points inward -> remove it
                            GP[i] -= n * gn;
                            is_act = true;
                        }
                    }
                }
            }
            if (is_act) ++n_active;
        }
    }

    // Tangential vertex smoothing to keep triangle aspect ratios crisp without distorting surface geometry
    void tangential_smooth(double weight, bool use_balls, double obs_R) {
        const int nv = static_cast<int>(V.size());
        // Compute area-weighted normal per interior vertex
        std::vector<Vec3> vn(nv, {0, 0, 0});
        for (const auto& t : T) {
            Vec3 x0 = V[t.v[0]] + P.row_mul_i(t.w[0]);
            Vec3 x1 = V[t.v[1]] + P.row_mul_i(t.w[1]);
            Vec3 x2 = V[t.v[2]] + P.row_mul_i(t.w[2]);
            Vec3 cr = cross(x1 - x0, x2 - x0);
            for (int k = 0; k < 3; ++k) vn[t.v[k]] += cr;
        }
        std::vector<Vec3> Vnew = V;
        for (int i = 0; i < nv; ++i) {
            if (vtype[i] == 0 && !vnbr_same[i].empty()) {
                Vec3 avg{0, 0, 0};
                for (const auto& nb : vnbr_same[i]) {
                    avg += (V[nb.first] + P.row_mul_i(nb.second)) - V[i];
                }
                avg = avg * (1.0 / static_cast<double>(vnbr_same[i].size()));
                double nlen = norm(vn[i]);
                if (nlen > 1e-18) {
                    Vec3 n = vn[i] * (1.0 / nlen);
                    Vec3 tang = avg - n * dot(avg, n);
                    Vnew[i] = V[i] + tang * weight;
                }
            } else if (vtype[i] == 1 && vnbr_triple[i].size() == 2) {
                Vec3 d0 = (V[vnbr_triple[i][0].first] + P.row_mul_i(vnbr_triple[i][0].second)) - V[i];
                Vec3 d1 = (V[vnbr_triple[i][1].first] + P.row_mul_i(vnbr_triple[i][1].second)) - V[i];
                Vec3 tang = d1 - d0;
                double tl = norm(tang);
                if (tl > 1e-18) {
                    Vec3 tunit = tang * (1.0 / tl);
                    Vec3 avg = (d0 + d1) * 0.5;
                    Vnew[i] = V[i] + tunit * (dot(avg, tunit) * weight);
                }
            }
        }
        project_onto_obstacles(Vnew, use_balls, obs_R);
        V.swap(Vnew);
    }

    struct Stats {
        double area_raw = 0.0;
        double area_cert = 0.0;
        double r_min = 0.0;
        double r_min_ratio = 0.0;
        double kkt_inf = 0.0;
        double kkt_l2 = 0.0;
        double contact_area_frac = 0.0;
        double min_edge = 0.0;
        double max_edge = 0.0;
        double min_angle_deg = 0.0;
        double min_vol = 0.0;
        double max_vol = 0.0;
        double vol_spread = 0.0;
        int n_active = 0;
        int n_touch_verts = 0;
        int n_contact_tris = 0;
        int n_verts = 0;
        int n_tris = 0;
    };

    Stats compute_stats(bool use_balls, bool vol_fixed, double obs_R) const {
        Stats s;
        s.n_verts = static_cast<int>(V.size());
        s.n_tris = static_cast<int>(T.size());
        std::vector<Vec3> G, GP;
        double A = area_and_grad(V, G);
        s.area_raw = (2.0 * A / static_cast<double>(B.size())) / (R * R);
        project_gradient(V, G, GP, use_balls, obs_R, s.n_active);
        (void)vol_fixed;
        double g2 = 0.0, ginf = 0.0;
        for (int i = 0; i < s.n_verts; ++i) {
            double ln = norm(GP[i]);
            g2 += ln * ln;
            if (ln > ginf) ginf = ln;
        }
        // Normalize gradient by 1/R so it is dimensionless
        s.kkt_l2 = std::sqrt(g2) / R;
        s.kkt_inf = ginf / R;

        // Touching vertices
        std::vector<bool> vtouch(s.n_verts, false);
        if (use_balls) {
            for (int i = 0; i < s.n_verts; ++i) {
                for (const auto& br : vballs[i]) {
                    if (norm(V[i] - br.c) <= R + 1e-9 * R) {
                        vtouch[i] = true;
                        ++s.n_touch_verts;
                        break;
                    }
                }
            }
        }

        // Exact facet clearance r_min, contact area, edge lengths, min angle
        double rmin = std::numeric_limits<double>::infinity();
        double contact_A = 0.0;
        double emin = std::numeric_limits<double>::infinity();
        double emax = 0.0;
        double amin_deg = 180.0;
        for (const auto& t : T) {
            Vec3 x0 = V[t.v[0]] + P.row_mul_i(t.w[0]);
            Vec3 x1 = V[t.v[1]] + P.row_mul_i(t.w[1]);
            Vec3 x2 = V[t.v[2]] + P.row_mul_i(t.w[2]);
            double ta = 0.5 * norm(cross(x1 - x0, x2 - x0));
            if (vtouch[t.v[0]] && vtouch[t.v[1]] && vtouch[t.v[2]]) {
                contact_A += ta;
                ++s.n_contact_tris;
            }
            double l01 = norm(x1 - x0), l12 = norm(x2 - x1), l20 = norm(x0 - x2);
            emin = std::min(emin, std::min({l01, l12, l20}));
            emax = std::max(emax, std::max({l01, l12, l20}));
            if (l01 > 1e-18 && l12 > 1e-18 && l20 > 1e-18) {
                auto ang = [](const Vec3& u, const Vec3& v) {
                    double c = dot(u, v) / (norm(u) * norm(v));
                    c = std::max(-1.0, std::min(1.0, c));
                    return std::acos(c) * (180.0 / 3.14159265358979323846);
                };
                amin_deg = std::min(amin_deg, std::min({ang(x1 - x0, x2 - x0), ang(x0 - x1, x2 - x1), ang(x0 - x2, x1 - x2)}));
            }
            if (use_balls) {
                // Check the two owning balls PLUS any nearby ball images of vertex 0!
                Vec3 cn = B[t.b_neg] + P.row_mul_i(t.wn);
                Vec3 cp = B[t.b_pos] + P.row_mul_i(t.wp);
                rmin = std::min(rmin, dist_point_triangle(cn, x0, x1, x2));
                rmin = std::min(rmin, dist_point_triangle(cp, x0, x1, x2));
                Vec3 shift0 = P.row_mul_i(t.w[0]);
                for (const auto& br : vballs[t.v[0]]) {
                    rmin = std::min(rmin, dist_point_triangle(br.c + shift0, x0, x1, x2));
                }
            }
        }
        s.r_min = use_balls ? rmin : R;
        s.r_min_ratio = s.r_min / R;
        s.area_cert = s.area_raw / (s.r_min_ratio * s.r_min_ratio);
        s.contact_area_frac = (A > 0) ? contact_A / A : 0.0;
        s.min_edge = emin / R;
        s.max_edge = emax / R;
        s.min_angle_deg = amin_deg;

        auto vols = cell_volumes(V);
        double detP = std::abs(P.det());
        double scaleV = 1.0 / (R * R * R);
        s.min_vol = (*std::min_element(vols.begin(), vols.end())) * scaleV;
        s.max_vol = (*std::max_element(vols.begin(), vols.end())) * scaleV;
        s.vol_spread = s.max_vol - s.min_vol;
        (void)detP;
        return s;
    }

    int optimize(int max_iters, double tol, bool use_balls, bool vol_fixed, bool quiet, int smooth_until, double obs_R) {
        std::vector<Vec3> G, GP, Vprev, GPprev, Vtrial, Gtmp;
        double f = area_and_grad(V, G);
        int n_act = 0;
        project_gradient(V, G, GP, use_balls, obs_R, n_act);
        double alpha = 0.25;
        int it = 0;
        for (it = 0; it < max_iters; ++it) {
            if (it > 0 && it % 100 == 0) refresh_vballs(use_balls);
            if (it < smooth_until && it > 0 && it % 20 == 0) {
                tangential_smooth(0.30, use_balls, obs_R);
                if (vol_fixed) project_volumes(V, use_balls, obs_R);
                f = area_and_grad(V, G);
                project_gradient(V, G, GP, use_balls, obs_R, n_act);
                Vprev.clear();
            }
            double ginf = 0.0;
            for (const auto& g : GP) {
                double ln = norm(g);
                if (ln > ginf) ginf = ln;
            }
            if (ginf / R < tol && it >= smooth_until) break;

            // BB step size from previous iteration
            if (!Vprev.empty()) {
                double sy = 0.0, ss = 0.0, yy = 0.0;
                for (size_t i = 0; i < V.size(); ++i) {
                    Vec3 sv = V[i] - Vprev[i];
                    Vec3 yv = GP[i] - GPprev[i];
                    sy += dot(sv, yv);
                    ss += norm2(sv);
                    yy += norm2(yv);
                }
                if (sy > 1e-30) {
                    alpha = (it % 2 == 0) ? (ss / sy) : (sy / std::max(yy, 1e-30));
                    alpha = std::max(1e-6, std::min(alpha, 50.0));
                } else {
                    alpha = 0.25;
                }
            }

            // Projected Armijo backtracking line search (with displacement safeguard)
            double gmax_disp = 0.0;
            for (const auto& g : GP) gmax_disp = std::max(gmax_disp, norm(g));
            double step = alpha;
            if (gmax_disp * step > 0.1 * R) step = (0.1 * R) / gmax_disp;
            bool accepted = false;
            double f_new = f;
            Vtrial.resize(V.size());
            for (int ls = 0; ls < 32; ++ls) {
                for (size_t i = 0; i < V.size(); ++i) Vtrial[i] = V[i] - GP[i] * step;
                project_onto_obstacles(Vtrial, use_balls, obs_R);
                if (vol_fixed) project_volumes(Vtrial, use_balls, obs_R);
                double ft = area_and_grad(Vtrial, Gtmp);
                double dec_ref = 0.0;
                for (size_t i = 0; i < V.size(); ++i) dec_ref += dot(G[i], V[i] - Vtrial[i]);
                if (ft <= f - 1e-4 * std::max(0.0, dec_ref) || ft < f - 1e-15) {
                    f_new = ft;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if (!accepted) {
                if (!quiet) {
                    std::cout << "  [line search stalled at it=" << it
                              << " ginf/R=" << ginf / R << "]\n";
                }
                if (it >= smooth_until) break;
                Vprev.clear();
                alpha = 0.05;
                continue;
            }
            Vprev = V;
            GPprev = GP;
            V.swap(Vtrial);
            G.swap(Gtmp);
            f = f_new;
            project_gradient(V, G, GP, use_balls, obs_R, n_act);

            if (!quiet && (it % 200 == 0 || it == max_iters - 1)) {
                double a_unit = (2.0 * f / static_cast<double>(B.size())) / (R * R);
                std::cout << "  it=" << std::setw(5) << it
                          << " A=" << std::fixed << std::setprecision(10) << a_unit
                          << " ginf/R=" << std::scientific << std::setprecision(3) << (ginf / R)
                          << " act=" << n_act << "\n";
            }
        }
        return it;
    }
};

} // namespace

int main(int argc, char** argv) {
    std::string mesh_path, json_path;
    int refine = 0;
    int max_iters = 4000;
    double tol = 1e-10;
    bool use_balls = true;
    bool vol_fixed = false;
    bool quiet = false;
    bool keep_R = false;
    double sx = 1.0, sy = 1.0, sz = 1.0;
    double shxy = 0.0, shxz = 0.0, shyz = 0.0;
    double obs_scale = 1.0;
    bool check_grad = false;
    bool do_deform = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mesh" && i + 1 < argc) mesh_path = argv[++i];
        else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--refine" && i + 1 < argc) refine = std::stoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) max_iters = std::stoi(argv[++i]);
        else if (a == "--tol" && i + 1 < argc) tol = std::stod(argv[++i]);
        else if (a == "--obs-scale" && i + 1 < argc) obs_scale = std::stod(argv[++i]);
        else if (a == "--check-grad") check_grad = true;
        else if (a == "--no-balls") use_balls = false;
        else if (a == "--vol-fixed") vol_fixed = true;
        else if (a == "--quiet") quiet = true;
        else if (a == "--keep-R") keep_R = true;
        else if (a == "--scale" && i + 3 < argc) {
            sx = std::stod(argv[++i]); sy = std::stod(argv[++i]); sz = std::stod(argv[++i]);
            do_deform = true;
        } else if (a == "--shear" && i + 3 < argc) {
            shxy = std::stod(argv[++i]); shxz = std::stod(argv[++i]); shyz = std::stod(argv[++i]);
            do_deform = true;
        } else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 2;
        }
    }
    if (mesh_path.empty()) {
        std::cerr << "Usage: foam_solver --mesh <file.mesh> [--refine L] [--iters N] [--tol eps] [--json out.json]\n";
        return 2;
    }

    Foam foam;
    if (!foam.load(mesh_path)) {
        std::cerr << "Failed to load mesh: " << mesh_path << "\n";
        return 1;
    }
    if (do_deform) {
        Mat3 M;
        M.r[0] = {sx, shxy, shxz};
        M.r[1] = {0.0, sy, shyz};
        M.r[2] = {0.0, 0.0, sz};
        foam.apply_linear_deform(M, keep_R);
    }
    foam.target_vols = foam.cell_volumes(foam.V);

    if (check_grad) {
        std::vector<Vec3> G, Gp, Gm;
        foam.area_and_grad(foam.V, G);
        double eps = 1e-7;
        double max_err = 0.0;
        for (size_t i = 0; i < foam.V.size(); ++i) {
            for (int c = 0; c < 3; ++c) {
                std::vector<Vec3> Xp = foam.V, Xm = foam.V;
                if (c == 0) { Xp[i].x += eps; Xm[i].x -= eps; }
                else if (c == 1) { Xp[i].y += eps; Xm[i].y -= eps; }
                else { Xp[i].z += eps; Xm[i].z -= eps; }
                double fp = foam.area_and_grad(Xp, Gp);
                double fm = foam.area_and_grad(Xm, Gm);
                double fd = (fp - fm) / (2.0 * eps);
                double an = (c == 0) ? G[i].x : (c == 1 ? G[i].y : G[i].z);
                max_err = std::max(max_err, std::abs(fd - an));
            }
        }
        std::cout << "GRAD_CHECK max_abs_err=" << std::scientific << std::setprecision(3) << max_err << "\n";
        if (max_err > 1e-7) return 3;
    }

    // Progressive multigrid-like refinement: optimize at level 0, 1, ..., refine!
    const double obs_R = foam.R * obs_scale;
    int total_iters = 0;
    std::vector<Foam::Stats> level_stats;
    for (int lv = 0; lv <= refine; ++lv) {
        if (lv > 0) foam.refine_once();
        foam.build_topology_and_obstacles(use_balls);
        foam.project_onto_obstacles(foam.V, use_balls, obs_R);
        int lv_iters = (lv < refine) ? std::min(max_iters, 800) : max_iters;
        int sm_until = (lv < refine) ? (lv_iters / 2) : std::min(max_iters / 3, 500);
        if (!quiet) {
            std::cout << "[Level " << lv << "] NV=" << foam.V.size()
                      << " NT=" << foam.T.size() << " R=" << std::setprecision(12) << foam.R
                      << " obs_R=" << obs_R << "\n";
        }
        int used = foam.optimize(lv_iters, (lv < refine) ? std::max(tol * 100.0, 1e-8) : tol,
                                 use_balls, vol_fixed, quiet, sm_until, obs_R);
        total_iters += used;
        Foam::Stats st = foam.compute_stats(use_balls, vol_fixed, obs_R);
        level_stats.push_back(st);
        if (!quiet) {
            std::cout << "  => L" << lv << ": A_raw=" << std::fixed << std::setprecision(10) << st.area_raw
                      << " A_cert=" << st.area_cert
                      << " r_min/R=" << std::setprecision(9) << st.r_min_ratio
                      << " contact=" << std::setprecision(5) << st.contact_area_frac * 100.0 << "%"
                      << " kkt_inf=" << std::scientific << std::setprecision(2) << st.kkt_inf
                      << " ang_min=" << std::fixed << std::setprecision(2) << st.min_angle_deg
                      << " vol=[" << std::setprecision(6) << st.min_vol << "," << st.max_vol << "]"
                      << " iters=" << used << "\n";
        }
    }

    const Foam::Stats& fs = level_stats.back();
    std::cout << std::fixed << std::setprecision(12)
              << "FINAL mesh=" << mesh_path
              << " refine=" << refine
              << " NB=" << foam.B.size()
              << " NV=" << fs.n_verts
              << " NT=" << fs.n_tris
              << " A_raw=" << fs.area_raw
              << " A_cert=" << fs.area_cert
              << " r_min_ratio=" << fs.r_min_ratio
              << " contact_frac=" << std::setprecision(8) << fs.contact_area_frac
              << " min_edge=" << fs.min_edge
              << " max_edge=" << fs.max_edge
              << " min_angle_deg=" << std::setprecision(4) << fs.min_angle_deg
              << " min_vol=" << std::setprecision(10) << fs.min_vol
              << " max_vol=" << fs.max_vol
              << " kkt_inf=" << std::scientific << std::setprecision(3) << fs.kkt_inf
              << " kkt_l2=" << fs.kkt_l2
              << " touch_verts=" << fs.n_touch_verts
              << " contact_tris=" << fs.n_contact_tris
              << " total_iters=" << total_iters << "\n";

    if (!json_path.empty()) {
        std::ofstream jout(json_path);
        jout << std::fixed << std::setprecision(15);
        jout << "{\n";
        jout << "  \"mesh\": \"" << mesh_path << "\",\n";
        jout << "  \"refine\": " << refine << ",\n";
        jout << "  \"use_balls\": " << (use_balls ? "true" : "false") << ",\n";
        jout << "  \"vol_fixed\": " << (vol_fixed ? "true" : "false") << ",\n";
        jout << "  \"scale\": [" << sx << ", " << sy << ", " << sz << "],\n";
        jout << "  \"shear\": [" << shxy << ", " << shxz << ", " << shyz << "],\n";
        jout << "  \"n_balls\": " << foam.B.size() << ",\n";
        jout << "  \"R\": " << foam.R << ",\n";
        jout << "  \"total_iters\": " << total_iters << ",\n";
        jout << "  \"area_raw\": " << fs.area_raw << ",\n";
        jout << "  \"area_cert\": " << fs.area_cert << ",\n";
        jout << "  \"r_min_ratio\": " << fs.r_min_ratio << ",\n";
        jout << "  \"contact_area_frac\": " << fs.contact_area_frac << ",\n";
        jout << "  \"min_edge\": " << fs.min_edge << ",\n";
        jout << "  \"max_edge\": " << fs.max_edge << ",\n";
        jout << "  \"min_angle_deg\": " << fs.min_angle_deg << ",\n";
        jout << "  \"min_vol\": " << fs.min_vol << ",\n";
        jout << "  \"max_vol\": " << fs.max_vol << ",\n";
        jout << "  \"vol_spread\": " << fs.vol_spread << ",\n";
        jout << "  \"n_active\": " << fs.n_active << ",\n";
        jout << "  \"n_touch_verts\": " << fs.n_touch_verts << ",\n";
        jout << "  \"n_contact_tris\": " << fs.n_contact_tris << ",\n";
        jout << "  \"n_verts\": " << fs.n_verts << ",\n";
        jout << "  \"n_tris\": " << fs.n_tris << ",\n";
        jout << std::scientific << std::setprecision(8);
        jout << "  \"kkt_inf\": " << fs.kkt_inf << ",\n";
        jout << "  \"kkt_l2\": " << fs.kkt_l2 << ",\n";
        jout << std::fixed << std::setprecision(15);
        jout << "  \"levels\": [\n";
        for (size_t i = 0; i < level_stats.size(); ++i) {
            const auto& st = level_stats[i];
            jout << "    {\"level\": " << i << ", \"n_verts\": " << st.n_verts
                 << ", \"n_tris\": " << st.n_tris
                 << ", \"area_raw\": " << st.area_raw
                 << ", \"area_cert\": " << st.area_cert
                 << ", \"r_min_ratio\": " << st.r_min_ratio
                 << ", \"contact_area_frac\": " << st.contact_area_frac
                 << ", \"kkt_inf\": " << std::scientific << std::setprecision(8) << st.kkt_inf
                 << std::fixed << std::setprecision(15) << "}"
                 << (i + 1 < level_stats.size() ? "," : "") << "\n";
        }
        jout << "  ]\n}\n";
    }
    return 0;
}
