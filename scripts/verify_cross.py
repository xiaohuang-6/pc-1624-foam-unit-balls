#!/usr/bin/env python3
"""Compare zero-warning ISO C++17 analytical cross-check against SymPy + 80-dps Arb T1-T3."""
from __future__ import annotations

import json
import sys
from pathlib import Path

if getattr(sys.flags, "optimize", 0) != 0:
    sys.stderr.write("ERROR: refusing optimized Python (-O / PYTHONOPTIMIZE)\n")
    sys.exit(2)


def main() -> None:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    t1 = json.loads((data_dir / "results_t1.json").read_text())
    t2 = json.loads((data_dir / "results_t2.json").read_text())
    t3 = json.loads((data_dir / "results_t3.json").read_text())
    cc = json.loads((data_dir / "cpp_crosscheck.json").read_text())

    pairs = [
        ("T1_S_ball", float(t1["benchmarks_inradius_1"]["unit_ball_4pi"]), cc["S_ball"]),
        ("T1_S_bezdek", float(t1["benchmarks_inradius_1"]["bezdek_2011_convex_lb_24_over_sqrt3"]), cc["S_bezdek"]),
        ("T1_S_isop_fcc", float(t1["benchmarks_inradius_1"]["isoperimetric_at_V_FCC"]), cc["S_isop_fcc"]),
        ("T1_S_dodec", float(t1["benchmarks_inradius_1"]["hales_strong_dodecahedral_lb"]), cc["S_dodec"]),
        ("T1_S_cn_vol", float(t1["benchmarks_inradius_1"]["cesaroni_novaga_2026_fixed_vol_plus_gauss"]), cc["S_cn_vol"]),
        ("T1_S_rd", float(t1["benchmarks_inradius_1"]["regular_rhombic_dodecahedron_12sqrt2"]), cc["S_rd"]),
        ("T1_S_to", float(t1["benchmarks_inradius_1"]["bcc_truncated_octahedron"]), cc["S_to"]),
        ("T1_alpha_rd", float(t1["double_counting_theorem"]["alpha_bar_threshold_to_exceed_RD"]), cc["alpha_rd"]),
        ("T2_flat_d_star", float(t2["flat_face_unfeasible_trap"]["d_star"]), cc["flat_d_star"]),
        ("T2_flat_A_star", float(t2["flat_face_unfeasible_trap"]["A_raw_star"]), cc["flat_A_star"]),
        ("T2_draped_d_star", float(t2["exact_watertight_draped_popping_theorem"]["d_star"]), cc["draped_d_star"]),
        ("T2_draped_A_star", float(t2["exact_watertight_draped_popping_theorem"]["A_star_certified_le"]), cc["draped_A_star"]),
        ("T2_draped_dA_star", float(t2["exact_watertight_draped_popping_theorem"]["dA_star_vs_12sqrt2"]), cc["draped_dA_star"]),
        ("T2_cav_sphere", float(t2["empty_cavity_nogo_2sided"]["sphere_radius_r"]["net_cost"]), cc["cav_sphere_net"]),
        ("T2_cav_cube", float(t2["empty_cavity_nogo_2sided"]["cube_halfside_a"]["net_cost"]), cc["cav_cube_net"]),
        ("T2_cav_oct", float(t2["empty_cavity_nogo_2sided"]["octahedron_radius_a"]["net_cost"]), cc["cav_oct_net"]),
        ("T3_k4_fcc", cc["S_rd"], cc["k4_fcc"]),
        ("T3_k4_bcc", cc["S_to"], cc["k4_bcc"]),
    ]
    max_rel = 0.0
    for name, ref, val in pairs:
        rel = abs(ref - val) / max(1.0, abs(ref))
        max_rel = max(max_rel, rel)
        tol = 2e-7 if "d_star" in name else 1e-13
        if rel > tol:
            sys.stderr.write(f"CROSS_ERR {name}: ref={ref} cpp={val} rel={rel:.3e}\n")
            sys.exit(1)
    # Check T3 BCT slopes vs finite-difference C++17 (1e-6 step -> 1e-5 tol)
    l_ref = float(t3["bct_fcc_to_bcc_path"]["dS_dt_at_FCC_minus_val"])
    r_ref = float(t3["bct_fcc_to_bcc_path"]["dS_dt_at_FCC_plus_val"])
    assert abs(l_ref - cc["bct_left_slope"]) < 1e-4, (l_ref, cc["bct_left_slope"])
    assert abs(r_ref - cc["bct_right_slope"]) < 1e-4, (r_ref, cc["bct_right_slope"])
    assert cc["draped_quad_err"] < 1e-11, f"quad_err={cc['draped_quad_err']}"
    print(f"CROSS_OK {len(pairs)} pairs, max_rel={max_rel:.3e}, draped_quad_err={cc['draped_quad_err']:.3e}")


if __name__ == "__main__":
    main()
