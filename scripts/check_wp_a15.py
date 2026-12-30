#!/usr/bin/env python3
"""Verify exact A15 Weaire-Phelan flat-face Voronoi cell benchmark (inradius 1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

if getattr(sys.flags, "optimize", 0) != 0:
    sys.stderr.write("ERROR: refusing optimized Python (-O / PYTHONOPTIMIZE)\n")
    sys.exit(2)

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/wp_a15_benchmark.json")
    sites = np.array([
        [0.0, 0.0, 0.0], [1.0, 1.0, 1.0],
        [1.0, 0.0, 0.5], [1.0, 0.0, 1.5],
        [0.5, 1.0, 0.0], [1.5, 1.0, 0.0],
        [0.0, 0.5, 1.0], [0.0, 1.5, 1.0],
    ])
    pts = [s + np.array([2 * i, 2 * j, 2 * k])
           for i in range(-1, 3) for j in range(-1, 3) for k in range(-1, 3)
           for s in sites]

    def vor(c: np.ndarray) -> tuple[float, float, float]:
        hs = []
        dmin = 1e9
        for p in pts:
            v = p - c
            d = float(np.linalg.norm(v))
            if d < 1e-8 or d > 3.0:
                continue
            dmin = min(dmin, d)
            hs.append([v[0], v[1], v[2], -0.5 * float(np.dot(v, v))])
        hsi = HalfspaceIntersection(np.array(hs), np.zeros(3))
        hull = ConvexHull(hsi.intersections)
        return float(hull.volume), float(hull.area), 0.5 * dmin

    v1, s1, r1 = vor(sites[0])
    v2, s2, r2 = vor(sites[2])
    r_eq = min(r1, r2)
    v_avg = (2 * v1 + 6 * v2) / 8.0
    s_avg = (2 * s1 + 6 * s2) / 8.0
    res = {
        "type_I_count": 2,
        "type_I_volume": v1,
        "type_I_area": s1,
        "type_I_inradius": r1,
        "type_II_count": 6,
        "type_II_volume": v2,
        "type_II_area": s2,
        "type_II_inradius": r2,
        "common_max_equal_ball_radius": r_eq,
        "avg_volume": v_avg,
        "avg_area_flat": s_avg,
        "flat_isop_ratio_S_over_V23": s_avg / (v_avg ** (2.0 / 3.0)),
        "scaled_to_unit_ball_area_flat": s_avg / (r_eq * r_eq),
        "equal_ball_packing_density": (4.0 * np.pi / 3.0) * (r_eq ** 3) / v_avg,
    }
    assert abs(v_avg - 1.0) < 1e-12
    assert abs(r_eq - 0.5) < 1e-12
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WP_A15 OK: flat scaled area = {res['scaled_to_unit_ball_area_flat']:.10f}")


if __name__ == "__main__":
    main()
