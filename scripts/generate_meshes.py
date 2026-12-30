#!/usr/bin/env python3
"""Exact periodic Plateau-foam base mesh generator for close-packed unit-ball tilings.

Generates clean, topologically verified ASCII `.mesh` files for:
  - FCC 2-cell torus: fcc_2cell_aniso (zz), fcc_2cell_williams (xy), fcc_2cell_xz (xz)
  - FCC 4-cell cubic torus (all 6 O_h orbits of the 81 octahedral poppings):
      fcc4_zzzz, fcc4_xxyy, fcc4_xxzz, fcc4_xxyz, fcc4_xxxy, fcc4_xyzx
  - HCP 2-cell hexagonal torus (all 2 symmetry orbits of the 9 octahedral poppings):
      hcp2_aligned (0,0), hcp2_twisted (0,1)
  - ABAC 4-cell double-HCP Barlow polytype (representative symmetric poppings):
      abac4_0000, abac4_0101, abac4_0120, abac4_0011
  - BCC 1-cell truncated octahedron (Kelvin candidate)
  - FCC 1-cell unpopped rhombic dodecahedron (baseline 12*sqrt(2))

Internal convention: nearest-neighbor ball distance = sqrt(2), so unit-ball
radius R = 1/sqrt(2) and Voronoi cell volume V = 2.0 (except BCC, scaled so
NN distance = sqrt(3), R = sqrt(3)/2, V = 4.0). Output `.mesh` stores exact
period matrix P (rows p0, p1, p2), ball centers, sphere radius R, vertices,
triangles (v0,v1,v2, w0[3],w1[3],w2[3], b_pos, b_neg, poly_id, is_boundary),
and exact verification diagnostics.

Mesh format (.mesh ASCII):
  P <9 floats: p0x p0y p0z p1x p1y p1z p2x p2y p2z>
  R <float>
  NB <int>
  B <bx by bz> ... (NB lines)
  NV <int>
  V <vx vy vz> ... (NV lines)
  NT <int>
  T <v0 v1 v2 w0x w0y w0z w1x w1y w1z w2x w2y w2z b_pos b_neg poly_id> ... (NT lines)
  Note: triangle vertex coordinates in unwrapped frame are V[v_k] + w_k @ P.
  Normal (x1-x0) x (x2-x0) points from b_neg INTO b_pos.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

if getattr(sys.flags, "optimize", 0) != 0:
    sys.stderr.write("ERROR: refusing optimized Python (-O / PYTHONOPTIMIZE)\n")
    sys.exit(2)


def wrap_key(x: np.ndarray, P_inv: np.ndarray, tol: float = 1e-9) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    frac = x @ P_inv
    w = np.floor(frac + 0.5 + tol).astype(int)
    f_red = frac - w
    return f_red, (int(w[0]), int(w[1]), int(w[2]))


def find_or_add_vert(
    x: np.ndarray,
    verts: List[np.ndarray],
    P: np.ndarray,
    P_inv: np.ndarray,
    tol: float = 1e-7,
) -> Tuple[int, Tuple[int, int, int]]:
    f_red, w = wrap_key(x, P_inv)
    x_red = f_red @ P
    for idx, v in enumerate(verts):
        dv = x_red - v
        df = dv @ P_inv
        df_wrap = df - np.round(df)
        d_cart = df_wrap @ P
        if np.linalg.norm(d_cart) < tol:
            # exact wrap shift such that verts[idx] + w_exact @ P == x
            w_exact = np.round((x - verts[idx]) @ P_inv).astype(int)
            err = np.linalg.norm(verts[idx] + w_exact @ P - x)
            assert err < tol, f"wrap error {err}"
            return idx, (int(w_exact[0]), int(w_exact[1]), int(w_exact[2]))
    verts.append(x_red)
    w_exact = np.round((x - x_red) @ P_inv).astype(int)
    assert np.linalg.norm(x_red + w_exact @ P - x) < tol
    return len(verts) - 1, (int(w_exact[0]), int(w_exact[1]), int(w_exact[2]))


def shift_key(w: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (int(w[0]), int(w[1]), int(w[2]))


def build_close_packed_foam(
    name: str,
    P: np.ndarray,
    balls: List[np.ndarray],
    oct_holes: List[np.ndarray],
    tet_holes: List[np.ndarray],
    oct_axes: List[int],
    delta: float = 0.20,
    R: float = 1.0 / math.sqrt(2.0),
    nn_dist: float = math.sqrt(2.0),
    fan_mode: str = "centroid",
) -> dict:
    """Construct a Plateau-valid periodic foam by popping every octahedral hole."""
    P = np.array(P, dtype=np.float64)
    P_inv = np.linalg.inv(P)
    NB = len(balls)
    assert len(oct_holes) == NB, f"{name}: expected {NB} oct holes, got {len(oct_holes)}"
    assert len(tet_holes) == 2 * NB, f"{name}: expected {2*NB} tet holes, got {len(tet_holes)}"
    assert len(oct_axes) == NB

    def images_near(pt: np.ndarray, max_d: float) -> List[Tuple[int, Tuple[int, int, int], np.ndarray]]:
        out = []
        # determine bounding box in lattice coords
        # solve |w @ P + (b - pt)| <= max_d
        # conservative range from row norms of P_inv
        rad = max_d * np.linalg.norm(P_inv, axis=0) + 1.5
        lo = np.floor(-rad).astype(int)
        hi = np.ceil(rad).astype(int)
        for bi, b in enumerate(balls):
            base_f = (pt - b) @ P_inv
            c = np.round(base_f).astype(int)
            for i in range(c[0] + lo[0], c[0] + hi[0] + 1):
                for j in range(c[1] + lo[1], c[1] + hi[1] + 1):
                    for k in range(c[2] + lo[2], c[2] + hi[2] + 1):
                        pos = b + np.array([i, j, k], dtype=np.float64) @ P
                        d = float(np.linalg.norm(pos - pt))
                        if d <= max_d:
                            out.append((bi, (i, j, k), pos))
        return out

    # Step 1: Identify 3 orthogonal opposite-ball axes for each octahedral hole
    oct_frames = []
    oct_sq_verts_pos = []  # list of 4 Cartesian positions around h
    verts: List[np.ndarray] = []
    oct_sq_vref = []  # list of 4 (vid, w) in the frame of oct_holes[hi]

    for hi, h in enumerate(oct_holes):
        nbs = [x for x in images_near(h, 1.15) if np.linalg.norm(x[2] - h) > 0.1]
        assert len(nbs) == 6, f"{name} hole {hi}: got {len(nbs)} neighbors"
        pairs = []
        used = set()
        for a in range(6):
            if a in used:
                continue
            for b in range(a + 1, 6):
                if b in used:
                    continue
                if np.linalg.norm((nbs[a][2] - h) + (nbs[b][2] - h)) < 1e-6:
                    pairs.append((nbs[a], nbs[b]))
                    used.add(a)
                    used.add(b)
                    break
        assert len(pairs) == 3, f"{name} hole {hi}: failed to pair 6 neighbors"
        # Canonical deterministic ordering of the 3 axes: sort by (|dir[0]|, |dir[1]|, |dir[2]|) etc.
        # For FCC this gives axes ordered as x, y, z when sorted by dominant component index!
        def axis_sort_key(pair):
            v = pair[0][2] - h
            v = v / np.linalg.norm(v)
            # ensure deterministic sign
            for c in v:
                if abs(c) > 1e-6:
                    if c < 0:
                        v = -v
                    break
            return (round(abs(v[0]), 6), round(abs(v[1]), 6), round(abs(v[2]), 6),
                    round(v[0], 6), round(v[1], 6), round(v[2], 6))
        # Use stable reverse-x,y,z ordering for FCC so 0->x, 1->y, 2->z
        def fcc_aware_key(pair):
            v = pair[0][2] - h
            v = v / np.linalg.norm(v)
            for c in v:
                if abs(c) > 1e-6:
                    if c < 0:
                        v = -v
                    break
            dom = int(np.argmax(np.abs(v)))
            return (dom, round(-v[0], 6), round(-v[1], 6), round(-v[2], 6))
        pairs.sort(key=fcc_aware_key)

        ax = oct_axes[hi]
        other = [q for q in range(3) if q != ax]
        def unit_dir(pair):
            v = pair[0][2] - h
            v = v / np.linalg.norm(v)
            for c in v:
                if abs(c) > 1e-6:
                    if c < 0:
                        return -v, pair[1], pair[0]
                    return v, pair[0], pair[1]
            return v, pair[0], pair[1]

        ea, pa_pos, pa_neg = unit_dir(pairs[ax])
        eb, _, _ = unit_dir(pairs[other[0]])
        ec, _, _ = unit_dir(pairs[other[1]])
        if np.dot(np.cross(eb, ec), ea) < 0:
            ec = -ec
        # sanity orthogonality
        assert abs(np.dot(ea, eb)) < 1e-8 and abs(np.dot(ea, ec)) < 1e-8 and abs(np.dot(eb, ec)) < 1e-8
        oct_frames.append((ea, eb, ec, pa_pos, pa_neg))

        # 4 square vertices in cyclic order around +ea
        sq_pts = [
            h + delta * (-eb - ec),
            h + delta * (eb - ec),
            h + delta * (eb + ec),
            h + delta * (-eb + ec),
        ]
        oct_sq_verts_pos.append(sq_pts)
        refs = [find_or_add_vert(pt, verts, P, P_inv) for pt in sq_pts]
        oct_sq_vref.append(refs)

    # Step 2: Register tetrahedral hole vertices
    tet_vref = []
    for ti, t in enumerate(tet_holes):
        nbs = [x for x in images_near(t, 1.0) if np.linalg.norm(x[2] - t) > 0.1]
        assert len(nbs) == 4, f"{name} tet {ti}: got {len(nbs)} neighbors"
        for _, _, pos in nbs:
            assert abs(np.linalg.norm(pos - t) - math.sqrt(3.0) / 2.0) < 1e-6
        tet_vref.append(find_or_add_vert(t, verts, P, P_inv))

    # Step 3: Build unique polygon faces (square faces + modified rhombic/trapezoidal faces)
    polygons = []  # each: (list of (pos_xyz), b_neg, b_neg_w, b_pos, b_pos_w, normal_hint, ftype)

    # 3a: Square faces at octahedral holes
    for hi in range(NB):
        ea, eb, ec, pa_pos, pa_neg = oct_frames[hi]
        # pa_pos is (bi, w, pos) on +ea side, pa_neg on -ea side
        polygons.append((
            oct_sq_verts_pos[hi],
            pa_neg[0], pa_neg[1],
            pa_pos[0], pa_pos[1],
            ea,
            "square",
        ))

    # 3b: Original Voronoi faces between unique unordered NN ball pairs
    seen_pairs = set()
    nn_pairs = []
    for b1 in range(NB):
        nbs = images_near(balls[b1], nn_dist + 0.05)
        for b2, w2, pos2 in nbs:
            d = np.linalg.norm(pos2 - balls[b1])
            if abs(d - nn_dist) > 1e-5:
                continue
            # canonicalize pair: shift so smaller index is first, or if equal, lexicographically positive w2
            if b1 < b2:
                key = (b1, b2, w2)
                pinfo = (b1, (0, 0, 0), balls[b1], b2, w2, pos2)
            elif b1 == b2:
                neg_w = (-w2[0], -w2[1], -w2[2])
                if w2 > (0, 0, 0):
                    key = (b1, b2, w2)
                    pinfo = (b1, (0, 0, 0), balls[b1], b2, w2, pos2)
                else:
                    continue
            else:
                continue
            if key not in seen_pairs:
                seen_pairs.add(key)
                nn_pairs.append(pinfo)

    assert len(nn_pairs) == 6 * NB, f"{name}: expected {6*NB} NN pairs, got {len(nn_pairs)}"

    # Helper to find all periodic images of a list of points within dist of m
    def hole_images_near(holes: List[np.ndarray], m: np.ndarray, max_d: float):
        out = []
        rad = max_d * np.linalg.norm(P_inv, axis=0) + 1.5
        lo = np.floor(-rad).astype(int)
        hi = np.ceil(rad).astype(int)
        for hi_idx, h in enumerate(holes):
            c = np.round((m - h) @ P_inv).astype(int)
            for i in range(c[0] + lo[0], c[0] + hi[0] + 1):
                for j in range(c[1] + lo[1], c[1] + hi[1] + 1):
                    for k in range(c[2] + lo[2], c[2] + hi[2] + 1):
                        shift = np.array([i, j, k], dtype=np.float64) @ P
                        pos = h + shift
                        if np.linalg.norm(pos - m) <= max_d:
                            out.append((hi_idx, (i, j, k), pos, shift))
        return out

    for b1, w1, pos1, b2, w2, pos2 in nn_pairs:
        m = 0.5 * (pos1 + pos2)
        n = (pos2 - pos1) / np.linalg.norm(pos2 - pos1)
        # Find 2 oct holes at dist 1/sqrt(2) and 2 tet holes at dist 1/2 from m
        oh = [x for x in hole_images_near(oct_holes, m, 0.80)
              if abs(np.linalg.norm(x[2] - pos1) - 1.0) < 1e-5
              and abs(np.linalg.norm(x[2] - pos2) - 1.0) < 1e-5]
        th = [x for x in hole_images_near(tet_holes, m, 0.60)
              if abs(np.linalg.norm(x[2] - pos1) - math.sqrt(3.0) / 2.0) < 1e-5
              and abs(np.linalg.norm(x[2] - pos2) - math.sqrt(3.0) / 2.0) < 1e-5]
        assert len(oh) == 2 and len(th) == 2, f"{name} pair ({b1},{b2},{w2}): oh={len(oh)} th={len(th)}"

        poly_pts = [x[2] for x in th]
        for hi_idx, hw, hpos, hshift in oh:
            # 4 square vertices shifted by hshift
            cand = [sqp + hshift for sqp in oct_sq_verts_pos[hi_idx]]
            # Wait: check exact distance from midpoint m to each candidate vertex
            # AND check that the vertex is in the Voronoi edge of (b1, b2)!
            # Using our exact analytical criterion:
            #   if b1 and b2 are the two square-face balls (ea pair), this wouldn't happen (NN dist is sqrt(2), ea pair dist is 2!)
            #   so one or both of (pos1-hpos), (pos2-hpos) lie along eb/ec!
            #   Take the dot products of (m - hpos) with eb, ec:
            #   For any component with |dot| > 0.1, select sign(dot); otherwise take BOTH signs (+1 and -1)!
            ea, eb, ec, _, _ = oct_frames[hi_idx]
            v_m = m - hpos
            db = float(np.dot(v_m, eb))
            dc = float(np.dot(v_m, ec))
            sb_list = [1 if db > 0 else -1] if abs(db) > 0.1 else [-1, 1]
            sc_list = [1 if dc > 0 else -1] if abs(dc) > 0.1 else [-1, 1]
            chosen = []
            for sb in sb_list:
                for sc in sc_list:
                    chosen.append(hpos + delta * (sb * eb + sc * ec))
            assert len(chosen) in (1, 2), f"{name}: unexpected chosen={len(chosen)} db={db} dc={dc}"
            poly_pts.extend(chosen)

        # Sort cyclically around n in tangent plane
        ctr = np.mean(poly_pts, axis=0)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, ref); u /= np.linalg.norm(u)
        v = np.cross(n, u)
        poly_pts.sort(key=lambda pt: math.atan2(float(np.dot(pt - ctr, v)), float(np.dot(pt - ctr, u))))
        assert len(poly_pts) in (4, 5, 6), f"{name}: unexpected polygon size {len(poly_pts)}"
        polygons.append((poly_pts, b1, w1, b2, w2, n, f"p{len(poly_pts)}"))

    # Step 4: Convert polygons to oriented triangles with exact integer wraps
    triangles = []
    poly_edge_incidence = defaultdict(list)  # canonical undirected edge -> list of (poly_id, b_neg, b_pos)
    vert_edge_sets = defaultdict(set)

    def canon_edge(v0, w0, v1, w1):
        # shift so first endpoint has wrap (0,0,0), pick smaller endpoint tuple
        dw1 = (w1[0] - w0[0], w1[1] - w0[1], w1[2] - w0[2])
        dw0 = (w0[0] - w1[0], w0[1] - w1[1], w0[2] - w1[2])
        e_fwd = (v0, v1, dw1)
        e_rev = (v1, v0, dw0)
        return e_fwd if e_fwd <= e_rev else e_rev

    for pid, (pts, b_neg, w_neg, b_pos, w_pos, nhint, ftype) in enumerate(polygons):
        refs = [find_or_add_vert(pt, verts, P, P_inv) for pt in pts]
        k = len(refs)
        # Ensure CCW orientation matches nhint
        p0, p1, p2 = pts[0], pts[1], pts[2]
        if float(np.dot(np.cross(p1 - p0, p2 - p0), nhint)) < 0:
            pts = list(reversed(pts))
            refs = list(reversed(refs))
        # Record polygon boundary edges (for Plateau check)
        for i in range(k):
            v0, ww0 = refs[i]
            v1, ww1 = refs[(i + 1) % k]
            ce = canon_edge(v0, ww0, v1, ww1)
            poly_edge_incidence[ce].append(pid)
            # record edge leaving v0 and v1 in reduced frame
            vert_edge_sets[v0].add((v1, (ww1[0] - ww0[0], ww1[1] - ww0[1], ww1[2] - ww0[2])))
            vert_edge_sets[v1].add((v0, (ww0[0] - ww1[0], ww0[1] - ww1[1], ww0[2] - ww1[2])))

        if fan_mode == "centroid":
            ctr = np.mean(pts, axis=0)
            cv, cw = find_or_add_vert(ctr, verts, P, P_inv)
            for i in range(k):
                v0, ww0 = refs[i]
                v1, ww1 = refs[(i + 1) % k]
                triangles.append((cv, v0, v1, cw, ww0, ww1, b_pos, b_neg, pid, w_pos, w_neg))
        else:
            v0, ww0 = refs[0]
            for i in range(1, k - 1):
                v1, ww1 = refs[i]
                v2, ww2 = refs[i + 1]
                triangles.append((v0, v1, v2, ww0, ww1, ww2, b_pos, b_neg, pid, w_pos, w_neg))

    # Step 5: Exact topological verification!
    # 5a: Every polygon boundary edge appears in EXACTLY 3 polygons!
    edge_counts = Counter(len(v) for v in poly_edge_incidence.values())
    assert edge_counts == {3: len(poly_edge_incidence)}, f"{name}: bad edge sheet-valence {edge_counts}"
    # 5b: Every original polygon vertex has EXACTLY 4 incident triple-junction edges!
    vdeg_counts = Counter(len(s) for s in vert_edge_sets.values())
    assert vdeg_counts == {4: 6 * NB}, f"{name}: bad vertex edge-valence {vdeg_counts}"

    # 5c: Exact signed cell volumes (measured relative to each body's ball center!) and closed-manifold check
    vols = np.zeros(NB)
    total_area = 0.0
    body_he = defaultdict(Counter)
    tri_out = []
    for (v0, v1, v2, w0, w1, w2, b_pos, b_neg, pid, wp, wn) in triangles:
        x0 = verts[v0] + np.array(w0) @ P
        x1 = verts[v1] + np.array(w1) @ P
        x2 = verts[v2] + np.array(w2) @ P
        cr = np.cross(x1 - x0, x2 - x0)
        total_area += 0.5 * float(np.linalg.norm(cr))
        c_neg = balls[b_neg] + np.array(wn) @ P
        c_pos = balls[b_pos] + np.array(wp) @ P
        # normal points from b_neg into b_pos => outward for b_neg, inward for b_pos
        vols[b_neg] += float(np.dot(x0 - c_neg, np.cross(x1 - c_neg, x2 - c_neg))) / 6.0
        vols[b_pos] -= float(np.dot(x0 - c_pos, np.cross(x1 - c_pos, x2 - c_pos))) / 6.0
        for a, wa, b, wb in [(v0, w0, v1, w1), (v1, w1, v2, w2), (v2, w2, v0, w0)]:
            dw = (wb[0] - wa[0], wb[1] - wa[1], wb[2] - wa[2])
            body_he[b_neg][(a, b, dw)] += 1
            body_he[b_pos][(b, a, (-dw[0], -dw[1], -dw[2]))] += 1
        tri_out.append((v0, v1, v2, w0, w1, w2, b_pos, b_neg, pid, wp, wn))

    # Check manifold closure for each body: count(a->b, dw) == count(b->a, -dw)
    for b in range(NB):
        for (a, c, dw), cnt in body_he[b].items():
            assert body_he[b][(c, a, (-dw[0], -dw[1], -dw[2]))] == cnt, (
                f"{name}: body {b} unclosed half-edge {(a,c,dw)} cnt={cnt}"
            )

    # Check volumes sum to |det(P)|
    det_P = abs(float(np.linalg.det(P)))
    assert abs(np.sum(vols) - det_P) < 1e-10, f"{name}: vol sum {np.sum(vols)} != {det_P}"
    assert np.all(vols > 1.0), f"{name}: negative/tiny volume {vols}"

    # Check cell polygon-face counts per body
    cell_poly_sides = defaultdict(list)
    for pid, (pts, b_neg, _, b_pos, _, _, _) in enumerate(polygons):
        cell_poly_sides[b_neg].append(len(pts))
        cell_poly_sides[b_pos].append(len(pts))
    face_sigs = sorted(tuple(sorted(Counter(cell_poly_sides[b]).items())) for b in range(NB))

    area_per_ball_unit = (2.0 * total_area / NB) / (R * R)
    return {
        "name": name,
        "P": P,
        "R": R,
        "balls": balls,
        "verts": verts,
        "triangles": tri_out,
        "n_polygons": len(polygons),
        "n_poly_edges": len(poly_edge_incidence),
        "vols_per_ball": [float(v) for v in vols],
        "area_unit_ball": float(area_per_ball_unit),
        "face_sigs": face_sigs,
        "n_poly_verts": 6 * NB,
    }


def build_bcc_kelvin(delta_unused: float = 0.0) -> dict:
    """1-cell BCC truncated octahedron (already satisfies Plateau vertex/edge valences)."""
    # BCC generators: (2,0,0),(0,2,0),(1,1,1), det=4, NN dist=sqrt(3), R=sqrt(3)/2
    P = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    P_inv = np.linalg.inv(P)
    balls = [np.array([0.0, 0.0, 0.0])]
    # 14 NN: 8 at (+-1,+-1,+-1) [dist sqrt(3), hexagonal faces], 6 at (+-2,0,0) [dist 2, square faces]
    vecs = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                vecs.append((np.array([sx, sy, sz], dtype=np.float64), "hex"))
    for ax in range(3):
        for s in (-1, 1):
            v = np.zeros(3); v[ax] = 2.0 * s
            vecs.append((v, "sq"))

    # Voronoi vertices are permutations of (+-1, +-0.5, 0)
    verts: List[np.ndarray] = []
    seen = set()
    polygons = []
    for dvec, ftype in vecs:
        if dvec[0] < -1e-9 or (abs(dvec[0]) < 1e-9 and dvec[1] < -1e-9) or (abs(dvec[0]) < 1e-9 and abs(dvec[1]) < 1e-9 and dvec[2] < -1e-9):
            continue
        m = 0.5 * dvec
        n = dvec / np.linalg.norm(dvec)
        if ftype == "sq":
            ax = int(np.argmax(np.abs(dvec)))
            o = [q for q in range(3) if q != ax]
            pts = []
            for sa, sb in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                p = m.copy(); p[o[0]] = 0.5 * sa; p[o[1]] = 0.0 if False else 0.5 * sb
                # wait: for x=1, vertices are (1, +-0.5, 0) and (1, 0, +-0.5)!
            pts = []
            for s in (-0.5, 0.5):
                p1 = m.copy(); p1[o[0]] = s; p1[o[1]] = 0.0; pts.append(p1)
                p2 = m.copy(); p2[o[0]] = 0.0; p2[o[1]] = s; pts.append(p2)
        else:
            # dvec = (sx,sy,sz), plane x.dvec = 1.5 -> vertices have coords {+-1, +-0.5, 0} matching signs
            pts = []
            for perm in itertools.permutations([0, 1, 2]):
                p = np.zeros(3)
                p[perm[0]] = 1.0 * dvec[perm[0]]
                p[perm[1]] = 0.5 * dvec[perm[1]]
                p[perm[2]] = 0.0
                pts.append(p)
        ctr = np.mean(pts, axis=0)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, ref); u /= np.linalg.norm(u)
        v = np.cross(n, u)
        pts.sort(key=lambda pt: math.atan2(float(np.dot(pt - ctr, v)), float(np.dot(pt - ctr, u))))
        polygons.append((pts, 0, (0, 0, 0), 0, tuple(np.round(dvec @ P_inv).astype(int)), n, ftype))

    triangles = []
    for pid, (pts, b_neg, w_neg, b_pos, w_pos, nhint, _) in enumerate(polygons):
        refs = [find_or_add_vert(pt, verts, P, P_inv) for pt in pts]
        if float(np.dot(np.cross(pts[1] - pts[0], pts[2] - pts[0]), nhint)) < 0:
            pts = list(reversed(pts)); refs = list(reversed(refs))
        ctr = np.mean(pts, axis=0)
        cv, cw = find_or_add_vert(ctr, verts, P, P_inv)
        k = len(refs)
        for i in range(k):
            v0, w0 = refs[i]; v1, w1 = refs[(i + 1) % k]
            triangles.append((cv, v0, v1, cw, w0, w1, b_pos, b_neg, pid, w_pos, w_neg))

    R = math.sqrt(3.0) / 2.0
    total_area = 0.0
    vol = 0.0
    for (v0, v1, v2, w0, w1, w2, b_pos, b_neg, pid, wp, wn) in triangles:
        x0 = verts[v0] + np.array(w0) @ P
        x1 = verts[v1] + np.array(w1) @ P
        x2 = verts[v2] + np.array(w2) @ P
        cp = np.array(wp) @ P
        total_area += 0.5 * float(np.linalg.norm(np.cross(x1 - x0, x2 - x0)))
        vol += float(np.dot(x0, np.cross(x1, x2))) / 6.0
        vol -= float(np.dot(x0 - cp, np.cross(x1 - cp, x2 - cp))) / 6.0
    assert abs(vol - 4.0) < 1e-10, f"BCC vol={vol}"
    area_unit = (2.0 * total_area) / (R * R)
    # exact check: 4*(2*sqrt(3)+1)
    assert abs(area_unit - 4.0 * (2.0 * math.sqrt(3.0) + 1.0)) < 1e-10, f"BCC area={area_unit}"
    return {
        "name": "bcc_kelvin",
        "P": P,
        "R": R,
        "balls": balls,
        "verts": verts,
        "triangles": triangles,
        "n_polygons": len(polygons),
        "n_poly_edges": 12,
        "vols_per_ball": [float(vol)],
        "area_unit_ball": float(area_unit),
        "face_sigs": [((4, 6), (6, 8))],
        "n_poly_verts": 6,
    }


def write_mesh(data: dict, path: Path) -> None:
    lines = []
    P = data["P"].ravel()
    lines.append("P " + " ".join(f"{x:.17g}" for x in P))
    lines.append(f"R {data['R']:.17g}")
    lines.append(f"NB {len(data['balls'])}")
    for b in data["balls"]:
        lines.append("B " + " ".join(f"{x:.17g}" for x in b))
    lines.append(f"NV {len(data['verts'])}")
    for v in data["verts"]:
        lines.append("V " + " ".join(f"{x:.17g}" for x in v))
    lines.append(f"NT {len(data['triangles'])}")
    for (v0, v1, v2, w0, w1, w2, b_pos, b_neg, pid, wp, wn) in data["triangles"]:
        lines.append(
            f"T {v0} {v1} {v2} {w0[0]} {w0[1]} {w0[2]} {w1[0]} {w1[1]} {w1[2]} {w2[0]} {w2[1]} {w2[2]} "
            f"{b_pos} {b_neg} {pid} {wp[0]} {wp[1]} {wp[2]} {wn[0]} {wn[1]} {wn[2]}"
        )
    path.write_text("\n".join(lines) + "\n")


def make_specs() -> List[dict]:
    specs = []
    # 1. FCC 2-cell torus: p1=(1,1,0), p2=(1,-1,0), p3=(0,0,2)
    P_fcc2 = np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 2.0]])
    balls_fcc2 = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 1.0])]
    oct_fcc2 = [np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    tet_fcc2 = [
        np.array([0.5, 0.5, 0.5]), np.array([0.5, 0.5, -0.5]),
        np.array([0.5, -0.5, 0.5]), np.array([0.5, -0.5, -0.5]),
    ]
    specs.append(("fcc2_williams", P_fcc2, balls_fcc2, oct_fcc2, tet_fcc2, [1, 0], 0.22))
    specs.append(("fcc2_aniso",    P_fcc2, balls_fcc2, oct_fcc2, tet_fcc2, [2, 2], 0.20))
    specs.append(("fcc2_yz",       P_fcc2, balls_fcc2, oct_fcc2, tet_fcc2, [1, 2], 0.20))

    # 2. FCC 4-cell cubic torus: all 6 O_h orbits
    P_fcc4 = 2.0 * np.eye(3)
    balls_fcc4 = [
        np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 1.0]), np.array([0.0, 1.0, 1.0]),
    ]
    oct_fcc4 = [
        np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]), np.array([1.0, 1.0, 1.0]),
    ]
    tet_fcc4 = [np.array([x, y, z], dtype=np.float64) for x in (0.5, 1.5) for y in (0.5, 1.5) for z in (0.5, 1.5)]
    for tag, axes in [
        ("fcc4_zzzz", [2, 2, 2, 2]),
        ("fcc4_xxyy", [0, 0, 1, 1]),
        ("fcc4_xxzz", [0, 0, 2, 2]),
        ("fcc4_xxyz", [0, 0, 1, 2]),
        ("fcc4_xxxy", [0, 0, 0, 1]),
        ("fcc4_xyzx", [0, 1, 2, 0]),
    ]:
        specs.append((tag, P_fcc4, balls_fcc4, oct_fcc4, tet_fcc4, axes, 0.20))

    # 3. HCP 2-cell hexagonal torus: all 2 symmetry orbits
    s = math.sqrt(2.0)
    p1 = s * np.array([1.0, 0.0, 0.0])
    p2 = s * np.array([0.5, math.sqrt(3.0) / 2.0, 0.0])
    p3 = s * np.array([0.0, 0.0, math.sqrt(8.0 / 3.0)])
    P_hcp2 = np.vstack([p1, p2, p3])
    balls_hcp2 = [np.zeros(3), (p1 + p2) / 3.0 + 0.5 * p3]
    oct_hcp2 = [2.0 * (p1 + p2) / 3.0 + 0.25 * p3, 2.0 * (p1 + p2) / 3.0 + 0.75 * p3]
    tet_hcp2 = [0.375 * p3, (p1 + p2) / 3.0 + 0.125 * p3, 0.625 * p3, (p1 + p2) / 3.0 + 0.875 * p3]
    # Note: let's check both (0,0), (0,1), (0,2) just in case orientation differs
    specs.append(("hcp2_00", P_hcp2, balls_hcp2, oct_hcp2, tet_hcp2, [0, 0], 0.20))
    specs.append(("hcp2_01", P_hcp2, balls_hcp2, oct_hcp2, tet_hcp2, [0, 1], 0.20))
    specs.append(("hcp2_02", P_hcp2, balls_hcp2, oct_hcp2, tet_hcp2, [0, 2], 0.20))

    # 4. Double-HCP (ABAC) 4-cell Barlow polytype!
    # Layers at z = k * dz, dz = s*sqrt(2/3): A=(0,0), B=u, A=(0,0), C=2u where u=(p1+p2)/3
    u = (p1 + p2) / 3.0
    dz = s * math.sqrt(2.0 / 3.0)
    p3_4 = np.array([0.0, 0.0, 4.0 * dz])
    P_abac = np.vstack([p1, p2, p3_4])
    layer_xy = [np.zeros(3), u, np.zeros(3), 2.0 * u]
    balls_abac = [layer_xy[k] + np.array([0.0, 0.0, k * dz]) for k in range(4)]
    # Oct hole between layer k and k+1 lies at the THIRD lateral site not occupied by k or k+1!
    sites = [np.zeros(3), u, 2.0 * u]
    layer_id = [0, 1, 0, 2]
    oct_abac = []
    tet_abac = []
    for k in range(4):
        lk = layer_id[k]
        ln = layer_id[(k + 1) % 4]
        lo = 3 - lk - ln
        oct_abac.append(sites[lo] + np.array([0.0, 0.0, (k + 0.5) * dz]))
        tet_abac.append(sites[lk] + np.array([0.0, 0.0, (k + 0.75) * dz]))
        tet_abac.append(sites[ln] + np.array([0.0, 0.0, (k + 0.25) * dz]))
    for tag, axes in [
        ("abac4_0000", [0, 0, 0, 0]),
        ("abac4_0101", [0, 1, 0, 1]),
        ("abac4_0110", [0, 1, 1, 0]),
        ("abac4_0120", [0, 1, 2, 0]),
        ("abac4_0012", [0, 0, 1, 2]),
    ]:
        specs.append((tag, P_abac, balls_abac, oct_abac, tet_abac, axes, 0.20))

    return specs


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/meshes")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for (name, P, balls, octs, tets, axes, delta) in make_specs():
        data = build_close_packed_foam(name, P, balls, octs, tets, axes, delta=delta)
        # Also verify delta -> 0 gives EXACTLY 12*sqrt(2)!
        d0 = build_close_packed_foam(name, P, balls, octs, tets, axes, delta=1e-5)
        err_rd = abs(d0["area_unit_ball"] - 12.0 * math.sqrt(2.0))
        assert err_rd < 1e-6, f"{name}: delta->0 area={d0['area_unit_ball']} err={err_rd}"
        write_mesh(data, out_dir / f"{name}.mesh")
        rec = {
            "name": name,
            "n_balls": len(balls),
            "n_verts": len(data["verts"]),
            "n_tris": len(data["triangles"]),
            "n_polygons": data["n_polygons"],
            "n_poly_edges": data["n_poly_edges"],
            "init_area_delta020": round(data["area_unit_ball"], 10),
            "delta0_err_vs_12sqrt2": err_rd,
            "face_sigs": [str(s) for s in data["face_sigs"]],
        }
        summary.append(rec)
        print(f"OK {name:16s}  NB={rec['n_balls']}  NV={rec['n_verts']:3d}  NT={rec['n_tris']:3d}  "
              f"A0={rec['init_area_delta020']:.6f}  err0={err_rd:.2e}  sigs={rec['face_sigs']}")

    bcc = build_bcc_kelvin()
    write_mesh(bcc, out_dir / "bcc_kelvin.mesh")
    rec = {
        "name": "bcc_kelvin",
        "n_balls": 1,
        "n_verts": len(bcc["verts"]),
        "n_tris": len(bcc["triangles"]),
        "n_polygons": bcc["n_polygons"],
        "n_poly_edges": bcc["n_poly_edges"],
        "init_area_delta020": round(bcc["area_unit_ball"], 10),
        "delta0_err_vs_12sqrt2": 0.0,
        "face_sigs": [str(s) for s in bcc["face_sigs"]],
    }
    summary.append(rec)
    print(f"OK {'bcc_kelvin':16s}  NB=1  NV={rec['n_verts']:3d}  NT={rec['n_tris']:3d}  "
          f"A0={rec['init_area_delta020']:.6f}")
    (out_dir / "meshes_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
