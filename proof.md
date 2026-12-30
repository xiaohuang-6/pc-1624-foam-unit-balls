# Partial Result for PC-1624: Bounds, Exact Draped Surgery, $K_4$/BCT Sensitivity, and 18-Topology Periodic Plateau-Foam Atlas

## 1. Scope and Credit to Prior Work

We address OpenRSI Physics Commons problem **PC-1624** (`PC-001624`): partitioning $\mathbb{R}^3$ into measurable cells of finite perimeter and uniformly bounded diameters, each containing a designated unit ball $B_i$ of radius $1$, to minimize Bezdek's lower mean surface area

$$\underline{s}(\mathcal{T}) := \liminf_{L\to\infty} \frac{\sum_{\{i : B_i \subset C_L\}} \operatorname{Per}(E_i \cap C_L)}{\operatorname{card}\{i : B_i \subset C_L\}}.$$

**Prior theorems (explicitly credited, not claimed as new):**
- **Kepler & Dodecahedral conjectures:** Hales (2005) proved maximal unit-ball packing density $\bar{\delta} \le \pi/\sqrt{18}$; Hales–McLaughlin (2010) proved the volume Dodecahedral Conjecture.
- **Convex normal tilings:** Bezdek (`arXiv:1111.3092v4`, *Mathematika* 59, 2013, Thm. 1.1) proved $\underline{s}(\mathcal{T}) \ge 24/\sqrt{3} \approx 13.856406$ for all convex normal tilings.
- **Strong Dodecahedral Conjecture (Voronoi cells):** Hales (`arXiv:1110.0402v1`, *Fields Inst. Commun.* 69, 2013) proved every bounded Voronoi cell in a unit-ball packing has area at least that of the regular dodecahedron of inradius $1$ ($\approx 16.650873$).
- **Periodic equal-cell foams with fixed inradius:** Cesaroni–Novaga (`arXiv:2407.07534v3`, *Mathematika* 71, 2025, e70020) proved existence (Thm. 3.2) and $(\Lambda, r)$-minimality / $C^{1,1}$ obstacle regularity (Thm. 4.3) for 1-cell lattice fundamental domains, and ruled out all parallelohedra (Prop. 5.1, Rem. 5.2) and the Kelvin cell (Prop. 5.3).
- **Rhombic Dodecahedral Conjecture (parallelohedra):** Cesaroni–Novaga (`arXiv:2610.13975v1`, Sep 2026, Thm. 1.1) proved $\operatorname{Area}(P) \ge 12\sqrt{2}\,r(P)^2$ for every 3D parallelohedron, with equality iff similar to the regular rhombic dodecahedron (building on the fixed-volume Truncated Octahedral Conjecture proofs by Hales–Song `arXiv:2609.00997` and Cesaroni–Novaga `arXiv:2609.02384`).
- **Unequal-volume lattice tilings:** Nobili–Novaga (`arXiv:2406.12461`, Jun 2024).
- **Draped Williams foam:** Robert Williams (1968) $\beta$-tetrakaidecahedron modified with unit-ball draping by Ken Brakke (`williams-2-balls.htm`: `16.95745...`; personal comm. to Bezdek Nov 2011: `16.95753`).

**Strictly open:** The global infimum of $\underline{s}(\mathcal{T})$ over unrestricted measurable finite-perimeter tilings (and even the exact 1-cell lattice-periodic minimizer of `arXiv:2407.07534` Problem (5)) remains open.

---

## 2. Theorem 1 — Universal Measurable Bounds, Cap Double-Counting, and Benchmark Ladder

**Script & data:** `scripts/prove_theorem_1.py`, `data/results_t1.json`, `scripts/check_wp_a15.py`, `data/wp_a15_benchmark.json`.

For any admissible partition $\{E_i\}$ of $\mathbb{R}^3$ with designated unit balls $B_i = B_1(c_i) \subset E_i$ and $\sup_i \operatorname{diam}(E_i) \le D < \infty$, decompose each reduced boundary $\mathcal{H}^2$-a.e. into ball-contact cap $C_i := \partial^* E_i \cap \partial B_i$ and free boundary $F_i := \partial^* E_i \setminus \partial B_i$:

1. **Radial projection:** The projection $\Pi_i(x) = c_i + (x - c_i)/|x - c_i|$ is $1$-Lipschitz on $\mathbb{R}^3 \setminus \operatorname{int}(B_i)$ and covers $\partial B_i$ $\mathcal{H}^2$-a.e. Thus $\operatorname{Per}(E_i) \ge 4\pi$ and $\mathcal{H}^2(F_i) \ge 4\pi - \mathcal{H}^2(C_i)$.
2. **Pairwise double-counting:** Because reduced boundaries of a Caccioppoli partition meet pairwise $\mathcal{H}^2$-a.e. and disjoint unit balls satisfy $\mathcal{H}^2(\partial B_i \cap \partial B_j) = 0$ for $i \ne j$, every $\mathcal{H}^2$-a.e. point of $C_i$ lies in $F_j$ for a unique $j \ne i$. Counting inside $C_L$ (with $O(L^2)$ boundary error vanishing as $L \to \infty$ since $\operatorname{diam}(E_i) \le D$) yields $\bar{S}_{\mathrm{free}} \ge \bar{S}_{\mathrm{cap}}$.
3. **Consequence:** Defining mean ball-contact fraction $\bar{\alpha} := \liminf_{L\to\infty} \frac{\sum_{B_i \subset C_L} \mathcal{H}^2(C_i)}{4\pi\,\operatorname{card}\{B_i \subset C_L\}} \in [0, 1]$,
   $$\underline{s}(\mathcal{T}) \ge \max(4\pi,\, 8\pi\bar{\alpha}).$$
   In particular, $\bar{\alpha} > 1/2$ forces $\underline{s}(\mathcal{T}) > 4\pi$, $\bar{\alpha} > 0.5513288954$ exceeds Bezdek's convex floor $24/\sqrt{3}$, and $\bar{\alpha} > 0.6752372371$ exceeds $12\sqrt{2}$.
4. **Swiss-cheese Jensen obstruction:** By Kepler's theorem, average cell volume satisfies $\bar{V} \ge 4\sqrt{2} \approx 5.656854$, giving excess volume $\bar{v} \ge 4\sqrt{2} - 4\pi/3 \approx 1.468064$. Because $V^{2/3}$ is concave, combining $\operatorname{Per}(E_i) \ge (36\pi)^{1/3} V_i^{2/3}$ with $\bar{V} \ge 4\sqrt{2}$ naively collapses to $4\pi$ when $N-1$ cells equal $B_i$ and $1$ void cell absorbs $N\bar{v}$ (`12.6288` at $N=10^6$). However, double-counting forces $\bar{\alpha} \to 1$ and hence $\bar{S} \ge 8\pi \approx 25.132741$ (`25.1327` at $N=10^6$), demonstrating that closing the gap from $4\pi$ to $16.95745$ requires controlling the $\bar{\alpha} \approx 0$ regime without convexity.

| Benchmark (inradius $r = 1$) | Exact / Formula | 80-dps Arb Value | Status / Reference |
| --- | --- | --- | --- |
| Unit ball (universal measurable floor) | $4\pi$ | `12.566370614359` | Theorem 1 (radial projection) |
| Convex normal tiling floor | $24/\sqrt{3} = 8\sqrt{3}$ | `13.856406460551` | Bezdek 2011/2013 (`arXiv:1111.3092`) |
| Isoperimetric ball at $V_{\mathrm{FCC}}$ | $(36\pi)^{1/3}(4\sqrt{2})^{2/3}$ | `15.353266341420` | Single-cell equal-volume reference |
| Regular dodecahedron (Voronoi floor) | $30(3-\sqrt{5})\sqrt{5-2\sqrt{5}}$ | `16.650873085547` | Hales 2011/2013 (`arXiv:1110.0402`) |
| Fixed-vol BCC + Gauss lattice floor | $3\cdot 2^{1/3}(1+2\sqrt{3})$ | `16.873246781345` | `arXiv:2610.13975` p. 2 (`0.573440%` gap) |
| Regular rhombic dodecahedron (FCC) / TRD (HCP) | $12\sqrt{2}$ | `16.970562748477` | `arXiv:2610.13975` Thm. 1.1 (parallelohedra) |
| Truncated octahedron (BCC Voronoi) | $4(2\sqrt{3}+1)$ | `17.856406460551` | `arXiv:2407.07534` Prop. 5.3 |
| Hexagonal prism (inradius $1$) | $12\sqrt{3}$ | `20.784609690827` | Convex baseline |
| A15 Weaire–Phelan flat Voronoi (equal balls) | numeric (`check_wp_a15.py`) | `21.1801016550` | Relaxed est. `~21.152` vs Morgan 2012 `~21.15` |
| Circumscribed cube | $24$ | `24.000000000000` | Convex baseline |

Also verified: Bezdek's cotangent convexity lemma $k\cot(\pi/k) \ge k/\sqrt{3}$ for $k \in \{3,4,5,6,8,12\}$ (exact equality at $k=3$) and $3V/S = 1$ for both the regular dodecahedron and regular rhombic dodecahedron.

---

## 3. Theorem 2 — Elementary Watertight Draped Surgery Strictly Below $12\sqrt{2}$ & Cavity No-Go

**Script & data:** `scripts/prove_theorem_2.py`, `data/results_t2.json`, cross-checked in `src/cross_check.cpp`.

Work in box coordinates where the FCC balls of radius $\sqrt{2}$ (rescaled to $1$ by factor $1/\sqrt{2}$) sit at even-sum points of $2\mathbb{Z}^3$ and octahedral holes sit at odd-sum points. The cubes $Q_h = h + [-1,1]^3$ centered at all octahedral holes form a checkerboard whose interiors contain **100%** of the regular rhombic dodecahedron 2-skeleton: indeed, inside any ball-centered cube $(2,0,0) + [-1,1]^3$, $x \ge 1 \ge |y|, |z|$, so every interior point lies strictly closer to $(2,0,0)$ than to any other ball. Neighboring cubes $Q_h$ intersect only along the 12 cube edges $(\pm 1,\pm 1, z)$ (and permutations) and corners $(\pm 1,\pm 1,\pm 1)$.

**Caught flat-face obstacle trap:** Inside $Q_0 = [-1,1]^3$, popping the 6-cell vertex at $(0,0,0)$ into a flat square $z = 0, |x|,|y| \le d$ with 4 flat vertical triangles ($x = \pm y$) and 8 coplanar tilted trapezoids $x - (1-d)z = d$ yields exact raw area
$$A_{\mathrm{flat}}(d) = 4d^2 + 4\sqrt{2}(1-d) + 8(d+1)\sqrt{(1-d)^2+1} = 12\sqrt{2} + (4-3\sqrt{2})d^2 + \frac{3\sqrt{2}}{2}d^3 + \frac{11\sqrt{2}}{16}d^4 + \mathcal{O}(d^5).$$
Although $4 - 3\sqrt{2} \approx -0.242641 < 0$ gives $A_{\mathrm{flat}}(d^*) = 16.9701231969$ at $d^* = 0.0729115570$, exact distance minimization shows $f(z) = (d+(1-d)z-2)^2 + z^2$ satisfies $f'(1) = +2d > 0$ and attains $f_{\min} = 2 - d^2/(1+(1-d)^2) < 2$, violating the ball obstacle by `r_min/R = 0.999285`. Global rescaling raises the certified area to `16.9944158219 > 12*sqrt(2)`, erasing the gain.

**Exact watertight draped surgery:** Replace each tilted profile on $z \in [0, 1]$ with the $C^1$ tangent-line + circular-cylinder-arc curve
$$x(z) = \begin{cases} d + \frac{x_t - d}{z_t}\,z, & 0 \le z \le z_t, \\ 2 - \sqrt{2 - z^2}, & z_t \le z \le 1, \end{cases} \qquad x_t = 2 - \frac{2}{2-d}, \quad z_t = \sqrt{2 - (2-x_t)^2},$$
extending across $|y| \le x(z)$, and trim the 4 flat vertical sheets $x = \pm y$ to $x \ge x(|z|)$.
- **Exact feasibility:** On the tilted strips, $(x(z)-2)^2 + y^2 + z^2 \ge (x(z)-2)^2 + z^2 \ge 2$ by construction (tangent on $[z_t, 1]$ at $y=0$); because $x(z) \ge z$ everywhere on $[0, 1]$, the exact algebraic identities $x^2 + (z-2)^2 - 2 = (x^2 - z^2) + 2(z-1)^2 \ge 0$ and $(x-2)^2 + x^2 + z^2 - 2 = 2(x-1)^2 + z^2 \ge 0$ certify clearance from the $\pm z$ balls and on the vertical sheets. Every point of $Q_0$ satisfies $(x-2)^2 + (y-2)^2 + z^2 \ge 2$ for next-nearest balls.
- **Boundary fixation & uncountable family:** Since $x(1) = 1$, all 12 boundary edges of $\partial Q_0$ remain fixed pointwise. Choosing the popping axis $a(h) \in \{x, y, z\}$ independently on each cube $Q_h$ produces $2^{\aleph_0}$ distinct watertight unit-ball-containing tilings (covering 1-cell anisotropic, 2-cell Williams, all 81 4-cell FCC poppings, and uncountably many aperiodic tilings), every one satisfying:
  $$A_{\mathrm{draped}}(d) - 12\sqrt{2} = (4 - 3\sqrt{2})\,d^2 + \frac{4\sqrt{2}}{3}\,d^3 + \mathcal{O}(d^4),$$
  minimized at $d^* = 0.080563599736$ ($x_t^* = 0.958027471$, $z_t^* = 0.956186827$), giving the **exact, discretization-free, Taylor-free certified bound**:
  $$\inf_{\mathcal{T}} \underline{s}(\mathcal{T}) \le 16.970021127936 < 12\sqrt{2} = 16.970562748477 \qquad (\Delta A = -0.000541620541).$$
- **Independent C++17 quadrature cross-check:** Matches 2000-panel composite Simpson integration of $\int_0^1 2x(z)\sqrt{1+x'(z)^2}\,dz$ and $\int_0^1 (1-x(z))\,dz$ to `3.553e-15`.

**Empty-cavity insertion no-go (2-sided per unit scale$^2$):** Inserting a small empty cavity at an octahedral hole costs strictly more interfacial area than it removes:
- Sphere (radius $r$): removed $12\arccos(1/3) = 14.771513\,r^2$, added $8\pi = 25.132741\,r^2$, net **`+10.361228 r^2`**.
- Axis-aligned cube (half-side $a$): removed $24\sqrt{2} = 33.941125\,a^2$, added $48\,a^2$, net **`+14.058875 a^2`**.
- Octahedron (radius $a$): removed $4\sqrt{2} = 5.656854\,a^2$, added $8\sqrt{3} = 13.856406\,a^2$, net **`+8.199552 a^2`**.

---

## 4. Theorem 3 — Cesaroni–Novaga $K_4$ Graphical-Zonotope Identities & BCT Corner Slopes

**Script & data:** `scripts/prove_theorem_3.py`, `data/results_t3.json`, cross-checked in `src/cross_check.cpp`.

SymPy symbolically proves Eqs. (10), (12) (via the weighted $K_4$ Laplacian matrix-tree theorem), (13), (82), and (88) of `arXiv:2610.13975v1`, recovers exact ratios $12\sqrt{2}$ at FCC Selling weights $\omega = (0,1,1,1,1,0)$ and $4(1+2\sqrt{3})$ at BCC weights $(1,1,1,1,1,1)$, and confirms Propositions 5.3 and 6.1 strictly on three rational interior test points (e.g. $\omega=(1,1,1,1,1,1)$: $R=256 > 64$, `prop61_lhs - rhs = +0.251227`).

Along the exact hard-sphere body-centered tetragonal (BCT) lattice path parameterized by $t = c/a \in [1/\sqrt{2}, 1]$ (with $\omega = (1-t^2, t^2, t^2, t^2, t^2, 1-t^2)$ and active hexagonal facet index $i=0$) and $t \ge 1$ (stretched RD with $a = \sqrt{2}, c = \sqrt{2}t$), SymPy proves FCC ($t = 1$) is a **sharp conical minimum** with exact one-sided derivatives:
$$\left.\frac{dV}{dt}\right|_{1^-} = -2\sqrt{2}, \quad \left.\frac{dV}{dt}\right|_{1^+} = +4\sqrt{2}, \qquad \left.\frac{dS_{\mathrm{Vor}}}{dt}\right|_{1^-} = -4\sqrt{2} \approx -5.656854, \quad \left.\frac{dS_{\mathrm{Vor}}}{dt}\right|_{1^+} = +8\sqrt{2} \approx +11.313708.$$
Thus any $\mathcal{O}(\varepsilon)$ lattice deformation attempting to exploit the Williams cell's anisotropy must overcome a finite $\mathcal{O}(\varepsilon)$ convex corner penalty.

---

## 5. Theorem 4 — Combinatorial Orbit Classification & 18-Topology Periodic Plateau-Foam Atlas

**Scripts & data:** `scripts/generate_meshes.py`, `src/foam_solver.cpp`, `scripts/prove_theorem_4.py`, `data/results_t4.json`, `data/foam_runs/*.json` (58 Slurm runs, job `64173649`).

### 5.1 Exact Orbit Classification
- **4-cell cubic FCC (`3^4 = 81` assignments of popping axis $a(h) \in \{x,y,z\}$ to the 4 octahedral holes):** Exactly **`6` $O_h$-orbits** (`3+6+12+12+24+24 = 81`): `xxxx` (3, 1-cell anisotropic `F14:4x6,6x8`), `xxyy` (6, 2-cell Williams `F14:4x2,5x8,6x4`), `xxzz` (12, 2-cell `F12:4x4,5x4,6x4` + `F16:4x4,5x4,6x8`), `xyzx` (12, `F12`×2 + `F14(W)` + `F18:4x6,6x12`), `xxxy` (24, `F12 + F14(W) + F14(aniso) + F16`), and `xxyz` (24, **contains a 12-pentagon dodecahedron `F12:5x12`** + `F14(W)`×2 + `F16`).
- **2-cell HCP (`3^2 = 9` assignments):** Exactly **`2` $D_{3h}$-orbits** (`3+6 = 9`): `aligned_00` (`3`, `F14:4x6,6x8`) and `twisted_01` (`6`, `F14:4x4,5x4,6x6`).
- All 18 generated base meshes (including 5 `abac4_*` double-HCP Barlow polytypes and `bcc_kelvin`) pass automated sheet-valence = 3, vertex edge-valence = 4, closed oriented 2-manifold per cell, exact volume sum = $|\det P|$, and $\delta \to 0$ limit $= 12\sqrt{2}$ to $\le 1.7\times 10^{-10}$.

### 5.2 Key ISO C++17 Plateau-Foam Solver Results (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`)

Central finite-difference gradient checks pass on all tested topologies (`max_abs_err` $= 4.4\times 10^{-9}$ to $5.4\times 10^{-8}$). Exact Ericson point-to-triangle distance checks `r_min/R` on every triangle against nearby ball images.

| Run (`data/foam_runs/*.json`) | Level (`NT`) | `A_raw` | `A_inf (p=2)` | `r_min/R` | `contact` | `min_ang` | `kkt_inf` | Interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bcc_kelvin_vfix_L4` | L4 (`9216`) | `17.828104` | **`17.827971`** | `1.000000` | `0.00%` | `40.4°` | `3.5e-6` | Exact match to Brakke `17.82797` (`1e-6`) |
| `fcc2_williams_vfix_L4` | L4 (`18432`) | `16.957119` | **`16.957324`** | `0.997400` | `1.19%` | `0.00°` | `9.6e-4` | Converging to Brakke `16.95745` |
| `fcc2_williams_vfix_L4_os10005` | L4 (`18432`) | `16.957560` | **`16.957502`** | `0.999448` | `0.00%` | `16.8°` | `3.7e-3` | Slightly inflated (`obs_scale=1.0005`) |
| `fcc2_williams_free_L4` | L4 (`18432`) | `16.957221` | `16.955857` | `0.996556` | `1.30%` | `0.00°` | `1.4e-4` | `V=[5.642, 5.671]`, chordal spread shrinking |
| `fcc4_xxyy_vfix_L3` | L3 (`9216`) | `16.956463` | `16.956396` | `0.991398` | `2.16%` | `0.00°` | `3.7e-3` | Matches `fcc2_williams_vfix_L3` (`16.956480`) |
| `fcc2_aniso_vfix_L4` | L4 (`18432`) | `16.958359` | **`16.958269`** | `0.998337` | `0.39%` | `0.00°` | `6.4e-4` | 1-cell `arXiv:2407.07534` Problem (5) cand. |
| `fcc4_zzzz_vfix_L2` | L2 (`2304`) | `16.959581` | `16.958389` | `0.998057` | `0.00%` | `16.3°` | `6.5e-6` | Matches `fcc2_aniso_vfix_L2` to `2e-8` |
| `hcp2_01_vfix_L4` | L4 (`18432`) | `16.957724` | **`16.957972`** | `0.996109` | `0.91%` | `0.00°` | `3.4e-3` | HCP twisted; `+0.0005` above Williams |
| `abac4_0101_vfix_L3` | L3 (`9216`) | `16.956009` | `16.955812` | `0.991675` | `1.72%` | `12.9°` | `1.3e-3` | **Unresolved lead:** beats Williams at `L3` |
| `hcp2_00_vfix_L4` | L4 (`18432`) | `16.951420` | `16.952914` | `0.989663` | `2.81%` | `0.00°` | `8.2e-3` | **Inconclusive:** low `r_min/R` sag risk |
| `fcc4_xxyz_free_L3` | L3 (`9216`) | `16.951114` | `16.954305` | `0.983594` | `3.19%` | `0.00°` | `1.3e-2` | **Inconclusive:** low `r_min/R` sag risk |
| `fcc4_xyzx_vfix_L2` | L2 (`2304`) | `16.881853` | `16.898143` | `0.871213` | `0.00%` | `0.53°` | `1.3e-1` | **Rejected artifact:** `12.9%` sag (`A_cert=22.24`) |
| `fcc2_yz_vfix_L2` | L2 (`1152`) | `16.882364` | `16.882525` | `0.898248` | `0.00%` | `0.00°` | `4.8e-2` | **Rejected artifact:** rises to `17.148` at `L3` |

**Free-volume convergence check on `fcc2_williams`:** Unconstrained volume spread drops sharply with refinement — `V=[5.190, 6.124]` (`spread=0.935`, `r_min/R=0.9396`) at `L1` $\to$ `[5.514, 5.800]` (`0.286`, `0.9704`) at `L2` $\to$ `[5.615, 5.699]` (`0.084`, `0.9918`) at `L3` $\to$ `[5.642, 5.671]` (`0.029`, `0.9966`) at `L4` — consistent with coarse-mesh chordal sag rather than genuine symmetry breaking.

**FCC lattice deformation sweep (`L2 vol-fixed`, vs undeformed `16.956551`):**
- `tet_z_101`: `17.066875` (`+0.110324`); `tet_x_101`: `17.071018` (`+0.114467`); `tet_y_101`: `17.071019` (`+0.114468`). Notice `+1%` along the non-square axis `z` beats `x`/`y` by `0.00414` (genuine Williams anisotropy!), yet Theorem 3's exact BCT corner penalty ($+8\sqrt{2}\times 0.01 = +0.11314$) overwhelms it by **`27×`**.
- `tet_z_098`: `17.136768`; `tet_z_103`: `17.287368`; `shear_xy_002`: `17.299649`; `ortho_102_100_098`: `17.309852`; `tet_z_095`: `17.372914`.

**Explicit limitation:** We do **not** claim `abac4_0101`, `hcp2_00`, or `fcc4_xxyz` beats Brakke's `16.95745` in the continuum limit; confirming or ruling out `abac4_0101_vfix_L3` (`16.956009` vs Williams `16.956480`) and resolving `hcp2_00` / `fcc4_xxyz` requires adaptive contact-zone refinement (`L5+` or exact spherical-cap elements) with `r_min/R >= 0.9999` and `kkt_inf < 1e-6`.

---

## 6. Dynamic Primary-Source Audit (`data/audit_report.json`)

Strictly `10` `checked_by_calculation` entries (`2` dynamically flagged, zero hardcoded booleans), `2` bibliographic findings, and `8` `manual_reading_only` entries:
- **Flagged `AUD-04`:** Bezdek `arXiv:1111.3092v4` (p. 3, ref [6], Nov 2011 personal comm.) and the PC-1624 card quote `16.95753`, whereas Brakke's own published Surface Evolver page reports `16.95745` (`diff = 8.0e-5`).
- **Flagged `AUD-07`:** `arXiv:2407.07534v3` Prop. 5.3 uses `0.998 * I(T) = 17.820694` vs Brakke's Kelvin `17.82797` (`diff = 7.28e-3`, consistent lower bound).
- **Kerning note (`AUD-08`):** On p. 2 of `arXiv:2610.13975v1`, Ghostscript `txtwrite` merges `3` and `2^{1/3}` into `32^{1/3}`; visual PNG inspection confirms $3\cdot 2^{1/3}(1+2\sqrt{3}) = 16.8732467813$, matching printed `16.873247` (`0.573440%` gap below $12\sqrt{2}$).
- **Bibliographic findings:** `BIB-01` duplicate Bezdek (2013) entry as `[4]` and `[5]` in `arXiv:2407.07534v3`; `BIB-02` LaTeX `\today` date `September 26, 2018` on `arXiv:1111.3092v4` (`22 Nov 2011`).
