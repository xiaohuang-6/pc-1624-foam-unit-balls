# PC-1624: Minimum mean surface area of three-dimensional foam cells containing unit balls

Partial result for OpenRSI Physics Commons problem **PC-1624** (`PC-001624`).

**Honest scope:** Determining the global infimum of Bezdek's lower mean surface area $\underline{s}(\mathcal{T})$ over all measurable finite-perimeter tilings of $\mathbb{R}^3$ (allowing unequal cell volumes, nonconvex boundaries, and arbitrarily many cells per period or aperiodic tilings) with uniformly bounded cell diameters and one unit ball per cell remains strictly **open**. Even the 1-cell lattice-periodic case (Cesaroni–Novaga, `arXiv:2407.07534`, Problem (5)) and the FCC Conjecture remain open.

## What this repository proves and computes

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`):** Universal measurable lower bound $\underline{s}(\mathcal{T}) \ge 4\pi \approx 12.5663706144$, exact ball-cap / free-boundary double-counting inequality $\bar{S} = \bar{S}_{\mathrm{cap}} + \bar{S}_{\mathrm{free}} \ge \max(4\pi, 8\pi\bar{\alpha})$ (forcing $\bar{S} > 12\sqrt{2}$ whenever $\bar{\alpha} > 0.6752372371$), explicit Swiss-cheese Jensen-concavity obstruction (`N = 10^6`: naive `12.6288` vs true `25.1327`), and 80-dps `python-flint` Arb benchmark ladder cross-checking Bezdek (`24/\sqrt{3}`), Kepler/isoperimetric (`V_{\mathrm{FCC}} = 4\sqrt{2}`), Hales' Strong Dodecahedral bound (`30(3-\sqrt{5})\sqrt{5-2\sqrt{5}} \approx 16.6508730855`), Cesaroni–Novaga's fixed-volume + Gauss floor (`3\cdot 2^{1/3}(1+2\sqrt{3}) \approx 16.8732467813`, `0.573440%` below $12\sqrt{2}$), FCC/HCP ($12\sqrt{2}$), BCC truncated octahedron ($4(2\sqrt{3}+1)$), and exact A15 Weaire–Phelan flat-face Voronoi scaling (`scripts/check_wp_a15.py`: `21.1801016550`).
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`):** Elementary, closed-form, watertight continuum surgery confined to the octahedral-hole checkerboard cubes $[-1,1]^3 + 2h$ (all 12 boundary edges fixed pointwise) proving
   $$\inf_{\mathcal{T}} \underline{s}(\mathcal{T}) \le 16.970021127936 < 12\sqrt{2} = 16.970562748477$$
   ($\Delta A = -0.000541620541$ at $d^* = 0.080563599736$) with **zero mesh discretization and without Taylor's minimal-cone classification**, valid simultaneously for 1-cell anisotropic, 2-cell Williams, all 81 4-cell FCC poppings, and $2^{\aleph_0}$ aperiodic tilings. Also catches the naive flat-face trapezoid obstacle trap (`A_raw = 16.970123`, `r_min/R = 0.999285`, rescaled `A_cert = 16.994416` loses!) and proves 2-sided positive net area cost for spherical (`+10.361228`), cubic (`+14.058875`), and octahedral (`+8.199552`) empty-cavity insertion. Cross-checked to `3.553e-15` against 2000-panel Simpson quadrature in ISO C++17.
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`):** Symbolic (`SymPy 1.14.0`) and 80-dps Arb verification of Cesaroni–Novaga's (`arXiv:2610.13975`) $K_4$ Selling–Voronoi graphical-zonotope identities (Eqs. (9)–(13), (82), (88)), exact FCC/BCC recovery, spot-checks of Propositions 5.3 and 6.1, and exact body-centered tetragonal (BCT) FCC→BCC corner slopes at $c/a = 1$: $-4\sqrt{2} = -5.656854$ (left) and $+8\sqrt{2} = +11.313708$ (right).
4. **Theorem 4 (`scripts/generate_meshes.py`, `src/foam_solver.cpp`, `scripts/prove_theorem_4.py`, `data/results_t4.json`):** Exact classification of all `3^4 = 81` 4-cell cubic FCC octahedral-hole poppings into `6` $O_h$ orbits and all `3^2 = 9` 2-cell HCP poppings into `2` $D_{3h}$ orbits; exact topological generator for 18 periodic Plateau-foam meshes (FCC 2-cell, all 6 FCC 4-cell orbits, HCP 2-cell, ABAC 4-cell double-HCP, BCC Kelvin); and a zero-dependency ISO C++17 periodic non-manifold Plateau-foam obstacle solver (`58` Slurm runs across `L2`–`L4` + lattice deformation sweep). Reproduces Brakke's Kelvin area to `1e-6` (`A_inf = 17.827971` vs `17.82797`), Brakke's Williams cell (`16.957119` raw / `16.957324` `A_inf` at `L4`, `16.957560` raw / `16.957502` `A_inf` with `obs_scale=1.0005`), measures 1-cell anisotropic FCC (`A_inf = 16.958269`), HCP twisted (`A_inf = 16.957972`), rejects coarse-mesh chordal-sag artifacts (`fcc4_xyzx_vfix_L2`, `fcc2_yz_vfix_L2`), confirms all 8 FCC lattice deformations raise area (`+0.110` to `+0.416`, matching BCT slopes), and flags `abac4_0101_vfix_L3` (`16.956009` vs Williams `16.956480` at `L3`, higher `r_min/R` and `min_angle=12.88°`), `hcp2_00_vfix_L4`, and `fcc4_xxyz_free_L3` as unresolved numerical leads requiring `L5+` adaptive contact-zone refinement.
5. **Dynamic primary-source audit (`scripts/audit_literature.py`, `data/audit_report.json`):** `10` `checked_by_calculation` entries (`2` dynamically flagged: `AUD-04` Bezdek/card `16.95753` vs Brakke web `16.95745`, and `AUD-07` `0.998*I(T)=17.82069` vs Brakke Kelvin `17.82797`), `2` bibliographic findings (`BIB-01` duplicate Bezdek 2013 ref `[4]/[5]` in `2407.07534v3`; `BIB-02` `September 26, 2018` LaTeX date on `1111.3092v4`), and `8` `manual_reading_only` entries. Zero copyrighted PDFs, `.tex`, or `.fe` files are redistributed.

## Reproducibility

```bash
./verify.sh
```

Requires only `bash`, `g++` (ISO C++17), and Python 3 with `sympy`, `python-flint`, `mpmath`, `numpy`, and `scipy`. All scripts explicitly refuse `-O` / `PYTHONOPTIMIZE=1` with exit code `2`. `verify.sh` checks `PYC_COUNT=0`, zero redistributed PDFs/`.tex`/`.fe`, SHA-256 `manifest.json`, zero-warning C++17 builds (`-std=c++17 -O2 -Wall -Wextra -Werror`), byte-identical recomputation of `data/*.json`, finite-difference gradient checks and `L0` smoke solve on `foam_solver`, Markdown math/header/leak checks, and `38/38` adversarial tamper tests.

## File Map

- `proof.md` — Complete mathematical proofs, tables, audit findings, and open scope
- `log.md` — Chronological development, bug-catch, and Slurm log
- `src/foam_solver.cpp` — Zero-dependency ISO C++17 periodic Plateau-foam obstacle solver
- `src/cross_check.cpp` — Zero-dependency ISO C++17 analytical cross-check for Theorems 1–3
- `scripts/` — `generate_meshes.py`, `prove_theorem_{1,2,3,4}.py`, `check_wp_a15.py`, `audit_literature.py`, `verify_cross.py`, `verify_manifest.py`, `check_md.py`, `tamper_tests.py`
- `data/` — JSON outputs (`results_t{1..4}.json`, `wp_a15_benchmark.json`, `cpp_crosscheck.json`, `source_digest.json`, `audit_report.json`), `meshes/` (18 base `.mesh` files), and `foam_runs/` (58 Slurm JSON runs)
- `trace/events.jsonl` — Redacted `pc-trace/1` provenance log
- `verify.sh`, `manifest.json`, `LICENSE` (Apache-2.0)

## License

Code under Apache-2.0; text and data under CC BY 4.0.
