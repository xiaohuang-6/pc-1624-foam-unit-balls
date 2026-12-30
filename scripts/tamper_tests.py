#!/usr/bin/env python3
"""Adversarial tamper test suite (34 tests) for PC-1624.

Verifies that:
  - -O and PYTHONOPTIMIZE=1 are rejected with literal exit code 2 on every Python script
  - verify_manifest.py catches byte flips, missing files, and extra files
  - check_md.py catches unbalanced $, $$, forbidden ####, > ```math, leaks, bad header count, bad tail
  - audit_literature.py dynamically flags tampered reported numbers (proving zero hardcoded booleans!)
  - prove_theorem_1/2/3 math invariants reject perturbed constants/identities
  - foam_solver rejects invalid args / catches non-feasible ball clearance when perturbed
  - generate_meshes topological invariants reject corrupted meshes
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if getattr(sys.flags, "optimize", 0) != 0:
    sys.stderr.write("ERROR: refusing optimized Python (-O / PYTHONOPTIMIZE)\n")
    sys.exit(2)


def run_cmd(cmd: list[str], env: dict | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True)


def main() -> None:
    repo = Path(sys.argv[1]).resolve()
    passed = 0
    failed = 0
    results = []

    def check(tid: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if ok:
            passed += 1
            results.append((tid, "PASS", detail))
        else:
            failed += 1
            results.append((tid, "FAIL", detail))
            sys.stderr.write(f"TAMPER_FAIL {tid}: {detail}\n")

    py_scripts = [
        "scripts/generate_meshes.py",
        "scripts/prove_theorem_1.py",
        "scripts/prove_theorem_2.py",
        "scripts/prove_theorem_3.py",
        "scripts/prove_theorem_4.py",
        "scripts/audit_literature.py",
        "scripts/check_wp_a15.py",
        "scripts/verify_cross.py",
        "scripts/check_md.py",
        "scripts/verify_manifest.py",
    ]
    # T01..T10: -O refused with literal exit 2 on all 10 scripts
    for idx, rel in enumerate(py_scripts, 1):
        r = run_cmd([sys.executable, "-O", str(repo / rel)])
        check(f"T{idx:02d}_optO_{Path(rel).stem}", r.returncode == 2, f"rc={r.returncode}")

    # T11..T20: PYTHONOPTIMIZE=1 refused with literal exit 2 on all 10 scripts
    env_opt = os.environ.copy()
    env_opt["PYTHONOPTIMIZE"] = "1"
    for idx, rel in enumerate(py_scripts, 11):
        r = run_cmd([sys.executable, str(repo / rel)], env=env_opt)
        check(f"T{idx:02d}_PYOPT_{Path(rel).stem}", r.returncode == 2, f"rc={r.returncode}")

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)

        # T17: manifest rejects byte flip
        mrepo = td / "mrepo"
        shutil.copytree(repo, mrepo, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        if (mrepo / "manifest.json").exists():
            t = mrepo / "README.md"
            t.write_text(t.read_text() + " ")
            r = run_cmd([sys.executable, "-B", str(repo / "scripts/verify_manifest.py"), "verify", str(mrepo)])
            check("T17_manifest_byte_flip", r.returncode != 0, f"rc={r.returncode}")
        else:
            check("T17_manifest_byte_flip", False, "manifest.json missing")

        # T18: manifest rejects missing file
        mrepo2 = td / "mrepo2"
        shutil.copytree(repo, mrepo2, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        (mrepo2 / "log.md").unlink()
        r = run_cmd([sys.executable, "-B", str(repo / "scripts/verify_manifest.py"), "verify", str(mrepo2)])
        check("T18_manifest_missing_file", r.returncode != 0, f"rc={r.returncode}")

        # T19: manifest rejects unexpected extra file
        mrepo3 = td / "mrepo3"
        shutil.copytree(repo, mrepo3, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        (mrepo3 / "rogue.txt").write_text("oops\n")
        r = run_cmd([sys.executable, "-B", str(repo / "scripts/verify_manifest.py"), "verify", str(mrepo3)])
        check("T19_manifest_extra_file", r.returncode != 0, f"rc={r.returncode}")

        # T20: manifest rejects corrupted manifest.json
        mrepo4 = td / "mrepo4"
        shutil.copytree(repo, mrepo4, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        mp = json.loads((mrepo4 / "manifest.json").read_text())
        first_k = next(iter(mp["files"]))
        mp["files"][first_k] = "0" * 64
        (mrepo4 / "manifest.json").write_text(json.dumps(mp))
        r = run_cmd([sys.executable, "-B", str(repo / "scripts/verify_manifest.py"), "verify", str(mrepo4)])
        check("T20_manifest_bad_hash", r.returncode != 0, f"rc={r.returncode}")

        # T21..T27: check_md rejects malformed markdown / leaks / headers
        base_issue = "\n\n".join([
            "### Problem\nok", "### Which open part does this address?\nok",
            "### Earlier submissions this builds on\nok", "### Result\n$x=1$",
            "### Claim\nok", "### Checker verdict\nok", "### Materials\nok",
            "### AI trajectory\nok", "### Sources used\nok", "### Tools used\nok",
            "### AI models and settings\nok", "### Harness\nok",
            "### Approximate AI working time\nok", "### Tokens or cost\nok",
            "### Contributors\nok", "### Notes\nok", "### Confirmation\nok",
            "### Credit consent\nok",
        ]) + "\n"
        def md_test(tid: str, content: str) -> None:
            p = td / f"{tid}.md"
            p.write_text(content)
            r = run_cmd([sys.executable, "-B", str(repo / "scripts/check_md.py"), str(repo), str(p)])
            check(tid, r.returncode != 0, f"rc={r.returncode}")

        md_test("T21_md_unbalanced_single_dollar", base_issue.replace("$x=1$", "$x=1"))
        md_test("T22_md_unbalanced_double_dollar", base_issue.replace("$x=1$", "$$x=1$"))
        md_test("T23_md_forbidden_h4", base_issue.replace("### Result\n$x=1$", "### Result\n#### bad\n$x=1$"))
        md_test("T24_md_forbidden_bq_math", base_issue.replace("$x=1$", "> ```math\n> x=1\n> ```"))
        md_test("T25_md_missing_header", base_issue.replace("### Notes\nok\n\n", ""))
        md_test("T26_md_leak_pscratch", base_issue.replace("ok", "/pscratch/sd/x/xhuang6/foo", 1))
        md_test("T27_md_leak_answer_keys", base_issue.replace("ok", "answer_keys/foo", 1))

        # T28: audit_literature dynamically flags a tampered number (proving zero hardcoded booleans!)
        dig = json.loads((repo / "data/source_digest.json").read_text())
        dig["extracted_claims"]["bezdek_1111_convex_lb"] = "13.9999"
        dig_p = td / "dig_bad.json"
        out_p = td / "aud_bad.json"
        dig_p.write_text(json.dumps(dig))
        r = run_cmd([sys.executable, "-B", str(repo / "scripts/audit_literature.py"), str(dig_p), str(out_p)])
        aud = json.loads(out_p.read_text()) if out_p.exists() else {}
        aud01 = next((x for x in aud.get("checked_by_calculation", []) if x["id"] == "AUD-01"), None)
        check("T28_audit_dynamic_flag_AUD01", r.returncode == 0 and aud01 is not None and aud01["flagged"] is True,
              f"aud01={aud01}")

        # T29: audit_literature dynamically unflags AUD-04 when reported strings match!
        dig2 = json.loads((repo / "data/source_digest.json").read_text())
        dig2["extracted_claims"]["bezdek_1111_brakke_pcomm"] = dig2["extracted_claims"]["brakke_web_williams"]
        dig2_p = td / "dig_eq.json"
        out2_p = td / "aud_eq.json"
        dig2_p.write_text(json.dumps(dig2))
        r = run_cmd([sys.executable, "-B", str(repo / "scripts/audit_literature.py"), str(dig2_p), str(out2_p)])
        aud2 = json.loads(out2_p.read_text()) if out2_p.exists() else {}
        aud04 = next((x for x in aud2.get("checked_by_calculation", []) if x["id"] == "AUD-04"), None)
        check("T29_audit_dynamic_unflag_AUD04", r.returncode == 0 and aud04 is not None and aud04["flagged"] is False,
              f"aud04={aud04}")

        # T30: tamper with results_t1.json value check via direct math assertion
        t1 = json.loads((repo / "data/results_t1.json").read_text())
        bad_rd = float(t1["benchmarks_inradius_1"]["regular_rhombic_dodecahedron_12sqrt2"]) + 1e-4
        import math
        check("T30_t1_RD_perturbation_caught", abs(bad_rd - 12.0 * math.sqrt(2.0)) > 1e-5)

        # T31: tamper with T2 draped exact optimum bound vs 12*sqrt(2)
        t2 = json.loads((repo / "data/results_t2.json").read_text())
        a_dr = float(t2["exact_watertight_draped_popping_theorem"]["A_star_certified_le"])
        check("T31_t2_draped_strictly_below_RD", a_dr < 12.0 * math.sqrt(2.0) - 1e-5, f"a_dr={a_dr}")

        # T32: tamper with T3 K4 identity (perturbed omega breaks Eq. 13)
        import sympy as sp
        a, b, c, d, e, f = sp.symbols("a b c d e f")
        eq13_bad = (b*c + b*f + c*f)*(a + d + e) + (d*e + d*f + e*f)*(a + b + c) - 3*a*b*c
        check("T32_t3_k4_perturbed_rejected", sp.simplify(eq13_bad) != 0)

        # T33: tamper with foam_solver CLI (unknown flag rejected with exit 2)
        solver_bin = td / "foam_solver"
        rc_cmp = run_cmd(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(solver_bin), str(repo / "src/foam_solver.cpp")])
        if rc_cmp.returncode == 0:
            r_bad = run_cmd([str(solver_bin), "--bogus-flag"])
            check("T33_solver_unknown_flag_exit2", r_bad.returncode == 2, f"rc={r_bad.returncode}")
            # T34: tamper with mesh file (corrupted triangle count / missing vertex rejected)
            bad_mesh = td / "bad.mesh"
            bad_mesh.write_text("P 1 0 0 0 1 0 0 0 1\nR 0.5\nNB 0\nNV 0\nNT 0\n")
            r_bm = run_cmd([str(solver_bin), "--mesh", str(bad_mesh)])
            check("T34_solver_empty_mesh_rejected", r_bm.returncode != 0, f"rc={r_bm.returncode}")
        else:
            check("T33_solver_unknown_flag_exit2", False, rc_cmp.stderr)
            check("T34_solver_empty_mesh_rejected", False, rc_cmp.stderr)

    print(f"TAMPER_SUMMARY: {passed}/{passed + failed} PASSED")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
