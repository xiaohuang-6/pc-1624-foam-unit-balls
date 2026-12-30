#!/usr/bin/env python3
"""Markdown hygiene, math-delimiter, header, and leak validator for PC-1624."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

if getattr(sys.flags, "optimize", 0) != 0:
    sys.stderr.write("ERROR: refusing optimized Python (-O / PYTHONOPTIMIZE)\n")
    sys.exit(2)

EXPECTED_HEADERS = [
    "### Problem",
    "### Which open part does this address?",
    "### Earlier submissions this builds on",
    "### Result",
    "### Claim",
    "### Checker verdict",
    "### Materials",
    "### AI trajectory",
    "### Sources used",
    "### Tools used",
    "### AI models and settings",
    "### Harness",
    "### Approximate AI working time",
    "### Tokens or cost",
    "### Contributors",
    "### Notes",
    "### Confirmation",
    "### Credit consent",
]

LEAK_PATTERNS = [
    r"answer_keys/",
    r"OpenPhysics-Bench",
    r"/pscratch/sd/x/xhuang6",
    r"/global/homes/x/xhuang6",
    r"ghp_[A-Za-z0-9]{20,}",
    r"github_pat_[A-Za-z0-9_]{20,}",
]


def check_math_balance(text: str, label: str) -> list[str]:
    errs = []
    # Strip fenced code blocks and inline backticks before checking $ / $$
    no_fence = re.sub(r"```.*?```", "", text, flags=re.S)
    no_code = re.sub(r"`[^`\n]+`", "", no_fence)
    # Count unescaped $$
    dd = re.findall(r"(?<!\\)\$\$", no_code)
    if len(dd) % 2 != 0:
        errs.append(f"{label}: unbalanced $$ count={len(dd)}")
    # Remove $$...$$ blocks before counting single $
    no_dd = re.sub(r"(?<!\\)\$\$.*?(?<!\\)\$\$", "", no_code, flags=re.S)
    s_toks = re.findall(r"(?<!\\)\$", no_dd)
    if len(s_toks) % 2 != 0:
        errs.append(f"{label}: unbalanced single $ count={len(s_toks)}")
    # Check forbidden > ```math blockquote math
    if re.search(r"^\s*>\s*```math", text, flags=re.M):
        errs.append(f"{label}: forbidden '> ```math' block")
    return errs


def main() -> None:
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    issue_md = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    ref_json = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    errs: list[str] = []
    for rel in ["README.md", "proof.md", "log.md"]:
        p = repo / rel
        if p.exists():
            txt = p.read_text()
            errs.extend(check_math_balance(txt, rel))
            for pat in LEAK_PATTERNS:
                if re.search(pat, txt):
                    errs.append(f"{rel}: leak pattern matched: {pat}")

    if issue_md is not None and issue_md.exists():
        body = issue_md.read_text()
        errs.extend(check_math_balance(body, issue_md.name))
        # Exact 18 ### headers, zero #### headers
        headers = [l.strip() for l in body.splitlines() if re.match(r"^#{1,6}\s+", l)]
        if headers != EXPECTED_HEADERS:
            errs.append(f"{issue_md.name}: header mismatch! got {len(headers)}: {headers}")
        if re.search(r"^####", body, flags=re.M):
            errs.append(f"{issue_md.name}: forbidden #### header found")
        if re.search(r"^\s*>\s*```math", body, flags=re.M):
            errs.append(f"{issue_md.name}: forbidden > ```math found")
        for pat in LEAK_PATTERNS:
            if re.search(pat, body):
                errs.append(f"{issue_md.name}: leak pattern matched: {pat}")
        # Check byte-exact tail against _ref_11303.json if provided
        if ref_json is not None and ref_json.exists():
            ref_body = json.loads(ref_json.read_text())["body"]
            for sec in ["### Contributors", "### Confirmation", "### Credit consent"]:
                if sec == "### Contributors":
                    r_seg = ref_body.split(sec)[1].split("### Notes")[0]
                    b_seg = body.split(sec)[1].split("### Notes")[0] if sec in body and "### Notes" in body else ""
                elif sec == "### Confirmation":
                    r_seg = ref_body.split(sec)[1].split("### Credit consent")[0]
                    b_seg = body.split(sec)[1].split("### Credit consent")[0] if sec in body and "### Credit consent" in body else ""
                else:
                    r_seg = ref_body.split(sec)[1]
                    b_seg = body.split(sec)[1] if sec in body else ""
                if r_seg != b_seg:
                    errs.append(f"{issue_md.name}: section {sec} is not byte-exact vs _ref_11303.json")

    if errs:
        for e in errs:
            sys.stderr.write("MD_ERR: " + e + "\n")
        sys.exit(1)
    print("CHECK_MD_OK")


if __name__ == "__main__":
    main()
