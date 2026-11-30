"""Adversarial Manuscript Number Scanner & Consistency Verifier against results.json.

Verifies three strict invariants:
1. Every numeric token inside `paper/metrics.tex` matches a numeric leaf in `results.json`.
2. Every numeric token inside `paper/tables/*.tex` matches a numeric leaf in `results.json`.
3. Every empirical/model/config number in `paper/main.tex` is pulled via a macro (`--strict-zero-literals`
   fails if ANY hand-typed prose/empirical number remains in `paper/main.tex`).

Usage:
    python -m bayesian_psha.audit_numbers --results results/prod/results.json --tex paper/main.tex --strict-zero-literals
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


def _flatten_json_numbers(obj: Any, prefix: str = "") -> list[tuple[str, float]]:
    """Extract all numeric leaf values (int/float, excluding booleans) with JSON paths."""
    items: list[tuple[str, float]] = []
    if isinstance(obj, bool) or obj is None:
        return items
    if isinstance(obj, (int, float)):
        items.append((prefix, float(obj)))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            items.extend(_flatten_json_numbers(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            p = f"{prefix}[{i}]"
            items.extend(_flatten_json_numbers(v, p))
    return items


def _strip_structural_latex(tex: str, strip_equation_identities: bool = False) -> str:
    """Remove comments, preamble, layout widths, citations, labels, refs, URLs, and pure formula identities."""
    if "\\begin{document}" in tex:
        tex = tex.split("\\begin{document}", 1)[1]

    lines = []
    for ln in tex.splitlines():
        ln_clean = re.sub(r"(?<!\\)%.*$", "", ln)
        lines.append(ln_clean)
    body = "\n".join(lines)

    # Remove citations, refs, labels, urls, includegraphics options, layout specs
    body = re.sub(r"\\cite[a-zA-Z*]*\{[^}]*\}", " ", body)
    body = re.sub(r"\\(?:ref|eqref|label|url|input|bibliography|bibliographystyle)\{[^}]*\}", " ", body)
    body = re.sub(r"\\includegraphics\[[^\]]*\]\{[^}]*\}", " ", body)
    body = re.sub(r"\[[0-9.]+(?:em|pt|in|cm|mm|\\textwidth)\]", " ", body)
    body = re.sub(r"\{[0-9.]*\\textwidth\}", " ", body)
    body = re.sub(r"p\{[0-9.]+(?:cm|mm|in|em)\}", " ", body)

    # Normalize LaTeX en-dashes / em-dashes so ranges like 1900--2025 do not parse as negative -2025
    body = body.replace("\\text{--}", " ").replace("---", " ").replace("--", " ")

    # Remove standard mathematical notation symbols/subscripts/identities (never empirical data)
    for pat in [
        r"V_\{S30\}",
        r"Z_\{1\.0\}",
        r"Z_\{2\.5\}",
        r"M_\{c,90\}",
        r"W_\{90\}",
        r"\\mathrm\{PGA\}_\{95\}",
        r"\\mathrm\{PGA\}_\{05\}",
        r"\\mathrm\{yr\}\^\{-1\}",
        r"\\delta\\phi\s*=\s*0",
        r"\\Delta\\mathrm\{IG\}\s*>\s*0",
        r"\^\{p\s*-\s*1\}",
        r"\bSHA-256\b",
        r"M_0",
        r"K_0",
        r"d_0",
        r"q_s\s*-\s*1",
        r"q_s",
        r"S_1",
        r"S_\{1,[^}]+\}",
        r"\\geq\s*1\b",
        r"\\leq\s*1\b",
        r"\\delta_1",
        r"\\delta_2",
        r"\\tfrac\{1\}\{2\}",
        r"\\frac\{1\}\{2\}",
        r"\\ln\s*10",
        r"\\mathcal\{N\}\(0,\s*1\)",
        r"10\^\{-b",
        r"\\mathrm\{logit\}\^\{-1\}",
        r"p\s*-\s*1",
        r"q_s\s*-\s*1",
        r"1\s*\+\s*\\frac",
        r"\{1,\\dots,",
        r"\b3D\b",
        r"\bModel\s+[12]\b",
        r"\^2",
        r"_1",
        r"_2",
        r"\^\{\\dagger\}",
        r"\(\d+\)",
    ]:
        body = re.sub(pat, " ", body)

    if strip_equation_identities:
        body = re.sub(r"\(0,\s*\\[A-Za-z]+\{\}\)", " ", body)
    return body


def parse_macros(metrics_tex_path: Path) -> dict[str, str]:
    """Parse \\newcommand{\\Name}{Value} pairs from paper/metrics.tex."""
    if not metrics_tex_path.exists():
        return {}
    macros: dict[str, str] = {}
    pattern = re.compile(r"\\newcommand\{\\([A-Za-z0-9]+)\}\{(.*)\}\s*$")
    for ln in metrics_tex_path.read_text(encoding="utf-8").splitlines():
        m = pattern.match(ln.strip())
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def match_number_in_results(val: float, flat_nums: list[tuple[str, float]], raw_str: str) -> str | None:
    """Check whether `val` (or percentage `val/100`) matches any leaf in `results.json` at printed precision."""
    clean_s = raw_str.replace("{,}", "").replace(",", "").lstrip("+-")
    decimals = len(clean_s.split(".")[1]) if "." in clean_s else 0
    tol = 0.51 * (10.0 ** (-decimals)) if decimals > 0 else 0.51

    for path, rval in flat_nums:
        if abs(rval - val) <= tol:
            return path
        if abs(100.0 * rval - val) <= tol:
            return f"{path} (x100%)"
        if abs(abs(100.0 * rval) - abs(val)) <= tol:
            return f"{path} (|x100%|)"
        if abs(abs(rval) - abs(val)) <= tol and decimals >= 1:
            return f"{path} (|.|)"
    return None


def audit_manuscript(
    results_path: Path,
    main_tex_path: Path,
    metrics_tex_path: Path,
    tables_dir: Path,
    strict_no_hardcoded_results: bool = False,
) -> dict[str, Any]:
    """Scan metrics.tex, tables/*.tex, and main.tex against unified results.json."""
    results_obj = json.loads(results_path.read_text(encoding="utf-8"))
    flat_nums = _flatten_json_numbers(results_obj)
    macros = parse_macros(metrics_tex_path)

    num_regex = re.compile(r"(?<![A-Za-z0-9\\])[-+]?\d+(?:,\d{3}|\{,\}\d{3})*(?:\.\d+)?")

    # 1. Verify every macro in metrics.tex maps back to results.json
    unmatched_macros = []
    verified_macros = 0
    for mname, mbody in macros.items():
        clean_macro = mbody.replace("\\text{--}", " ").replace("--", " ")
        found_nums = num_regex.findall(clean_macro)
        for ns in found_nums:
            v = float(ns.replace("{,}", "").replace(",", ""))
            matched_path = match_number_in_results(v, flat_nums, ns)
            if matched_path is None:
                unmatched_macros.append({"macro": mname, "token": ns, "body": mbody})
            else:
                verified_macros += 1

    # 2. Verify every number inside auto-generated tables/*.tex maps back to results.json
    unmatched_table_nums = []
    for tpath in sorted(tables_dir.glob("*.tex")):
        tbody = _strip_structural_latex("\\begin{document}\n" + tpath.read_text(encoding="utf-8"))
        tbody = re.sub(r"\\multicolumn\{\d+\}", " ", tbody)
        tbody = re.sub(r"P_\{\\mathrm\{exc\},50\}=10\\%", " ", tbody)
        tbody = re.sub(r"P_\{\\mathrm\{exc\},50\}=2\\%", " ", tbody)
        tbody = re.sub(r"\b90\\%", " ", tbody)
        tbody = re.sub(r"\b95\\%", " ", tbody)
        for m in num_regex.finditer(tbody):
            ns = m.group(0)
            v = float(ns.replace("{,}", "").replace(",", ""))
            if match_number_in_results(v, flat_nums, ns) is None:
                unmatched_table_nums.append({"table": tpath.name, "token": ns})

    # 3. Scan main.tex prose/math after \begin{document} (with macros NOT expanded) to catch hand-typed numbers
    tex_lines = main_tex_path.read_text(encoding="utf-8").splitlines()
    in_doc = False
    literal_in_main_unmatched = []
    literal_in_main_all = []

    for line_no, line in enumerate(tex_lines, start=1):
        if "\\begin{document}" in line:
            in_doc = True
            continue
        if not in_doc or line.strip().startswith("%"):
            continue
        cleaned_ln = _strip_structural_latex("\\begin{document}\n" + line, strip_equation_identities=True)
        # Strip macro calls \MacroName{} or \MacroName (without digits)
        cleaned_ln = re.sub(r"\\[A-Za-z]+\{\}", " ", cleaned_ln)
        for m in num_regex.finditer(cleaned_ln):
            ns = m.group(0)
            v = float(ns.replace("{,}", "").replace(",", ""))
            mpath = match_number_in_results(v, flat_nums, ns)
            entry = {"line": line_no, "token": ns, "matched_json_path": mpath, "snippet": line.strip()[:100]}
            literal_in_main_all.append(entry)
            if mpath is None:
                literal_in_main_unmatched.append(entry)

    em_dash_lines = [
        i + 1 for i, ln in enumerate(tex_lines) if not ln.strip().startswith("%") and ("---" in ln or "\u2014" in ln)
    ]
    prosp_re = re.compile(r"(?<!pseudo-)(?<!pseudo)\bprospective(?:ly)?\b", re.IGNORECASE)
    unprefixed_prospective_lines = [
        i + 1 for i, ln in enumerate(tex_lines) if not ln.strip().startswith("%") and prosp_re.search(ln)
    ]

    report = {
        "results_file": str(results_path),
        "n_json_numeric_leaves": len(flat_nums),
        "n_macros_defined": len(macros),
        "n_macro_numbers_verified": verified_macros,
        "unmatched_macros": unmatched_macros,
        "unmatched_table_numbers": unmatched_table_nums,
        "n_literal_numbers_in_main_tex": len(literal_in_main_all),
        "n_unmatched_literals_in_main_tex": len(literal_in_main_unmatched),
        "unmatched_literals_in_main_tex": literal_in_main_unmatched,
        "all_literals_in_main_tex": literal_in_main_all,
        "em_dash_lines_in_main_tex": em_dash_lines,
        "unprefixed_prospective_lines": unprefixed_prospective_lines,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit manuscript numbers against unified results.json")
    parser.add_argument("--results", type=str, default="results/prod/results.json")
    parser.add_argument("--tex", type=str, default="paper/main.tex")
    parser.add_argument("--metrics", type=str, default="paper/metrics.tex")
    parser.add_argument("--tables", type=str, default="paper/tables")
    parser.add_argument("--strict-zero-literals", action="store_true")
    args = parser.parse_args()

    rep = audit_manuscript(
        Path(args.results),
        Path(args.tex),
        Path(args.metrics),
        Path(args.tables),
        strict_no_hardcoded_results=args.strict_zero_literals,
    )
    print(f"Macros defined: {rep['n_macros_defined']} | Verified macro numbers: {rep['n_macro_numbers_verified']}")
    print(f"Unmatched macros: {len(rep['unmatched_macros'])}")
    print(f"Unmatched table numbers: {len(rep['unmatched_table_numbers'])}")
    print(f"Literal numbers remaining in main.tex: {rep['n_literal_numbers_in_main_tex']} (unmatched: {rep['n_unmatched_literals_in_main_tex']})")
    print(f"Em-dash lines in main.tex: {len(rep['em_dash_lines_in_main_tex'])}")
    print(f"Unprefixed 'prospective' lines in main.tex: {len(rep['unprefixed_prospective_lines'])}")
    if rep["unmatched_macros"]:
        print("UNMATCHED MACROS:", rep["unmatched_macros"][:15])
    if rep["unmatched_table_numbers"]:
        print("UNMATCHED TABLE NUMS:", rep["unmatched_table_numbers"][:15])
    if rep["all_literals_in_main_tex"]:
        print("LITERAL NUMBERS IN MAIN.TEX:")
        for item in rep["all_literals_in_main_tex"][:35]:
            print(f"  L{item['line']}: '{item['token']}' -> {item['snippet']}")
    if rep["em_dash_lines_in_main_tex"]:
        print("EM-DASH LINES IN MAIN.TEX:", rep["em_dash_lines_in_main_tex"])
    if rep["unprefixed_prospective_lines"]:
        print("UNPREFIXED PROSPECTIVE LINES:", rep["unprefixed_prospective_lines"])
    if args.strict_zero_literals and (
        rep["unmatched_macros"]
        or rep["unmatched_table_numbers"]
        or rep["n_literal_numbers_in_main_tex"] > 0
        or rep["em_dash_lines_in_main_tex"]
        or rep["unprefixed_prospective_lines"]
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
