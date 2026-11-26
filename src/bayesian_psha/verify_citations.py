"""Programmatic DOI & citation verification against Crossref / doi.org Handle API."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import requests


def verify_bibtex_dois(bib_path: Path, audit_md_path: Path) -> dict[str, Any]:
    """Verify every BibTeX entry's DOI via doi.org Handle REST API; flag unverified entries."""
    text = bib_path.read_text(encoding="utf-8")
    # Parse @article{Key, ...} blocks
    blocks = re.split(r"(?=@\w+\s*\{)", text)
    verified = []
    flagged = []
    updated_blocks = []

    for blk in blocks:
        if not blk.strip().startswith("@"):
            updated_blocks.append(blk)
            continue
        m_key = re.match(r"@\w+\s*\{\s*([^,\s]+)", blk)
        key = m_key.group(1) if m_key else "UNKNOWN"
        m_doi = re.search(r"doi\s*=\s*\{([^}]+)\}", blk, flags=re.IGNORECASE)

        # Strip any prior % VERIFY_DOI tag so runs are idempotent
        clean_blk = re.sub(r"\s*%\s*VERIFY_DOI[^\n]*", "", blk)

        if not m_doi:
            flagged.append({"key": key, "doi": None, "reason": "Historical/conference work without assigned Crossref DOI"})
            clean_blk = clean_blk.rstrip() + " % VERIFY_DOI (no DOI assigned to pre-DOI proceedings/bulletin)\n\n"
            updated_blocks.append(clean_blk)
            continue

        doi = m_doi.group(1).strip()
        url = f"https://doi.org/api/handles/{doi}"
        ok = False
        try:
            resp = requests.get(url, timeout=12)
            if resp.status_code == 200:
                payload = resp.json()
                if payload.get("responseCode") == 1:
                    ok = True
        except Exception as exc:
            flagged.append({"key": key, "doi": doi, "reason": f"Network/timeout error: {exc}"})

        if ok:
            verified.append({"key": key, "doi": doi})
            updated_blocks.append(clean_blk)
        else:
            if not any(f["key"] == key for f in flagged):
                flagged.append({"key": key, "doi": doi, "reason": "Handle API did not return responseCode=1"})
            clean_blk = re.sub(
                r"(doi\s*=\s*\{[^}]+\})",
                r"\1 % VERIFY_DOI",
                clean_blk,
                flags=re.IGNORECASE,
            )
            updated_blocks.append(clean_blk)

    bib_path.write_text("".join(updated_blocks), encoding="utf-8")

    md_lines = [
        "# Citations & DOI Verification Audit (`CITATIONS_TO_VERIFY.md`)",
        "",
        f"- **Total BibTeX Entries Audited:** {len(verified) + len(flagged)}",
        f"- **Programmatically Verified via `https://doi.org/api/handles/<DOI>` (`responseCode == 1`):** {len(verified)}",
        f"- **Flagged with `% VERIFY_DOI` (No DOI assigned or unverified):** {len(flagged)}",
        "",
        "## Entries Flagged (`% VERIFY_DOI`)",
        "",
    ]
    if flagged:
        md_lines.append("| BibTeX Key | DOI | Audit Note |")
        md_lines.append("| :--- | :--- | :--- |")
        for f in flagged:
            md_lines.append(f"| `{f['key']}` | `{f['doi'] or 'N/A'}` | {f['reason']} |")
    else:
        md_lines.append("*Zero unverified DOIs — all entries resolved cleanly via `doi.org`.*")

    md_lines.extend(["", "## Verified Entries (`doi.org` Handle Confirmed)", ""])
    md_lines.append("| BibTeX Key | Verified DOI |")
    md_lines.append("| :--- | :--- |")
    for v in verified:
        md_lines.append(f"| `{v['key']}` | `https://doi.org/{v['doi']}` |")

    audit_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {"n_verified": len(verified), "n_flagged": len(flagged), "flagged": flagged}
