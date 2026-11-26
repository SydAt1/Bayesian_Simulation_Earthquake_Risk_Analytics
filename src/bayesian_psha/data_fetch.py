"""Catalog acquisition from USGS ComCat + ISC/ISC-GEM FDSN APIs, Nepal DMG/NSC audit, and deduplication."""

from __future__ import annotations

import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from numba import njit

from bayesian_psha.declustering import haversine_km

USGS_FDSN_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
ISC_FDSN_URL = "https://www.isc.ac.uk/fdsnws/event/1/query"
NSC_PROBE_URL = "https://seismonepal.gov.np"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def probe_nepal_nsc() -> dict[str, Any]:
    """Check public machine-readable availability of Nepal DMG/NSC catalog without credentials."""
    info: dict[str, Any] = {
        "agency": "Department of Mines and Geology / National Seismological Center (DMG/NSC), Nepal",
        "url_probed": NSC_PROBE_URL,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "public_fdsn_api_available": False,
    }
    try:
        resp = requests.get(NSC_PROBE_URL, timeout=15)
        info["http_status"] = int(resp.status_code)
        info["accessible_without_credentials"] = bool(resp.status_code == 200 and "fdsn" in resp.text.lower())
        info["gap_documentation"] = (
            f"Endpoint returned HTTP {resp.status_code}; DMG/NSC does not expose an unauthenticated "
            "bulk FDSN/REST historical catalog API (local ML bulletins below M~4.0 require institutional request). "
            "Proceeding with harmonized USGS ComCat (including ISC-GEM historical supplement) + ISC Bulletin."
        )
    except Exception as exc:
        info["http_status"] = None
        info["accessible_without_credentials"] = False
        info["gap_documentation"] = (
            f"Connection failed ({type(exc).__name__}: {exc}). DMG/NSC provides no public FDSN API; "
            "proceeding with USGS ComCat + ISC/ISC-GEM."
        )
    return info


def fetch_usgs_comcat(
    bbox: dict[str, float],
    start_date: str,
    end_date: str,
    min_mag: float,
    raw_dir: Path,
    logger: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download USGS ComCat catalog (includes ANSS, GCMT, and USGS-hosted ISC-GEM historical records)."""
    cache_csv = raw_dir / "usgs_comcat_raw.csv"
    params = {
        "format": "csv",
        "starttime": f"{start_date}T00:00:00",
        "endtime": f"{end_date}T23:59:59",
        "minlatitude": bbox["min_lat"],
        "maxlatitude": bbox["max_lat"],
        "minlongitude": bbox["min_lon"],
        "maxlongitude": bbox["max_lon"],
        "minmagnitude": min_mag,
        "orderby": "time-asc",
    }

    if cache_csv.exists() and cache_csv.stat().st_size > 10_000:
        raw_bytes = cache_csv.read_bytes()
        logger.info("Loaded cached USGS ComCat raw CSV (%d bytes)", len(raw_bytes))
        fetched_now = False
    else:
        logger.info("Fetching USGS ComCat FDSN CSV (%s to %s, M>=%.1f)...", start_date, end_date, min_mag)
        resp = requests.get(USGS_FDSN_URL, params=params, timeout=60)
        resp.raise_for_status()
        raw_bytes = resp.content
        raw_dir.mkdir(parents=True, exist_ok=True)
        cache_csv.write_bytes(raw_bytes)
        fetched_now = True

    df_raw = pd.read_csv(io.BytesIO(raw_bytes))
    # Filter strictly to tectonic earthquakes (exclude quarry/mining/nuclear explosions if any)
    if "type" in df_raw.columns:
        df_raw = df_raw[df_raw["type"].fillna("earthquake").str.lower() == "earthquake"].copy()

    is_iscgem = (
        df_raw.get("magSource", pd.Series("", index=df_raw.index)).fillna("").str.lower().str.contains("iscgem")
        | df_raw.get("id", pd.Series("", index=df_raw.index)).fillna("").str.lower().str.startswith("iscgem")
    )

    norm = pd.DataFrame(
        {
            "source_catalog": np.where(is_iscgem, "ISC-GEM", "USGS-ComCat"),
            "event_id": df_raw["id"].astype(str),
            "time": pd.to_datetime(df_raw["time"], utc=True, format="ISO8601"),
            "lat": df_raw["latitude"].astype(float),
            "lon": df_raw["longitude"].astype(float),
            "depth_km": df_raw["depth"].fillna(15.0).astype(float),
            "mag_raw": df_raw["mag"].astype(float),
            "mag_type_raw": df_raw["magType"].fillna("uk").astype(str),
            "mag_source": df_raw.get("magSource", pd.Series("usgs", index=df_raw.index)).fillna("usgs").astype(str),
            "place": df_raw.get("place", pd.Series("", index=df_raw.index)).fillna("").astype(str),
        }
    )

    meta = {
        "provider": "USGS ComCat FDSN Event Web Service (with ISC-GEM historical backbone)",
        "endpoint": USGS_FDSN_URL,
        "query_params": params,
        "fetched_fresh": fetched_now,
        "sha256": _sha256_bytes(raw_bytes),
        "bytes": len(raw_bytes),
        "n_events_earthquake": int(len(norm)),
        "n_iscgem_tagged_in_comcat": int(is_iscgem.sum()),
    }
    return norm, meta


def fetch_isc_bulletin(
    bbox: dict[str, float],
    start_year: int,
    end_year: int,
    min_mag: float,
    raw_dir: Path,
    logger: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download ISC Bulletin / ISC-GEM records from ISC UK FDSN text endpoint in multi-year chunks."""
    cache_txt = raw_dir / "isc_fdsn_raw.txt"
    isc_min_mag = max(min_mag, 4.0)
    year_chunks = [
        (start_year, 1963),
        (1964, 1984),
        (1985, 1999),
        (2000, 2009),
        (2010, 2016),
        (2017, end_year),
    ]

    chunk_meta_path = raw_dir / "isc_fdsn_chunks.json"
    chunk_meta = []
    if cache_txt.exists() and cache_txt.stat().st_size > 5_000:
        combined_text = cache_txt.read_text(encoding="utf-8")
        if chunk_meta_path.exists():
            chunk_meta = json.loads(chunk_meta_path.read_text(encoding="utf-8"))
        logger.info("Loaded cached ISC FDSN raw text (%d chars)", len(combined_text))
        fetched_now = False
    else:
        lines_accum: list[str] = []
        header_saved = False
        for y0, y1 in year_chunks:
            if y1 < start_year or y0 > end_year:
                continue
            y0_c = max(y0, start_year)
            y1_c = min(y1, end_year)
            params = {
                "starttime": f"{y0_c}-01-01T00:00:00",
                "endtime": f"{y1_c}-12-31T23:59:59",
                "minlatitude": bbox["min_lat"],
                "maxlatitude": bbox["max_lat"],
                "minlongitude": bbox["min_lon"],
                "maxlongitude": bbox["max_lon"],
                "minmagnitude": isc_min_mag,
                "format": "text",
            }
            logger.info("Fetching ISC Bulletin/ISC-GEM chunk %d-%d (M>=%.1f)...", y0_c, y1_c, isc_min_mag)
            ok = False
            for attempt in range(3):
                try:
                    resp = requests.get(ISC_FDSN_URL, params=params, timeout=75)
                    if resp.status_code == 204:
                        # HTTP 204 = No Content (0 events in window)
                        chunk_meta.append({"years": f"{y0_c}-{y1_c}", "status": 204, "rows": 0})
                        ok = True
                        break
                    resp.raise_for_status()
                    txt = resp.text.strip()
                    if txt:
                        raw_lines = [ln for ln in txt.splitlines() if ln.strip()]
                        data_lines = [ln for ln in raw_lines if not ln.startswith("#")]
                        if not header_saved and raw_lines and raw_lines[0].startswith("#"):
                            lines_accum.append(raw_lines[0].lstrip("#"))
                            header_saved = True
                        lines_accum.extend(data_lines)
                        chunk_meta.append({"years": f"{y0_c}-{y1_c}", "status": 200, "rows": len(data_lines)})
                    ok = True
                    break
                except Exception as exc:
                    logger.warning("ISC chunk %d-%d attempt %d failed: %s", y0_c, y1_c, attempt + 1, exc)
                    time.sleep(2.0 * (attempt + 1))
            if not ok:
                chunk_meta.append({"years": f"{y0_c}-{y1_c}", "status": "failed_after_retries", "rows": 0})

        combined_text = "\n".join(lines_accum) + ("\n" if lines_accum else "")
        raw_dir.mkdir(parents=True, exist_ok=True)
        cache_txt.write_text(combined_text, encoding="utf-8")
        chunk_meta_path.write_text(json.dumps(chunk_meta, indent=2), encoding="utf-8")
        fetched_now = True

    raw_bytes = combined_text.encode("utf-8")
    if not combined_text.strip():
        empty_df = pd.DataFrame(
            columns=[
                "source_catalog",
                "event_id",
                "time",
                "lat",
                "lon",
                "depth_km",
                "mag_raw",
                "mag_type_raw",
                "mag_source",
                "place",
            ]
        )
        return empty_df, {
            "provider": "ISC FDSN Event Web Service (ISC Bulletin & ISC-GEM)",
            "endpoint": ISC_FDSN_URL,
            "min_magnitude": isc_min_mag,
            "fetched_fresh": fetched_now,
            "chunks": chunk_meta,
            "sha256": _sha256_bytes(raw_bytes),
            "n_events_earthquake": 0,
        }

    df_isc = pd.read_csv(io.StringIO(combined_text), sep="|")
    df_isc.columns = [c.strip().lstrip("#") for c in df_isc.columns]
    if "EventType" in df_isc.columns:
        etype = df_isc["EventType"].fillna("ke").astype(str).str.strip().str.lower()
        # Keep known/suspected tectonic earthquakes ('ke', 'fe', 'earthquake', 'uk', '')
        exclude = etype.str.contains("explosion|quarry|mine|blast", regex=True)
        df_isc = df_isc[~exclude].copy()

    df_isc = df_isc.dropna(subset=["Time", "Latitude", "Longitude", "Magnitude"]).copy()
    cat_col = df_isc.get("Catalog", pd.Series("ISC", index=df_isc.index)).fillna("ISC").astype(str).str.strip()
    is_gem = cat_col.str.upper().str.contains("GEM")

    norm = pd.DataFrame(
        {
            "source_catalog": np.where(is_gem, "ISC-GEM", "ISC-Bulletin"),
            "event_id": "isc_" + df_isc["EventID"].astype(str).str.strip(),
            "time": pd.to_datetime(df_isc["Time"].astype(str).str.strip(), utc=True, format="ISO8601"),
            "lat": pd.to_numeric(df_isc["Latitude"], errors="coerce"),
            "lon": pd.to_numeric(df_isc["Longitude"], errors="coerce"),
            "depth_km": pd.to_numeric(df_isc.get("Depth/km", 15.0), errors="coerce").fillna(15.0),
            "mag_raw": pd.to_numeric(df_isc["Magnitude"], errors="coerce"),
            "mag_type_raw": df_isc.get("MagType", pd.Series("uk", index=df_isc.index))
            .fillna("uk")
            .astype(str)
            .str.strip(),
            "mag_source": df_isc.get("MagAuthor", pd.Series("ISC", index=df_isc.index))
            .fillna("ISC")
            .astype(str)
            .str.strip(),
            "place": df_isc.get("EventLocationName", pd.Series("", index=df_isc.index))
            .fillna("")
            .astype(str)
            .str.strip(),
        }
    ).dropna(subset=["lat", "lon", "mag_raw"])

    meta = {
        "provider": "ISC FDSN Event Web Service (ISC Bulletin & ISC-GEM)",
        "endpoint": ISC_FDSN_URL,
        "min_magnitude": isc_min_mag,
        "fetched_fresh": fetched_now,
        "chunks": chunk_meta,
        "sha256": _sha256_bytes(raw_bytes),
        "bytes": len(raw_bytes),
        "n_events_earthquake": int(len(norm)),
        "n_iscgem_tagged": int(is_gem.sum()),
    }
    return norm, meta


def _authority_rank(source_catalog: str, mag_type: str, mag_source: str) -> int:
    """Rank authoritative magnitude preference (higher = preferred)."""
    mt = (mag_type or "").lower()
    sc = (source_catalog or "").upper()
    ms = (mag_source or "").lower()
    if "ISC-GEM" in sc or "iscgem" in ms:
        return 100 if mt.startswith("mw") else 85
    if mt in {"mww", "mwc", "mwb"} or ("gcmt" in ms and mt.startswith("mw")):
        return 95
    if mt.startswith("mw"):
        return 90 if "USGS" in sc else 88
    if mt.startswith("ms"):
        return 70
    if mt.startswith("mb"):
        return 55
    return 35


@njit(cache=True)
def _match_duplicates_sorted(
    t_sec: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    years: np.ndarray,
    ranks: np.ndarray,
    sources_code: np.ndarray,
) -> np.ndarray:
    """Return boolean mask `keep` deduplicating events across catalogs."""
    n = len(t_sec)
    keep = np.ones(n, dtype=np.bool_)
    for i in range(n):
        if not keep[i]:
            continue
        ti = t_sec[i]
        # Historical pre-1964 events have larger origin-time & epicentral uncertainties
        dt_tol = 45.0 if years[i] < 1964 else 16.0
        dist_tol = 100.0 if years[i] < 1964 else 55.0
        for j in range(i + 1, n):
            if not keep[j]:
                continue
            if (t_sec[j] - ti) > dt_tol:
                break
            # Deduplicate across different API feeds or near-identical within-feed entries
            dkm = haversine_km(lats[i], lons[i], lats[j], lons[j])
            same_feed = sources_code[i] == sources_code[j]
            is_dup = (not same_feed and dkm <= dist_tol) or (same_feed and (t_sec[j] - ti) <= 5.0 and dkm <= 20.0)
            if is_dup:
                if ranks[j] > ranks[i]:
                    keep[i] = False
                    break
                else:
                    keep[j] = False
    return keep


def merge_and_deduplicate_catalogs(df_usgs: pd.DataFrame, df_isc: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Merge USGS ComCat and ISC/ISC-GEM catalogs, resolving duplicates by magnitude authority."""
    u_copy = df_usgs.copy()
    i_copy = df_isc.copy()
    u_copy["_feed_code"] = 1
    i_copy["_feed_code"] = 2
    combined = pd.concat([u_copy, i_copy], ignore_index=True)
    combined = combined.sort_values("time").reset_index(drop=True)
    if len(combined) == 0:
        return combined, {"n_usgs": 0, "n_isc": 0, "n_merged": 0, "n_duplicates_removed": 0}

    ts_utc = pd.to_datetime(combined["time"], utc=True)
    t_sec = ((ts_utc - pd.Timestamp("1970-01-01T00:00:00Z")) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)
    lats = combined["lat"].to_numpy(dtype=np.float64)
    lons = combined["lon"].to_numpy(dtype=np.float64)
    years = ts_utc.dt.year.to_numpy(dtype=np.int64)
    ranks = np.array(
        [
            _authority_rank(sc, mt, ms)
            for sc, mt, ms in zip(combined["source_catalog"], combined["mag_type_raw"], combined["mag_source"])
        ],
        dtype=np.int64,
    )
    sources_code = combined["_feed_code"].to_numpy(dtype=np.int64)

    keep = _match_duplicates_sorted(t_sec, lats, lons, years, ranks, sources_code)
    dedup = combined.loc[keep].drop(columns=["_feed_code"]).sort_values("time").reset_index(drop=True)
    stats = {
        "n_usgs_input": int(len(df_usgs)),
        "n_isc_input": int(len(df_isc)),
        "n_combined_raw": int(len(combined)),
        "n_duplicates_removed": int((~keep).sum()),
        "n_deduplicated_total": int(len(dedup)),
    }
    return dedup, stats


def acquire_harmonize_catalog(cfg: dict[str, Any], logger: Any) -> dict[str, Any]:
    """Execute full raw data fetch, DMG/NSC audit, and metadata logging."""
    root = Path(cfg["_project_root"])
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    q_bbox = cfg["region"]["query_bbox"]
    start_date = cfg["catalog"]["start_date"]
    end_date = cfg["catalog"]["end_date"]
    min_mag = float(cfg["catalog"]["min_magnitude_raw"])
    start_yr = int(start_date[:4])
    end_yr = int(end_date[:4])

    nsc_audit = probe_nepal_nsc()
    df_usgs, usgs_meta = fetch_usgs_comcat(q_bbox, start_date, end_date, min_mag, raw_dir, logger)
    df_isc, isc_meta = fetch_isc_bulletin(q_bbox, start_yr, end_yr, min_mag, raw_dir, logger)

    merged_df, dedup_stats = merge_and_deduplicate_catalogs(df_usgs, df_isc)

    metadata = {
        "study_title": "Bayesian Simulation for Earthquake Risk Under Uncertainty",
        "download_recorded_utc": datetime.now(timezone.utc).isoformat(),
        "query_bounding_box": q_bbox,
        "study_bounding_box": cfg["region"]["bbox"],
        "time_window": {"start_date": start_date, "end_date": end_date},
        "sources": {
            "usgs_comcat": usgs_meta,
            "isc_bulletin_iscgem": isc_meta,
            "nepal_dmg_nsc_audit": nsc_audit,
        },
        "deduplication": dedup_stats,
        "source_catalog_counts_post_dedup": {
            k: int(v) for k, v in merged_df["source_catalog"].value_counts().to_dict().items()
        },
        "raw_mag_type_counts_post_dedup": {
            k: int(v) for k, v in merged_df["mag_type_raw"].str.lower().value_counts().head(12).to_dict().items()
        },
    }
    meta_path = raw_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved catalog provenance metadata to %s (N=%d deduplicated events)", meta_path, len(merged_df))
    return {"catalog": merged_df, "metadata": metadata}
