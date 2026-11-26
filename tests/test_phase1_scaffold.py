"""Phase 1 scaffold, GeoJSON geometry, and configuration integrity tests."""

from __future__ import annotations

import json
from pathlib import Path

from shapely.geometry import Point, shape

from bayesian_psha.config import PROJECT_ROOT, load_config, seed_everything


def test_configs_load_and_seed():
    smoke = load_config(PROJECT_ROOT / "configs" / "smoke.yaml")
    prod = load_config(PROJECT_ROOT / "configs" / "prod.yaml")
    assert smoke["mode"] == "smoke"
    assert prod["mode"] == "prod"
    assert prod["simulation"]["n_catalogs"] >= 10000
    assert set(prod["sites"].keys()) == {"Kathmandu", "Pokhara", "Biratnagar", "Dhangadhi"}

    rng1 = seed_everything(smoke["seed"])
    rng2 = seed_everything(smoke["seed"])
    assert rng1.random() == rng2.random()


def test_tectonic_zones_cover_focus_sites():
    zones_path = PROJECT_ROOT / "data" / "processed" / "zones" / "himalayan_zones.geojson"
    assert zones_path.exists()
    data = json.loads(zones_path.read_text(encoding="utf-8"))
    assert len(data["features"]) == 5

    polys = [shape(feat["geometry"]) for feat in data["features"]]
    for poly in polys:
        assert poly.is_valid
        assert poly.area > 0.0

    prod = load_config(PROJECT_ROOT / "configs" / "prod.yaml")
    for site_name, s in prod["sites"].items():
        pt = Point(s["lon"], s["lat"])
        containing = [
            feat["properties"]["zone_id"]
            for feat, poly in zip(data["features"], polys)
            if poly.covers(pt)
        ]
        assert len(containing) >= 1, f"Site {site_name} not covered by any tectonic zone!"


def test_preregistered_docs_exist():
    for doc in ["HYPOTHESES.md", "PRIORS.md", "PHASE_GATES.md", "CITATIONS_TO_VERIFY.md"]:
        p = PROJECT_ROOT / "docs" / doc
        assert p.exists() and p.stat().st_size > 200
