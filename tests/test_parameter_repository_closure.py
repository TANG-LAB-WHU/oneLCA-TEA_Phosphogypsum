"""
End-to-end closure tests for Stage 2 & Stage 3:
Extracted JSONs -> parameter_ranges.py -> SQLite ParameterRepository
-> BasePathway dynamic injection -> IntegratedAssessmentEngine quantile & provenance.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pgloop.integrated_assessment.engine import IntegratedAssessmentEngine
from pgloop.knowledge.parameter_ranges import build_parameter_ranges_from_extracted
from pgloop.knowledge.repository import ParameterRepository
from pgloop.pathways.pg_cement import CementPathway


def _seed_extracted_papers(extracted_dir: Path) -> None:
    """Create 6 synthetic peer-reviewed paper extractions with realistic PG parameters."""
    papers = [
        ("paper_1_extracted.json", 0.91, 0.14, 18.0, 120.0, 0.88),
        ("paper_2_extracted.json", 0.92, 0.16, 22.0, 140.0, 0.90),
        ("paper_3_extracted.json", 0.93, 0.18, 25.0, 180.0, 0.92),
        ("paper_4_extracted.json", 0.94, 0.21, 30.0, 210.0, 0.93),
        ("paper_5_extracted.json", 0.95, 0.23, 35.0, 240.0, 0.95),
        ("paper_6_extracted.json", 0.96, 0.25, 42.0, 280.0, 0.96),
    ]
    for fname, caso4, moist, elec, steam, yld in papers:
        payload = {
            "composition": {
                "CaSO4": caso4,
                "moisture": moist,
                "ra226": 450.0,
            },
            "lci": {
                "functional_unit": "1 tonne PG",
                "energy_consumption": {
                    "electricity": f"{elec} kWh/t",
                    "steam": f"{steam} MJ/t",
                },
                "yield": yld,
            },
        }
        (extracted_dir / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_parameter_repository_sync_quantiles_and_provenance(tmp_path: Path):
    """Step 4 should build parameter_repo.sqlite with accurate quantiles, bounds, and provenance."""
    extracted_dir = tmp_path / "extracted"
    output_dir = tmp_path / "ranges"
    extracted_dir.mkdir()

    _seed_extracted_papers(extracted_dir)
    res = build_parameter_ranges_from_extracted(extracted_dir, output_dir)

    db_path = Path(res["output_files"]["sqlite_db"])
    assert db_path.exists()

    repo = ParameterRepository(db_path=db_path)
    summary = repo.get_summary()
    assert summary["exists"] is True
    assert summary["literature_backed_pathway_params"] > 0

    p10 = repo.get_pathway_parameters("PG-CementProd", stat="p10")
    p50 = repo.get_pathway_parameters("PG-CementProd", stat="median")
    p90 = repo.get_pathway_parameters("PG-CementProd", stat="p90")

    assert p10["electricity_kwh_per_t"] < p50["electricity_kwh_per_t"] < p90["electricity_kwh_per_t"]
    assert p10["drying_energy_mj_per_t"] < p50["drying_energy_mj_per_t"] < p90["drying_energy_mj_per_t"]

    # Bounds for reverse design
    bounds = repo.get_parameter_bounds("PG-CementProd")
    assert bounds["electricity_kwh_per_t"] == (18.0, 42.0)
    assert bounds["drying_energy_mj_per_t"] == (120.0, 280.0)

    # Distributions (n=6 >= 5 -> empirical)
    dists = repo.get_uncertainty_distributions("PG-CementProd")
    assert dists["electricity_kwh_per_t"]["source"] == "literature_empirical"
    assert dists["electricity_kwh_per_t"]["min"] == 18.0
    assert dists["electricity_kwh_per_t"]["max"] == 42.0

    # Provenance traces back to all 6 source papers
    prov = repo.get_provenance("PG-CementProd", "electricity_kwh_per_t")
    assert len(prov) == 6
    assert {r["source_file"] for r in prov} == {f"paper_{i}_extracted.json" for i in range(1, 7)}


def test_sparse_literature_sample_uses_pedigree_gsd(tmp_path: Path):
    """When sample_count < 5 (even n=1), repository should synthesize a Pedigree GSD interval."""
    extracted_dir = tmp_path / "extracted"
    output_dir = tmp_path / "ranges"
    extracted_dir.mkdir()

    (extracted_dir / "single_extracted.json").write_text(
        json.dumps(
            {
                "composition": {"CaSO4": 0.93},
                "lci": {"functional_unit": "1 tonne PG", "energy_consumption": {"electricity": "28 kWh/t"}},
            }
        ),
        encoding="utf-8",
    )
    res = build_parameter_ranges_from_extracted(extracted_dir, output_dir)
    repo = ParameterRepository(db_path=res["output_files"]["sqlite_db"])

    dists = repo.get_uncertainty_distributions("PG-CementProd")
    elec_dist = dists["electricity_kwh_per_t"]
    assert elec_dist["source"] == "literature_pedigree"
    assert elec_dist["min"] < 28.0 < elec_dist["max"]


def test_base_pathway_injects_from_repository_and_rebuilds_inventory(tmp_path: Path):
    """BasePathway should dynamically inject literature params, update LCI, and tag sources."""
    extracted_dir = tmp_path / "extracted"
    output_dir = tmp_path / "ranges"
    extracted_dir.mkdir()
    _seed_extracted_papers(extracted_dir)
    res = build_parameter_ranges_from_extracted(extracted_dir, output_dir)
    repo = ParameterRepository(db_path=res["output_files"]["sqlite_db"])

    pw_default = CementPathway(country="China", parameter_source="default")
    pw_lit = CementPathway(country="China", parameter_source="database", quantile="p90", repository=repo)

    assert pw_default.parameters["drying_energy_mj_per_t"] == 150
    assert pw_lit.parameters["drying_energy_mj_per_t"] > 240.0
    assert pw_lit.parameter_sources["drying_energy_mj_per_t"] == "literature"
    assert pw_lit.parameter_sources["transport_km"] == "default"

    # Parameter distributions should use literature empirical for electricity and default_20pct for transport
    dists = pw_lit.get_parameter_distributions()
    assert dists["electricity_kwh_per_t"]["source"] == "literature_empirical"
    assert dists["transport_km"]["source"] == "default_20pct"

    # Graceful fallback when repository DB does not exist
    missing_repo = ParameterRepository(db_path=tmp_path / "nonexistent.sqlite")
    pw_fallback = CementPathway(country="China", parameter_source="database", repository=missing_repo)
    assert pw_fallback.parameters["drying_energy_mj_per_t"] == 150
    assert all(v == "default" for v in pw_fallback.parameter_sources.values())


def test_integrated_assessment_engine_quantile_shift_and_provenance(tmp_path: Path):
    """IntegratedAssessmentEngine should shift GWP/CLCC across p10 vs p90 and report provenance."""
    extracted_dir = tmp_path / "extracted"
    output_dir = tmp_path / "ranges"
    extracted_dir.mkdir()
    _seed_extracted_papers(extracted_dir)
    res = build_parameter_ranges_from_extracted(extracted_dir, output_dir)
    repo = ParameterRepository(db_path=res["output_files"]["sqlite_db"])

    engine = IntegratedAssessmentEngine(country="China", parameter_source="database", repository=repo)
    res_p10 = engine.assess("PG-CementProd", parameter_quantile="p10")
    res_p90 = engine.assess("PG-CementProd", parameter_quantile="p90")

    gwp_p10 = res_p10["lca"]["impacts"]["climate_change"]
    gwp_p90 = res_p90["lca"]["impacts"]["climate_change"]
    assert gwp_p90 > gwp_p10

    assert res_p10["data_provenance"]["parameter_quantile"] == "p10"
    assert res_p90["data_provenance"]["parameter_quantile"] == "p90"
    assert res_p10["data_provenance"]["literature_parameter_count"] >= 5
    assert res_p10["data_provenance"]["parameter_sources"]["electricity_kwh_per_t"] == "literature"
