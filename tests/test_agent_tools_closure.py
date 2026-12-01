"""
Unit tests verifying Stage 4 upgrades to chat_agent/tools.py:
- optimize_reverse_design calls real IntegratedAssessmentEngine + ParameterRepository bounds
- calibrate_process_parameters uses real literature/pathway priors (no hardcoded synthetic obs)
- search_literature, query_realtime_telemetry, predict_crystal_properties emit explicit data_mode tags
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import chat_agent.tools as tools
from pgloop.integrated_assessment.engine import IntegratedAssessmentEngine
from pgloop.knowledge.parameter_ranges import build_parameter_ranges_from_extracted
from pgloop.knowledge.repository import ParameterRepository


def _build_temp_repo(tmp_path: Path) -> ParameterRepository:
    extracted = tmp_path / "extracted"
    ranges = tmp_path / "ranges"
    extracted.mkdir()
    samples = [
        ("p1_extracted.json", 0.91, 0.14, 18.0, 120.0, 0.86),
        ("p2_extracted.json", 0.92, 0.16, 22.0, 145.0, 0.89),
        ("p3_extracted.json", 0.93, 0.19, 26.0, 175.0, 0.91),
        ("p4_extracted.json", 0.94, 0.22, 32.0, 210.0, 0.94),
        ("p5_extracted.json", 0.95, 0.25, 38.0, 260.0, 0.96),
    ]
    for fname, caso4, moist, elec, steam, yld in samples:
        (extracted / fname).write_text(
            json.dumps(
                {
                    "composition": {"CaSO4": caso4, "moisture": moist},
                    "lci": {
                        "functional_unit": "1 tonne PG",
                        "energy_consumption": {"electricity": f"{elec} kWh/t", "steam": f"{steam} MJ/t"},
                        "yield": yld,
                    },
                }
            ),
            encoding="utf-8",
        )
    res = build_parameter_ranges_from_extracted(extracted, ranges)
    return ParameterRepository(db_path=res["output_files"]["sqlite_db"])


def test_reverse_design_uses_real_engine_and_repository_bounds(tmp_path: Path, monkeypatch):
    """optimize_reverse_design should pull bounds from ParameterRepository and evaluate via real engine."""
    repo = _build_temp_repo(tmp_path)
    engine = IntegratedAssessmentEngine(country="China", parameter_source="database", repository=repo)
    monkeypatch.setattr(tools, "parameter_repository", repo)
    monkeypatch.setattr(tools, "assessment_engine", engine)

    raw = tools.optimize_reverse_design(
        pathway_code="PG-CementProd",
        target_gwp_max=50.0,
        target_npv_min=-1e9,
        n_iterations=4,
    )
    res = json.loads(raw)
    assert res["evaluator_mode"] == "real_integrated_assessment_engine"
    assert res["bounds_source"] == "literature_repository"
    assert res["parameter_bounds"]["drying_energy_mj_per_t"] == [120.0, 260.0]
    assert res["parameter_bounds"]["electricity_kwh_per_t"] == [18.0, 38.0]
    assert "temperature_c" in res["optimal_parameters"]


def test_mcmc_calibration_uses_repository_priors(tmp_path: Path, monkeypatch):
    """calibrate_process_parameters should sample from real literature priors and report data_mode."""
    repo = _build_temp_repo(tmp_path)
    engine = IntegratedAssessmentEngine(country="China", parameter_source="database", repository=repo)
    monkeypatch.setattr(tools, "parameter_repository", repo)
    monkeypatch.setattr(tools, "assessment_engine", engine)

    raw = tools.calibrate_process_parameters(pathway_code="PG-CementProd", n_samples=200)
    res = json.loads(raw)
    assert res["data_mode"] == "literature_repository"
    assert res["prior_sources"]["moisture_fraction"] == "literature_empirical"
    assert 0.14 <= res["posterior_means"]["moisture_fraction"] <= 0.25


def test_fallback_data_mode_tags_are_explicit(tmp_path: Path, monkeypatch):
    """Offline fallbacks in search_literature, telemetry, and crystal properties must be tagged."""
    monkeypatch.setattr(tools, "rag_engine", None)
    lit = tools.search_literature("cement phosphogypsum")
    assert "[DATA_MODE: fallback_offline_synthesis]" in lit

    monkeypatch.setattr(tools.DataHub, "TELEMETRY_DB", tmp_path / "missing_telemetry.db")
    tel = json.loads(tools.query_realtime_telemetry(limit=2))
    assert tel["data_mode"] == "fallback_synthetic"
    assert len(tel["records"]) == 2

    crys = json.loads(tools.predict_crystal_properties("unknown_mineral_xyz"))
    assert crys["data_mode"] == "fallback_generalized"
