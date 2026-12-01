"""Unit tests for the 8th pathway: PG-HAP (Mild Hydrothermal Upcycling to HAP Nanorods)."""

from pgloop.integrated_assessment.engine import IntegratedAssessmentEngine
from pgloop.pathways import get_pathway, list_pathways
from pgloop.pathways.vpms.hap_hydrothermal import HAPHydrothermalVPM


def test_pg_hap_registered_as_eighth_pathway():
    codes = list_pathways()
    assert len(codes) == 8
    assert "PG-HAP" in codes
    pw = get_pathway("PG-HAP", parameter_source="default")
    assert pw.code == "PG-HAP"
    assert pw.trl == 5


def test_pg_hap_vpm_structure_activity_decoupling():
    vpm = HAPHydrothermalVPM()
    rep_120 = vpm.validate({"temperature_c": 120.0, "initial_ph": 11.0, "drying_temp_c": 45.0})
    rep_160 = vpm.validate({"temperature_c": 160.0, "initial_ph": 11.0, "drying_temp_c": 45.0})
    rep_dehydrated = vpm.validate({"temperature_c": 160.0, "initial_ph": 11.0, "drying_temp_c": 120.0})

    assert rep_120.is_valid
    assert rep_160.is_valid
    # SO2 capacity peaks at 120 C while CO2 BP peaks at 160 C
    assert rep_120.metrics["estimated_so2_sp_mmol_g"] > rep_160.metrics["estimated_so2_sp_mmol_g"]
    assert rep_160.metrics["estimated_co2_bp_mmol_g"] > rep_120.metrics["estimated_co2_bp_mmol_g"]
    # Dehydrating 2D lattice water at 120 C degrades conversion sharply
    assert rep_dehydrated.metrics["estimated_conversion"] < rep_160.metrics["estimated_conversion"]


def test_pg_hap_lca_and_tea_assessment():
    engine = IntegratedAssessmentEngine(country="China", parameter_source="default")
    res = engine.assess("PG-HAP", functional_unit_kg=1000.0)

    assert res["pathway_code"] == "PG-HAP"
    gwp = res["lca"]["impacts"]["climate_change"]
    # Net negative GWP under ISO 14044 system expansion (HAP + (NH4)2SO4 credits)
    assert gwp < -500.0
    # Positive TEA profitability under conservative $2.50/kg industrial sorbent price
    assert res["tea"]["revenue"] > res["tea"]["opex_total"]
    assert res["tea"]["npv"] > 0.0


def test_all_eight_pathways_rank_successfully():
    engine = IntegratedAssessmentEngine(country="China", parameter_source="default")
    rankings = engine.rank_all_pathways(functional_unit_kg=1000.0)
    assert len(rankings) == 8
    names = {r.pathway_name for r in rankings}
    assert "HAP Hydrothermal Upcycling" in names
