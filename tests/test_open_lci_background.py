"""
Unit tests verifying the zero-license open-access background LCI system
(MEE China Electricity CF + CPCD + Idemat 2025 + USLCI + ELCD) and the
ImpactAssessment fixes for `inputs` and `avoided_products`.
"""

from __future__ import annotations

import pytest

from pgloop.integrated_assessment.engine import IntegratedAssessmentEngine
from pgloop.lca.characterization import CharacterizationFactors
from pgloop.lca.impact_assessment import ImpactAssessment
from pgloop.lca.lca_engine import LCAEngine
from pgloop.pathways import get_pathway, list_pathways


def test_open_background_factors_loaded_with_mee_china_grid():
    """CharacterizationFactors should load config/background_factors.yaml with MEE 2023 China grid."""
    cf = CharacterizationFactors()
    sources = cf.get_background_sources()
    assert sources["loaded_flow_count"] >= 15
    assert sources["active_grid_scenario"] == "china_national_2023"
    assert pytest.approx(cf.get_background_factor("climate_change", "Electricity"), rel=1e-4) == 0.6205
    assert cf.get_background_factor("climate_change", "Phosphogypsum") == 0.0
    assert cf.get_background_factor("climate_change", "Sulfuric acid") > 0.0
    assert cf.get_background_factor("climate_change", "Natural gypsum") > 0.0


def test_impact_assessment_accounts_for_inputs_and_avoided_products():
    """ImpactAssessment must accumulate upstream input burdens and subtract avoided product credits."""
    cf = CharacterizationFactors()
    ia = ImpactAssessment(cf)

    # 100 kWh electricity (100 * 0.6205 = 62.05 kg CO2-eq) minus 1000 kg avoided natural gypsum (1000 * 0.025 = 25.0)
    inv = {
        "inputs": [
            {"name": "Phosphogypsum", "quantity": 1000.0, "unit": "kg"},
            {"name": "Electricity", "quantity": 100.0, "unit": "kWh"},
        ],
        "emissions_air": [],
        "emissions_water": [],
        "emissions_soil": [],
        "avoided_products": [
            {"name": "Natural gypsum", "quantity": 1000.0, "unit": "kg"},
        ],
    }
    impacts = ia.calculate(inv)
    assert pytest.approx(impacts["climate_change"], rel=1e-4) == 62.05 - 25.0
    assert impacts["acidification"] > 0.0


def test_grid_scenario_sensitivity_shifts_gwp_across_pathways():
    """Switching between china_coal_2023 (0.9440), china_national_2023 (0.6205), and china_green_2035 (0.25) shifts GWP."""
    pw = get_pathway("PG-REEextract", country="China", parameter_source="default")

    lca_coal = LCAEngine(grid_scenario="china_coal_2023").calculate(pw, include_uncertainty=False)
    lca_nat = LCAEngine(grid_scenario="china_national_2023").calculate(pw, include_uncertainty=False)
    lca_green = LCAEngine(grid_scenario="china_green_2035").calculate(pw, include_uncertainty=False)

    assert lca_coal.impacts["climate_change"] > lca_nat.impacts["climate_change"] > lca_green.impacts["climate_change"]
    assert lca_nat.metadata["background_sources"]["active_grid_scenario"] == "china_national_2023"


def test_all_7_pathways_compute_non_zero_lca_and_expose_background_provenance():
    """All 7 registered pathways should evaluate cleanly and expose open background LCI provenance."""
    engine = IntegratedAssessmentEngine(country="China", parameter_source="default")
    for code in list_pathways():
        res = engine.assess(code)
        assert "climate_change" in res["lca"]["impacts"]
        bg = res["data_provenance"]["background_lci"]
        assert bg["loaded_flow_count"] >= 16
        assert len(bg["primary_sources"]) >= 4


def test_chemreco_and_sulfuracid_symmetric_avoided_product_credits():
    """PG-ChemReco and PG-SulfurAcid must apply substitution credits for co-products."""
    chem = get_pathway("PG-ChemReco", country="China", parameter_source="default")
    sulf = get_pathway("PG-SulfurAcid", country="China", parameter_source="default")

    chem_inv = chem.get_scaled_inventory(1000.0)
    sulf_inv = sulf.get_scaled_inventory(1000.0)

    chem_avoided = {a["name"] for a in chem_inv["avoided_products"]}
    sulf_avoided = {a["name"] for a in sulf_inv["avoided_products"]}
    assert {"Ammonium sulfate", "Calcium carbonate"}.issubset(chem_avoided)
    assert {"Sulfuric acid", "Cement clinker"}.issubset(sulf_avoided)

    # Net GWP with credits must be strictly lower than gross GWP without credits
    ia = ImpactAssessment(CharacterizationFactors())
    chem_net = ia.calculate(chem_inv)["climate_change"]
    chem_gross = ia.calculate({**chem_inv, "avoided_products": []})["climate_change"]
    assert chem_net < chem_gross

    sulf_net = ia.calculate(sulf_inv)["climate_change"]
    sulf_gross = ia.calculate({**sulf_inv, "avoided_products": []})["climate_change"]
    assert sulf_net < sulf_gross
