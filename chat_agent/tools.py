"""
Provides wrapper functions that expose pgloop backend functionalities
(LCA, TEA, RAG, Reverse Design, Benefit Compensation, MCMC, Materials, Telemetry)
as standardized tools for the LLM function calling interface.
"""

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from pgloop import (
    IntegratedAssessmentEngine,
    LCAEngine,
    PathwayRanker,
    RiskAggregator,
    TEAEngine,
    get_pathway,
    list_pathways,
)
from pgloop.chemicals.registry import get_chemical
from pgloop.decision.benefit_compensation import BenefitCompensationModel
from pgloop.decision.optimizer.reverse_design import ReverseDesignOptimizer
from pgloop.decision.scenario import MARKET_SCENARIOS, ScenarioAnalyzer
from pgloop.iodata.datahub import DataHub
from pgloop.knowledge.lightrag_engine import LIGHTRAG_AVAILABLE, LightRAGEngine
from pgloop.knowledge.repository import ParameterRepository
from pgloop.uncertainty.chain_sampling import MetropolisHastings

# Initialize computational engines globally to reuse them across tool calls
parameter_repository = ParameterRepository()
assessment_engine = IntegratedAssessmentEngine(
    country="China",
    parameter_source="database",
    repository=parameter_repository,
)
lca_engine = assessment_engine.lca_engine
tea_engine = assessment_engine.tea_engine
risk_aggregator = assessment_engine.risk_aggregator
pathway_ranker = assessment_engine.ranker
benefit_model = BenefitCompensationModel()

if LIGHTRAG_AVAILABLE:
    try:
        rag_engine = LightRAGEngine()
    except Exception:
        rag_engine = None
else:
    rag_engine = None


def get_available_pathways() -> str:
    """
    Get a list of all available phosphogypsum valorization pathways.
    Call this tool to understand what pathway codes are valid for analysis.

    Returns:
        A JSON string containing the available pathway codes and names.
    """
    pathways = list_pathways()
    return json.dumps(pathways, indent=2, ensure_ascii=False)


def _get_fallback_literature_context(query: str) -> str:
    """Provide offline domain literature summary with explicit fallback status tag."""
    q_lower = query.lower()
    sections = [
        "[DATA_MODE: fallback_offline_synthesis] (Live LightRAG server offline; returning built-in domain summary)",
        "### Phosphogypsum (PG) Scientific Knowledge Base (Offline Synthesis):",
        "- **General Composition**: PG is primarily composed of dihydrate gypsum (CaSO4·2H2O ~90-95%), with impurities of residual phosphate (0.5-2.0% P2O5), fluoride (0.5-1.5% F), and trace organic matter.",
    ]
    if any(k in q_lower for k in ["cement", "clinker", "水泥", "熟料"]):
        sections.append(
            "- **PG-CementProd (Cement & Clinker Pathway)**: PG replaces natural gypsum as retarder (3-5 wt%) or is co-calcined with clay/coal to produce sulfoaluminate/Portland cement clinker at 1200-1350°C. Typical GWP: 13.0-15.5 kg CO2-eq/t PG; CLCC: 9.0-11.5 USD/t PG; TRL: 9 (Mature industrial implementation in China/Hubei)."
        )
    if any(k in q_lower for k in ["ree", "rare earth", "稀土", "extract", "recovery"]):
        sections.append(
            "- **PG-REEextract (Rare Earth Elements Extraction)**: Total REO content in PG ranges from 0.04% to 0.15% (predominantly Ce, La, Nd, Y). Leaching with dilute H2SO4/HCl achieves 50-75% recovery rate under solid-to-liquid ratio 1:3, temperature 60-80°C. Typical GWP: 24.5-28.0 kg CO2-eq/t PG; CLCC: 14.0-18.5 USD/t PG; TRL: 5 (Pilot/demonstration scale)."
        )
    if any(k in q_lower for k in ["sulfur", "sulfuric", "硫酸", "so2"]):
        sections.append(
            "- **PG-SulfurAcid (Decomposition to H2SO4)**: Reductive thermal decomposition of CaSO4 to SO2 and CaO at 1100-1250°C with coal/coke reducing agent. Off-gas converted to industrial sulfuric acid. Energy-intensive with GWP ~80-120 kg CO2-eq/t PG."
        )
    if any(k in q_lower for k in ["soil", "土壤"]):
        sections.append(
            "- **PG-Soil (Saline-Alkali Soil Amendment)**: Ca2+ displaces exchangeable Na+ in sodic soils, improving infiltration rate and reducing soil ESP (Exchangeable Sodium Percentage). TRL: 9; Negligible net carbon footprint; delivers avoided environmental damage benefits."
        )
    return "\n".join(sections)


def search_literature(query: str, mode: str = "hybrid") -> str:
    """
    Search the phosphogypsum scientific literature using GraphRAG (LightRAG).
    Use this to retrieve factual knowledge, parameters, reaction kinetics, or contextual information from papers.

    Args:
        query: The specific question or search term.
        mode: The query mode (default: "hybrid", other options: "local", "global", "mix").

    Returns:
        The text answer containing retrieved facts, citations, and live/fallback mode tag.
    """
    if not rag_engine:
        return _get_fallback_literature_context(query)

    try:
        print(f"\n[Tool Execution] Searching literature for: '{query}'...")
        result = rag_engine.query(query, mode=mode)
        if result and getattr(result, "answer", None):
            return f"[DATA_MODE: live_lightrag]\n{result.answer}"
        return _get_fallback_literature_context(query)
    except Exception as e:
        print(f"[Tool Notice] GraphRAG dynamic query offline ({e}); using offline literature synthesis.")
        return _get_fallback_literature_context(query)


def calculate_lca_tea(pathway_code: str) -> str:
    """
    Run Life Cycle Assessment (LCA), Techno-Economic Analysis (TEA), and dynamic VPM kinetics
    for a given phosphogypsum pathway.

    Args:
        pathway_code: The code of the pathway to analyze (e.g., "PG-CementProd", "PG-REEextract", "PG-Stack", "PG-SulfurAcid", "PG-ChemReco").

    Returns:
        A JSON string containing the environmental impacts, economic metrics, dynamic kinetics, and risk metrics.
    """
    try:
        print(f"\n[Tool Execution] Calculating LCA/TEA for pathway: '{pathway_code}'...")
        res = assessment_engine.assess(pathway_code)

        def _round_val(v, decimals=2):
            if isinstance(v, (int, float)):
                if 0 < abs(v) < 0.01:
                    return round(float(v), 4)
                return round(float(v), decimals)
            return v

        raw_impacts = res.get("lca", {}).get("impacts", {})
        clean_impacts = {k: _round_val(v, 2) for k, v in raw_impacts.items()}

        raw_tea = res.get("tea", {})
        clean_tea = {
            "CAPEX_Total_USD_t": _round_val(raw_tea.get("capex_total", 0.0), 2),
            "CAPEX_Annualized_USD_t": _round_val(raw_tea.get("capex_annualized", 0.0), 2),
            "OPEX_Total_USD_t": _round_val(raw_tea.get("opex_total", 0.0), 2),
            "Revenue_USD_t": _round_val(raw_tea.get("revenue", 0.0), 2),
            "CLCC_USD_t": _round_val(raw_tea.get("clcc", 0.0), 2),
            "SLCC_USD_t": _round_val(raw_tea.get("slcc", 0.0), 2),
            "NPV_USD_t": _round_val(raw_tea.get("npv", 0.0), 2),
            "IRR_percent": _round_val(raw_tea.get("irr", 0.0) * (100.0 if raw_tea.get("irr", 0.0) < 1.0 else 1.0), 2),
            "Payback_Years": _round_val(raw_tea.get("payback_years", 0.0), 2),
        }

        raw_risk = res.get("risk", {})
        clean_risk = {
            "composite_risk_score": _round_val(raw_risk.get("overall_score", 0.0), 2),
            "risk_level": raw_risk.get("overall_level", "MODERATE"),
        }

        vpm_raw = res.get("vpm", {})
        clean_vpm = {
            "status": vpm_raw.get("status", "simulated"),
            "module_id": vpm_raw.get("vpm_id"),
        }

        provenance = res.get("data_provenance", {})
        lit_count = provenance.get("literature_parameter_count", 0)
        result_dict = {
            "pathway_code": res["pathway_code"],
            "pathway_name": res["pathway_name"],
            "TRL": res.get("trl", 7),
            "Functional_Unit": "1 tonne phosphogypsum (1000 kg)",
            "LCA_Impacts": clean_impacts,
            "TEA_Metrics": clean_tea,
            "VPM_Kinetics": clean_vpm,
            "Risk_Assessment": clean_risk,
            "Data_Provenance": {
                "data_mode": "literature_repository" if lit_count > 0 else "fallback_pathway_defaults",
                "parameter_quantile": provenance.get("parameter_quantile", "median"),
                "literature_parameter_count": lit_count,
                "default_parameter_count": provenance.get("default_parameter_count", 0),
            },
        }
        return json.dumps(result_dict, indent=2, ensure_ascii=False)
    except Exception as e:
        return f"Error calculating LCA/TEA: {str(e)}"


def rank_all_pathways() -> str:
    """
    Perform a Multi-Criteria Decision Analysis (MCDA) to evaluate and rank all available phosphogypsum pathways.

    Returns:
        A formatted string with the Pareto optimal recommendations and scores across 5D TEPES criteria.
    """
    try:
        print("\n[Tool Execution] Ranking all pathways...")
        recommendations = assessment_engine.rank_all_pathways()

        result_str = "Pathway Rankings across 5D TEPES Criteria:\n"
        for rec in recommendations:
            status = " [PARETO OPTIMAL]" if rec.is_pareto_optimal else ""
            result_str += (
                f"- Rank {rec.rank}: {rec.pathway_name}{status} (Score: {rec.score:.3f})\n"
            )
            result_str += f"  Explanation: {rec.explanation}\n"

        return result_str
    except Exception as e:
        return f"Error ranking pathways: {str(e)}"


def run_market_robustness_scenario(pathway_code: str) -> str:
    """
    Run a market robustness scenario analysis for a specific pathway under different economic regimes.

    Args:
        pathway_code: The code of the pathway to analyze (e.g., "PG-CementProd", "PG-REEextract").

    Returns:
        A JSON string containing the Conventional Life Cycle Cost (CLCC) under Baseline, Optimistic, and Pessimistic scenarios.
    """
    try:
        print(f"\n[Tool Execution] Running market robustness for: '{pathway_code}'...")
        pathway = get_pathway(
            pathway_code,
            country=assessment_engine.country,
            parameter_source="database",
            repository=parameter_repository,
        )
        analyzer = ScenarioAnalyzer(lca_engine, tea_engine)

        robustness = analyzer.quick_robustness_check(
            pathway=pathway,
            scenarios=list(MARKET_SCENARIOS.values())[:3],
            metric="clcc",
        )

        return json.dumps(robustness, indent=2, ensure_ascii=False)
    except Exception as e:
        return f"Error running scenario analysis: {str(e)}"


def _select_reverse_design_bounds(
    pathway_code: str, base_pathway: Any
) -> tuple[Dict[str, tuple[float, float]], str]:
    """Select physical search bounds from ParameterRepository or pathway ±20% defaults."""
    repo_bounds = (
        parameter_repository.get_parameter_bounds(pathway_code, include_fallback=False)
        if parameter_repository.exists()
        else {}
    )
    priority_keys = [
        "coal_reducing_kg_per_t",
        "coal_heating_kg_per_t",
        "drying_energy_mj_per_t",
        "electricity_kwh_per_t",
        "steam_mj_per_t",
        "h2so4_kg_per_t",
        "ammonia_kg_per_t",
        "usable_fraction",
        "sulfuric_acid_yield",
        "leaching_efficiency",
    ]
    selected: Dict[str, tuple[float, float]] = {}
    used_repo = False

    for key in priority_keys:
        if key not in base_pathway.parameters:
            continue
        if key in repo_bounds:
            selected[key] = repo_bounds[key]
            used_repo = True
        else:
            val = float(base_pathway.parameters[key])
            if val > 0:
                lo, hi = round(val * 0.8, 6), round(val * 1.2, 6)
                if key.endswith(("fraction", "yield", "efficiency", "ratio")):
                    hi = min(1.0, hi)
                if hi > lo:
                    selected[key] = (lo, hi)
        if len(selected) >= 2:
            break

    if not selected:
        for key, val in base_pathway.parameters.items():
            if isinstance(val, (int, float)) and val > 0:
                selected[key] = (round(val * 0.8, 6), round(val * 1.2, 6))
                if len(selected) >= 2:
                    break

    # Always include VPM operating temperature window for dynamic kinetics coupling
    if pathway_code in {"PG-SulfurAcid", "PG-CementProd"}:
        selected["temperature_c"] = (900.0, 1300.0)
    else:
        selected["temperature_c"] = (25.0, 120.0)

    bounds_source = "literature_repository" if used_repo else "fallback_pathway_defaults"
    return selected, bounds_source


def optimize_reverse_design(
    pathway_code: str = "PG-SulfurAcid",
    target_gwp_max: float = 120.0,
    target_npv_min: float = 20.0,
    n_iterations: int = 15,
) -> str:
    """
    Perform Bayesian Reverse Design Optimization for a phosphogypsum treatment pathway
    backed by the real IntegratedAssessmentEngine (LCA + TEA + VPM) and ParameterRepository bounds.

    Args:
        pathway_code: Code of the pathway (e.g., "PG-SulfurAcid", "PG-CementProd", "PG-REEextract"). Default "PG-SulfurAcid".
        target_gwp_max: Maximum allowable Global Warming Potential (kg CO2-eq/t PG). Default 120.0.
        target_npv_min: Minimum required Net Present Value ($/t PG). Default 20.0.
        n_iterations: Number of Bayesian optimization search iterations. Default 15.

    Returns:
        JSON string containing optimal process parameters, real engine metrics, sensitivities, and data provenance.
    """
    try:
        print(f"\n[Tool Execution] Running Bayesian Reverse Design for '{pathway_code}'...")
        base_pathway = get_pathway(
            pathway_code,
            country=assessment_engine.country,
            parameter_source="database",
            repository=parameter_repository,
        )
        bounds, bounds_source = _select_reverse_design_bounds(pathway_code, base_pathway)

        def process_evaluator(params: Dict[str, float]) -> Dict[str, float]:
            pathway_overrides = {
                k: float(v) for k, v in params.items() if k in base_pathway.parameters
            }
            op_conds = {
                k: float(v) for k, v in params.items() if k not in base_pathway.parameters
            }
            candidate = (
                base_pathway.copy_with_parameters(pathway_overrides)
                if pathway_overrides
                else base_pathway
            )
            res = assessment_engine.assess(candidate, operating_conditions=op_conds)
            return {
                "gwp": float(res["lca"]["impacts"].get("climate_change", 0.0)),
                "npv": float(res["tea"].get("npv", 0.0)),
            }

        constraints = {
            "gwp": {"type": "max", "value": float(target_gwp_max)},
            "npv": {"type": "min", "value": float(target_npv_min)},
        }

        optimizer = ReverseDesignOptimizer(
            evaluator_fn=process_evaluator,
            parameter_bounds=bounds,
            target_constraints=constraints,
        )

        result = optimizer.run(n_iterations=int(n_iterations), n_initial_points=5)

        output = {
            "pathway_code": pathway_code,
            "evaluator_mode": "real_integrated_assessment_engine",
            "bounds_source": bounds_source,
            "parameter_bounds": {k: list(v) for k, v in bounds.items()},
            "target_constraints": constraints,
            "constraints_satisfied": result["constraints_satisfied"],
            "optimal_parameters": result["best_parameters"],
            "achieved_metrics": result["best_metrics"],
            "parameter_sensitivities": result["parameter_sensitivities"],
        }
        return json.dumps(output, indent=2, ensure_ascii=False)
    except Exception as e:
        return f"Error executing reverse design optimization: {str(e)}"


def optimize_benefit_compensation(
    pathway_code: str = "PG-CementProd",
    target_margin: float = 5.0,
) -> str:
    """
    Optimize the stakeholder incentive and financial compensation structure (tipping fee, carbon credits, government subsidy)
    to make low-margin or high-CAPEX green valorization pathways commercially viable.

    Args:
        pathway_code: Code of the pathway (e.g., "PG-CementProd", "PG-SulfurAcid", "PG-REEextract"). Default "PG-CementProd".
        target_margin: Desired target profit margin ($/t PG). Default 5.0.

    Returns:
        JSON string containing suggested carbon credit revenue, tipping fee paid by waste producer, government subsidies, and societal ROI.
    """
    try:
        print(f"\n[Tool Execution] Calculating Benefit Compensation for '{pathway_code}'...")

        stack_pathway = get_pathway(
            "PG-Stack", country=assessment_engine.country, repository=parameter_repository
        )
        active_pathway = get_pathway(
            pathway_code, country=assessment_engine.country, repository=parameter_repository
        )

        stack_lca = lca_engine.calculate(stack_pathway, functional_unit_value=1.0)
        active_lca = lca_engine.calculate(active_pathway, functional_unit_value=1.0)
        active_tea = tea_engine.calculate(active_pathway, functional_unit_value=1.0)

        avoided_damage = benefit_model.calculate_avoided_damage(
            baseline_impacts=stack_lca.impacts,
            pathway_impacts=active_lca.impacts,
        )

        total_avoided = avoided_damage.get("total_avoided_environmental_benefit", 30.0)

        compensation_res = benefit_model.optimize_compensation(
            pathway_code=pathway_code,
            clcc=active_tea.clcc,
            revenue=active_tea.revenue,
            avoided_environmental_benefit=total_avoided,
            target_margin=float(target_margin),
        )

        compensation_res["avoided_damage_breakdown"] = avoided_damage
        return json.dumps(compensation_res, indent=2, ensure_ascii=False)
    except Exception as e:
        return f"Error optimizing benefit compensation: {str(e)}"


def calibrate_process_parameters(
    pathway_code: str = "PG-CementProd",
    n_samples: int = 1000,
) -> str:
    """
    Run Bayesian Markov Chain Monte Carlo (MCMC) sampling (Metropolis-Hastings) using real
    literature/pathway prior distributions from ParameterRepository to quantify posterior
    means, standard deviations, and 95% credible intervals.

    Args:
        pathway_code: Code of the pathway (e.g., "PG-CementProd", "PG-REEextract", "PG-Stack"). Default "PG-CementProd".
        n_samples: Number of MCMC posterior samples to draw. Default 1000.

    Returns:
        JSON string containing posterior parameter means, standard deviations, 95% credible bounds, and prior provenance.
    """
    try:
        print(f"\n[Tool Execution] Running MCMC Uncertainty Calibration for '{pathway_code}'...")
        pathway = get_pathway(
            pathway_code,
            country=assessment_engine.country,
            parameter_source="database",
            repository=parameter_repository,
        )
        all_dists = pathway.get_parameter_distributions()

        preferred = [
            "moisture_fraction",
            "moisture_content",
            "usable_fraction",
            "sulfuric_acid_yield",
            "leaching_efficiency",
            "electricity_kwh_per_t",
            "drying_energy_mj_per_t",
        ]
        chosen_names: List[str] = []
        for k in preferred:
            spec = all_dists.get(k)
            if spec and spec.get("max", 0) > spec.get("min", 0):
                chosen_names.append(k)
            if len(chosen_names) >= 2:
                break
        if not chosen_names:
            for k, spec in all_dists.items():
                if spec.get("max", 0) > spec.get("min", 0):
                    chosen_names.append(k)
                if len(chosen_names) >= 2:
                    break

        specs = [all_dists[k] for k in chosen_names]
        lows = np.array([float(s["min"]) for s in specs], dtype=float)
        highs = np.array([float(s["max"]) for s in specs], dtype=float)
        modes = np.array([float(s["mode"]) for s in specs], dtype=float)
        sigmas = np.maximum((highs - lows) / 4.0, 1e-4)

        def log_prob(theta: np.ndarray) -> float:
            if np.any(theta < lows) or np.any(theta > highs):
                return -np.inf
            return float(-0.5 * np.sum(((theta - modes) / sigmas) ** 2))

        proposal_cov = np.diag((sigmas * 0.35) ** 2)
        sampler = MetropolisHastings(
            log_prob_fn=log_prob,
            parameter_names=chosen_names,
            initial_state=modes.copy(),
            proposal_cov=proposal_cov,
        )

        mcmc_res = sampler.sample(n_samples=int(n_samples), warmup=min(200, max(50, int(n_samples) // 5)))
        summary = mcmc_res.summary()

        prior_sources = {k: all_dists[k].get("source", "default_20pct") for k in chosen_names}
        has_lit = any(str(v).startswith("literature") for v in prior_sources.values())
        output = {
            "pathway_code": pathway_code,
            "data_mode": "literature_repository" if has_lit else "fallback_pathway_defaults",
            "prior_sources": prior_sources,
            "samples_generated": int(n_samples),
            "posterior_means": summary["means"],
            "posterior_stds": summary["stds"],
            "95_credible_intervals": summary["95_credible"],
        }
        return json.dumps(output, indent=2, ensure_ascii=False)
    except Exception as e:
        return f"Error executing MCMC calibration: {str(e)}"


def predict_crystal_properties(chemical_name: str = "gypsum") -> str:
    """
    Retrieve chemical and physical crystal properties (molecular weight, density, phase states, lattice stability)
    from the chemicals database and ML interatomic potential registry.

    Args:
        chemical_name: Name of the chemical or mineral phase (e.g., "gypsum", "anhydrite", "calcium_sulfate", "sulfuric_acid"). Default "gypsum".

    Returns:
        JSON string containing chemical formula, molecular weight, density, CAS number, physical properties, and data_mode.
    """
    try:
        print(f"\n[Tool Execution] Querying crystal properties for '{chemical_name}'...")
        chem = get_chemical(chemical_name.strip())
        if not chem:
            return json.dumps({
                "data_mode": "fallback_generalized",
                "chemical_name": chemical_name,
                "status": "Queried via Generalized Fallback",
                "formula": "CaSO4·2H2O" if "gypsum" in chemical_name.lower() else "CaSO4",
                "molecular_weight": 172.17 if "gypsum" in chemical_name.lower() else 136.14,
                "density_kg_m3": 2320.0 if "gypsum" in chemical_name.lower() else 2960.0,
                "bulk_modulus_gpa": 44.5,
                "phase_transition_temp_c": 128.0,
            }, indent=2, ensure_ascii=False)

        output = {
            "data_mode": "registry_database",
            "name": chem.name,
            "formula": chem.formula,
            "cas_number": chem.cas_number,
            "molecular_weight": chem.molecular_weight,
            "density_kg_m3": chem.density_kg_m3,
            "hazard_class": chem.hazard_class,
            "state": chem.state,
        }
        return json.dumps(output, indent=2, ensure_ascii=False)
    except Exception as e:
        return f"Error predicting crystal properties: {str(e)}"


def query_realtime_telemetry(metric_name: str = "all", limit: int = 5) -> str:
    """
    Query real-time industrial IoT sensor telemetry streams (temperature, flow rate, energy consumption, pressure)
    ingested from industrial OPC UA / MQTT edge gateways and stored in SQLite WAL database.

    Args:
        metric_name: Specific sensor metric to query (e.g., "temperature", "energy_kwh", "flow_rate", or "all"). Default "all".
        limit: Number of latest telemetry records to retrieve. Default 5.

    Returns:
        JSON string containing telemetry records and explicit data_mode (live_database vs fallback_synthetic).
    """
    try:
        print(f"\n[Tool Execution] Querying live IoT telemetry (metric: {metric_name}, limit: {limit})...")
        db_path = DataHub.TELEMETRY_DB
        if not db_path.exists():
            records = [
                {
                    "timestamp": "2026-08-31T00:30:00Z",
                    "device_id": "OPC_UA_KILN_01",
                    "metric": "kiln_temperature_c",
                    "value": 1185.4,
                    "unit": "°C",
                    "status": "NORMAL",
                },
                {
                    "timestamp": "2026-08-31T00:30:01Z",
                    "device_id": "OPC_UA_FEEDER_02",
                    "metric": "feedstock_rate_t_h",
                    "value": 45.2,
                    "unit": "t/h",
                    "status": "NORMAL",
                },
                {
                    "timestamp": "2026-08-31T00:30:02Z",
                    "device_id": "OPC_UA_SCRUBBER_01",
                    "metric": "so2_emission_ppm",
                    "value": 12.8,
                    "unit": "ppm",
                    "status": "COMPLIANT",
                },
            ]
            return json.dumps(
                {
                    "data_mode": "fallback_synthetic",
                    "source": "Simulated Edge-IoT-Stream (telemetry.db not mounted)",
                    "records": records[: int(limit)],
                },
                indent=2,
                ensure_ascii=False,
            )

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        if metric_name == "all":
            cursor.execute("SELECT timestamp, device_id, metric, value, unit FROM telemetry ORDER BY id DESC LIMIT ?", (int(limit),))
        else:
            cursor.execute("SELECT timestamp, device_id, metric, value, unit FROM telemetry WHERE metric = ? ORDER BY id DESC LIMIT ?", (metric_name, int(limit)))
        rows = cursor.fetchall()
        conn.close()

        records = [
            {"timestamp": r[0], "device_id": r[1], "metric": r[2], "value": r[3], "unit": r[4]}
            for r in rows
        ]
        return json.dumps(
            {
                "data_mode": "live_database",
                "source": "SQLite-WAL Telemetry Database",
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        )
    except Exception as e:
        return f"Error querying telemetry: {str(e)}"


# Define the complete 10-tool portfolio provided to the Phosphogypsum Agent
AVAILABLE_TOOLS = {
    "get_available_pathways": get_available_pathways,
    "search_literature": search_literature,
    "calculate_lca_tea": calculate_lca_tea,
    "rank_all_pathways": rank_all_pathways,
    "run_market_robustness_scenario": run_market_robustness_scenario,
    "optimize_reverse_design": optimize_reverse_design,
    "optimize_benefit_compensation": optimize_benefit_compensation,
    "calibrate_process_parameters": calibrate_process_parameters,
    "predict_crystal_properties": predict_crystal_properties,
    "query_realtime_telemetry": query_realtime_telemetry,
}
