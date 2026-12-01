#!/usr/bin/env python3
"""
Reproduce the 8-Pathway Same-Basis LCA-TEA-MCDA Comparison Table
(including the 8th pathway PG-HAP and HAP price sensitivity analysis).

Usage:
    python scripts/benchmark_8_pathways.py
    python scripts/benchmark_8_pathways.py --parameter-source database --grid-scenario china_green_2035
    python scripts/benchmark_8_pathways.py --output-csv reports/benchmark_8_pathways.csv --output-md reports/benchmark_8_pathways.md
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List

from pgloop.integrated_assessment.engine import IntegratedAssessmentEngine
from pgloop.pathways import list_pathways


def run_benchmark(
    country: str = "China",
    parameter_source: str = "default",
    parameter_quantile: str = "median",
    grid_scenario: str = "china_national_2023",
    functional_unit_kg: float = 1000.0,
) -> List[Dict[str, Any]]:
    """Run integrated LCA-TEA-Risk-MCDA assessment for all registered pathways."""
    engine = IntegratedAssessmentEngine(
        country=country,
        parameter_source=parameter_source,
        parameter_quantile=parameter_quantile,
    )
    engine.lca_engine.set_grid_scenario(grid_scenario)

    assessments = [
        engine.assess(code, functional_unit_kg=functional_unit_kg) for code in list_pathways()
    ]
    rankings = engine.rank_all_pathways(functional_unit_kg=functional_unit_kg)
    rank_map = {rec.pathway_name: (rec.rank, rec.score) for rec in rankings}

    rows: List[Dict[str, Any]] = []
    for res in assessments:
        rank, score = rank_map.get(res["pathway_name"], (-1, 0.0))
        imp = res["lca"]["impacts"]
        tea = res["tea"]
        rows.append(
            {
                "rank": rank,
                "code": res["pathway_code"],
                "name": res["pathway_name"],
                "trl": res["trl"],
                "gwp_kg_co2e_per_t": round(float(imp.get("climate_change", 0.0)), 2),
                "ap_mol_h_per_t": round(float(imp.get("acidification", 0.0)), 3),
                "opex_usd_per_t": round(float(tea["opex_total"]), 2),
                "revenue_usd_per_t": round(float(tea["revenue"]), 2),
                "clcc_usd_per_t": round(float(tea["clcc"]), 2),
                "npv_musd": round(float(tea["npv"]) / 1e6, 2),
                "irr_pct": round(float(tea["irr"]) * 100.0, 1),
                "payback_years": round(float(tea["payback_years"]), 1),
                "topsis_score": round(float(score), 3),
            }
        )

    rows.sort(key=lambda r: (r["rank"] if r["rank"] > 0 else 999, -r["topsis_score"]))
    return rows


def run_hap_price_sensitivity(
    prices: List[float],
    country: str = "China",
    grid_scenario: str = "china_national_2023",
    functional_unit_kg: float = 1000.0,
) -> List[Dict[str, Any]]:
    """Evaluate PG-HAP economic metrics across a range of HAP selling prices (USD/kg)."""
    engine = IntegratedAssessmentEngine(country=country, parameter_source="default")
    engine.lca_engine.set_grid_scenario(grid_scenario)

    sens_rows: List[Dict[str, Any]] = []
    for price in prices:
        res = engine.assess(
            "PG-HAP",
            functional_unit_kg=functional_unit_kg,
            parameter_source={"hap_market_price_usd_kg": price},
        )
        tea = res["tea"]
        sens_rows.append(
            {
                "hap_price_usd_kg": round(price, 2),
                "opex_usd_per_t": round(float(tea["opex_total"]), 2),
                "revenue_usd_per_t": round(float(tea["revenue"]), 2),
                "clcc_usd_per_t": round(float(tea["clcc"]), 2),
                "npv_musd": round(float(tea["npv"]) / 1e6, 2),
                "irr_pct": round(float(tea["irr"]) * 100.0, 1),
                "payback_years": round(float(tea["payback_years"]), 1),
            }
        )
    return sens_rows


def format_markdown(
    rows: List[Dict[str, Any]],
    sens_rows: List[Dict[str, Any]],
    country: str,
    parameter_source: str,
    grid_scenario: str,
) -> str:
    """Render benchmark and sensitivity tables as Markdown."""
    lines = [
        f"# 8-Pathway LCA-TEA-MCDA Comparison ({country}, `{grid_scenario}`, `parameter_source={parameter_source}`)",
        "",
        "| Rank | Pathway Code | TRL | Net GWP (kg CO2-eq/t) | Net AP (mol H+-eq/t) | OPEX ($/t) | Revenue ($/t) | CLCC ($/t) | NPV ($M) | Payback (yr) | TOPSIS Score |",
        "| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['rank']} | `{r['code']}` | {r['trl']} | {r['gwp_kg_co2e_per_t']:.2f} | "
            f"{r['ap_mol_h_per_t']:.3f} | {r['opex_usd_per_t']:.2f} | {r['revenue_usd_per_t']:.2f} | "
            f"{r['clcc_usd_per_t']:.2f} | {r['npv_musd']:+.2f} | {r['payback_years']:.1f} | {r['topsis_score']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## PG-HAP Selling Price Sensitivity (Basis: 1 t PG)",
            "",
            "| HAP Price ($/kg) | OPEX ($/t) | Revenue ($/t) | CLCC ($/t) | NPV ($M) | IRR (%) | Payback (yr) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in sens_rows:
        lines.append(
            f"| ${s['hap_price_usd_kg']:.2f} | {s['opex_usd_per_t']:.2f} | {s['revenue_usd_per_t']:.2f} | "
            f"{s['clcc_usd_per_t']:.2f} | {s['npv_musd']:+.2f} | {s['irr_pct']:.1f}% | {s['payback_years']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_csv(rows: List[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the 8-pathway same-basis LCA-TEA-MCDA comparison table."
    )
    parser.add_argument("--country", default="China", help="Country context (default: China)")
    parser.add_argument(
        "--parameter-source",
        default="default",
        choices=["default", "database"],
        help="Foreground parameter source (default: default)",
    )
    parser.add_argument(
        "--quantile",
        default="median",
        choices=["median", "p50", "mean", "p10", "p90"],
        help="Quantile when --parameter-source=database (default: median)",
    )
    parser.add_argument(
        "--grid-scenario",
        default="china_national_2023",
        choices=["china_national_2023", "china_coal_2023", "china_green_2035"],
        help="Background electricity grid scenario (default: china_national_2023)",
    )
    parser.add_argument(
        "--hap-prices",
        default="0.50,1.00,2.50,5.00",
        help="Comma-separated HAP selling prices in USD/kg for sensitivity check",
    )
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional CSV output path")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional Markdown output path")
    args = parser.parse_args()

    prices = [float(x.strip()) for x in args.hap_prices.split(",") if x.strip()]
    rows = run_benchmark(
        country=args.country,
        parameter_source=args.parameter_source,
        parameter_quantile=args.quantile,
        grid_scenario=args.grid_scenario,
    )
    sens_rows = run_hap_price_sensitivity(
        prices=prices,
        country=args.country,
        grid_scenario=args.grid_scenario,
    )

    md = format_markdown(
        rows,
        sens_rows,
        country=args.country,
        parameter_source=args.parameter_source,
        grid_scenario=args.grid_scenario,
    )
    print(md)

    if args.output_csv:
        write_csv(rows, args.output_csv)
        print(f"Saved CSV benchmark to {args.output_csv}")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")
        print(f"Saved Markdown report to {args.output_md}")


if __name__ == "__main__":
    main()
