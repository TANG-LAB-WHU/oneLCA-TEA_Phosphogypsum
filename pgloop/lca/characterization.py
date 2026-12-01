"""
Characterization Factors Module

Contains characterization factors for LCIA calculations.
Based on ILCD recommendations and open-source data.
"""

import json
from pathlib import Path
from typing import Dict, Optional


class CharacterizationFactors:
    """
    Characterization factors for Life Cycle Impact Assessment.

    Categories (ILCD recommended):
    - climate_change: kg CO2-eq (IPCC GWP100)
    - acidification: mol H+-eq
    - eutrophication_fresh: kg P-eq
    - eutrophication_marine: kg N-eq
    - human_toxicity_cancer: CTUh
    - human_toxicity_noncancer: CTUh
    - ecotoxicity_freshwater: CTUe
    - ionizing_radiation: kBq U-235 eq
    - particulate_matter: disease incidence
    - resource_depletion: kg Sb-eq
    """

    CATEGORIES = [
        "climate_change",
        "acidification",
        "eutrophication_fresh",
        "eutrophication_marine",
        "human_toxicity_cancer",
        "human_toxicity_noncancer",
        "ecotoxicity_freshwater",
        "ionizing_radiation",
        "particulate_matter",
        "resource_depletion",
    ]

    UNITS = {
        "climate_change": "kg CO2-eq",
        "acidification": "mol H+-eq",
        "eutrophication_fresh": "kg P-eq",
        "eutrophication_marine": "kg N-eq",
        "human_toxicity_cancer": "CTUh",
        "human_toxicity_noncancer": "CTUh",
        "ecotoxicity_freshwater": "CTUe",
        "ionizing_radiation": "kBq U-235 eq",
        "particulate_matter": "disease incidence",
        "resource_depletion": "kg Sb-eq",
    }

    # Default characterization factors (subset of common substances)
    # Units are per kg emission unless otherwise noted
    DEFAULT_FACTORS = {
        "climate_change": {
            # GWP100 (kg CO2-eq / kg)
            "co2": 1.0,
            "carbon dioxide": 1.0,
            "ch4": 28.0,
            "methane": 28.0,
            "n2o": 265.0,
            "nitrous oxide": 265.0,
            "sf6": 23500.0,
            "hfc-134a": 1300.0,
            # Biogenic CO2 (often counted as neutral)
            "co2_biogenic": 0.0,
        },
        "acidification": {
            # mol H+-eq / kg
            "so2": 31.2,
            "sulfur dioxide": 31.2,
            "nox": 21.7,
            "nitrogen oxides": 21.7,
            "no2": 21.7,
            "nh3": 58.8,
            "ammonia": 58.8,
            "hcl": 27.4,
            "hf": 50.0,
            "hydrogen fluoride": 50.0,
        },
        "eutrophication_fresh": {
            # kg P-eq / kg
            "p": 1.0,
            "phosphorus": 1.0,
            "phosphate": 0.326,
            "po4": 0.326,
            "p2o5": 0.436,
        },
        "eutrophication_marine": {
            # kg N-eq / kg
            "n": 1.0,
            "nitrogen": 1.0,
            "no3": 0.226,
            "nitrate": 0.226,
            "nh4": 0.778,
            "ammonium": 0.778,
            "nh3": 0.823,
        },
        "human_toxicity_cancer": {
            # CTUh / kg (comparative toxic units)
            "arsenic": 1.4e-4,
            "as": 1.4e-4,
            "cadmium": 1.1e-4,
            "cd": 1.1e-4,
            "chromium vi": 1.3e-3,
            "lead": 5.4e-7,
            "pb": 5.4e-7,
            "mercury": 3.4e-5,
            "hg": 3.4e-5,
            "nickel": 1.7e-5,
            "ni": 1.7e-5,
            "benzene": 2.8e-6,
            "formaldehyde": 1.3e-5,
            "dioxins": 5.3e-2,
        },
        "human_toxicity_noncancer": {
            # CTUh / kg
            "arsenic": 3.9e-4,
            "as": 3.9e-4,
            "cadmium": 1.8e-5,
            "cd": 1.8e-5,
            "lead": 8.6e-6,
            "pb": 8.6e-6,
            "mercury": 4.2e-4,
            "hg": 4.2e-4,
            "zinc": 1.3e-7,
            "zn": 1.3e-7,
            "fluoride": 2.5e-6,
            "f": 2.5e-6,
            "pm2.5": 6.3e-4,
            "particulate matter": 6.3e-4,
        },
        "ecotoxicity_freshwater": {
            # CTUe / kg
            "copper": 4.8e3,
            "cu": 4.8e3,
            "zinc": 9.2e2,
            "zn": 9.2e2,
            "nickel": 3.3e3,
            "ni": 3.3e3,
            "cadmium": 3.1e4,
            "cd": 3.1e4,
            "lead": 1.3e3,
            "pb": 1.3e3,
            "mercury": 8.1e4,
            "hg": 8.1e4,
            "arsenic": 1.2e4,
            "as": 1.2e4,
        },
        "ionizing_radiation": {
            # kBq U-235 eq / Bq
            "ra-226": 5.0e-3,
            "ra226": 5.0e-3,
            "radium-226": 5.0e-3,
            "rn-222": 5.9e-6,
            "rn222": 5.9e-6,
            "radon-222": 5.9e-6,
            "u-238": 1.2e-3,
            "uranium-238": 1.2e-3,
            "th-232": 1.5e-3,
            "thorium-232": 1.5e-3,
            "po-210": 4.3e-3,
            "polonium-210": 4.3e-3,
        },
        "particulate_matter": {
            # disease incidence / kg
            "pm2.5": 6.3e-4,
            "pm10": 2.5e-4,
            "dust": 2.5e-4,
            "so2": 5.4e-5,
            "nox": 2.3e-5,
            "nh3": 3.5e-5,
        },
        "resource_depletion": {
            # kg Sb-eq / kg
            "phosphate rock": 8.4e-5,
            "gypsum": 1.0e-6,
            "limestone": 1.0e-7,
            "iron ore": 5.0e-8,
            "copper ore": 1.4e-3,
            "zinc ore": 9.0e-4,
        },
    }

    # Normalization factors (per person per year)
    NORMALIZATION_FACTORS = {
        "EU27": {
            "climate_change": 8100,  # kg CO2-eq
            "acidification": 47.3,  # mol H+-eq
            "eutrophication_fresh": 1.61,  # kg P-eq
            "eutrophication_marine": 21.1,  # kg N-eq
            "human_toxicity_cancer": 3.4e-5,  # CTUh
            "human_toxicity_noncancer": 5.4e-4,  # CTUh
            "ecotoxicity_freshwater": 9260,  # CTUe
            "ionizing_radiation": 1030,  # kBq U-235 eq
            "particulate_matter": 5.8e-4,  # disease incidence
            "resource_depletion": 0.037,  # kg Sb-eq
        },
        "World": {
            "climate_change": 6500,
            "acidification": 38.0,
            "eutrophication_fresh": 1.3,
            "eutrophication_marine": 17.0,
            "human_toxicity_cancer": 2.8e-5,
            "human_toxicity_noncancer": 4.4e-4,
            "ecotoxicity_freshwater": 7500,
            "ionizing_radiation": 850,
            "particulate_matter": 4.7e-4,
            "resource_depletion": 0.030,
        },
    }

    def __init__(
        self,
        config_path: Optional[Path] = None,
        grid_scenario: Optional[str] = None,
    ):
        """
        Initialize characterization factors and open-access background LCI factors.

        Args:
            config_path: Path to configuration directory (defaults to project config/)
            grid_scenario: Optional electricity grid scenario (e.g. 'china_national_2023',
                'china_coal_2023', 'china_green_2035')
        """
        self.factors = {k: dict(v) for k, v in self.DEFAULT_FACTORS.items()}
        self.normalization = {k: dict(v) for k, v in self.NORMALIZATION_FACTORS.items()}
        self.background_flows: Dict[str, Dict] = {}
        self.background_metadata: Dict = {}
        self.grid_scenarios: Dict[str, Dict] = {}
        self.active_grid_scenario: str = grid_scenario or "china_national_2023"

        resolved_cfg = config_path
        if resolved_cfg is None or not Path(resolved_cfg).exists():
            project_cfg = Path(__file__).resolve().parent.parent.parent / "config"
            if project_cfg.exists():
                resolved_cfg = project_cfg

        if resolved_cfg is not None:
            resolved_cfg = Path(resolved_cfg)
            self._load_custom_factors(resolved_cfg)
            self._load_background_factors(resolved_cfg)

        if grid_scenario:
            self.set_grid_scenario(grid_scenario)

    def _load_custom_factors(self, config_path: Path) -> None:
        """Load custom characterization factors from config."""
        factors_file = config_path / "impact_factors.yaml"

        if factors_file.exists():
            try:
                import yaml

                with open(factors_file, "r", encoding="utf-8") as f:
                    custom = yaml.safe_load(f)
                    if custom:
                        for category, factors in custom.items():
                            if category in self.factors and isinstance(factors, dict):
                                self.factors[category].update(factors)
            except ImportError:
                factors_file = config_path / "impact_factors.json"
                if factors_file.exists():
                    with open(factors_file, "r", encoding="utf-8") as f:
                        custom = json.load(f)
                        for category, factors in custom.items():
                            if category in self.factors and isinstance(factors, dict):
                                self.factors[category].update(factors)

    def _load_background_factors(self, config_path: Path) -> None:
        """Load open-access background LCI factors (MEE/CPCD/Idemat/USLCI/ELCD)."""
        bg_file = config_path / "background_factors.yaml"
        if not bg_file.exists():
            return
        try:
            import yaml

            with open(bg_file, "r", encoding="utf-8") as f:
                payload = yaml.safe_load(f) or {}
        except Exception:
            return

        self.background_metadata = payload.get("metadata", {}) or {}
        self.grid_scenarios = payload.get("grid_scenarios", {}) or {}
        raw_flows = payload.get("flows", {}) or {}
        self.background_flows = {
            str(k).strip().lower(): v for k, v in raw_flows.items() if isinstance(v, dict)
        }
        if self.background_metadata.get("default_grid_scenario") and not self.active_grid_scenario:
            self.active_grid_scenario = str(self.background_metadata["default_grid_scenario"])

    def set_grid_scenario(self, scenario_name: str) -> None:
        """Switch active electricity grid background factor scenario."""
        if scenario_name not in self.grid_scenarios:
            raise ValueError(
                f"Unknown grid scenario '{scenario_name}'. Available: {sorted(self.grid_scenarios.keys())}"
            )
        self.active_grid_scenario = scenario_name
        scenario_data = self.grid_scenarios[scenario_name]
        elec_entry = self.background_flows.setdefault("electricity", {"unit": "kWh", "impacts": {}})
        impacts = dict(elec_entry.get("impacts") or {})
        for cat in self.CATEGORIES:
            if cat in scenario_data:
                impacts[cat] = float(scenario_data[cat])
        elec_entry["impacts"] = impacts
        if "source" in scenario_data:
            elec_entry["source"] = scenario_data["source"]

    def get_background_factor(self, category: str, flow_name: str) -> float:
        """Return open-access upstream/avoided background impact factor for a flow."""
        key = flow_name.strip().lower()
        entry = self.background_flows.get(key)
        if entry is None:
            for k, v in self.background_flows.items():
                if k in key or key in k:
                    entry = v
                    break
        if not entry:
            return 0.0
        impacts = entry.get("impacts") or {}
        return float(impacts.get(category, 0.0))

    def get_background_sources(self) -> Dict:
        """Return metadata summary of loaded open-access background LCI databases."""
        return {
            "active_grid_scenario": self.active_grid_scenario,
            "loaded_flow_count": len(self.background_flows),
            "primary_sources": self.background_metadata.get("primary_sources", []),
        }

    def get_factors(self, category: str) -> Dict[str, float]:
        """
        Get characterization factors for a category.

        Args:
            category: Impact category name

        Returns:
            Dict of substance -> characterization factor
        """
        return self.factors.get(category, {})

    def get_factor(self, category: str, substance: str) -> float:
        """
        Get specific characterization factor.

        Args:
            category: Impact category
            substance: Substance name

        Returns:
            Characterization factor value
        """
        return self.factors.get(category, {}).get(substance.lower(), 0)

    def get_normalization_factors(self, reference: str = "EU27") -> Dict[str, float]:
        """
        Get normalization factors.

        Args:
            reference: Reference region (EU27, World)

        Returns:
            Dict of category -> normalization factor
        """
        return self.normalization.get(reference, {})

    def add_factor(self, category: str, substance: str, value: float) -> None:
        """Add or update a characterization factor."""
        if category not in self.factors:
            self.factors[category] = {}
        self.factors[category][substance.lower()] = value

    def get_unit(self, category: str) -> str:
        """Get standard reporting unit for an impact category."""
        return self.UNITS.get(category, "kg-eq")

    def save(self, filepath: Path) -> None:
        """Save factors to JSON file."""
        with open(filepath, "w") as f:
            json.dump(self.factors, f, indent=2)


def main():
    cf = CharacterizationFactors()

    print("Climate Change factors:")
    for substance, value in cf.get_factors("climate_change").items():
        print(f"  {substance}: {value}")

    print("\nIonizing Radiation factors (important for PG):")
    for substance, value in cf.get_factors("ionizing_radiation").items():
        print(f"  {substance}: {value}")


if __name__ == "__main__":
    main()
