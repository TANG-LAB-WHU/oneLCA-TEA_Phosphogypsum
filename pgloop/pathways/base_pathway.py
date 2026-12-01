"""
Base Pathway Module

Abstract base class for all treatment pathways.
"""

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type, Union

from pgloop.lca.inventory import LifeCycleInventory


@dataclass
class PathwayConfig:
    """Configuration for a treatment pathway."""

    name: str
    code: str
    description: str = ""
    trl: int = 9
    country: str = "global"
    year: int = 2024
    annual_capacity_tonnes: float = 100000


class BasePathway(ABC):
    """
    Abstract base class for phosphogypsum treatment pathways.

    Each pathway must define:
    - LCI data (inputs, outputs, emissions)
    - CAPEX data (equipment, installation)
    - OPEX data (materials, utilities, labor)
    - Product data (outputs with prices)
    """

    # Optional Valorization Pathway Module (VPM) class for dynamic physics/kinetics modeling
    vpm_class: Optional[Type[Any]] = None

    def __init__(
        self,
        country: str = "global",
        year: int = 2024,
        capacity_tonnes: float = 100000,
        parameter_source: Union[str, Dict[str, float]] = "database",
        quantile: str = "median",
        repository: Optional[Any] = None,
    ):
        """
        Initialize pathway.

        Args:
            country: Country context for costs
            year: Reference year
            capacity_tonnes: Annual capacity in tonnes
            parameter_source: "database" (load literature params from ParameterRepository with
                default fallback), "default" (hardcoded defaults only), or a dict of overrides.
            quantile: Statistic/quantile to pull from ParameterRepository ("median"|"p50"|"mean"|"p10"|"p90").
            repository: Optional ParameterRepository instance (primarily for testing or custom DB paths).
        """
        self.country = country
        self.year = year
        self.capacity = capacity_tonnes
        self.parameter_source_mode = parameter_source if isinstance(parameter_source, str) else "user_override"
        self.parameter_quantile = quantile
        self._repository = repository
        defaults = self._default_parameters()
        self.parameters = dict(defaults)
        self.parameter_sources: Dict[str, str] = {k: "default" for k in defaults}

        if parameter_source == "database":
            self._inject_from_repository(quantile=quantile)
        elif isinstance(parameter_source, dict):
            for k, v in parameter_source.items():
                if k in self.parameters:
                    self.parameters[k] = v
                    self.parameter_sources[k] = "user_override"

        self.inventory = self._build_inventory()

    def _get_repository(self) -> Optional[Any]:
        if self._repository is not None:
            return self._repository
        try:
            from pgloop.knowledge.repository import ParameterRepository

            repo = ParameterRepository()
            if repo.exists():
                self._repository = repo
                return repo
        except Exception:
            return None
        return None

    def _inject_from_repository(self, quantile: str = "median") -> None:
        """Override default pathway parameters with literature values from ParameterRepository."""
        repo = self._get_repository()
        if repo is None or not repo.exists():
            return
        try:
            db_params = repo.get_pathway_parameters(self.code, stat=quantile, include_fallback=False)
        except Exception:
            return
        for k, v in db_params.items():
            if k in self.parameters:
                self.parameters[k] = v
                self.parameter_sources[k] = "literature"

    @property
    @abstractmethod
    def code(self) -> str:
        """Pathway code (e.g., PG-SD, PG-CM)."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Pathway name."""
        pass

    @property
    def trl(self) -> int:
        """Technology Readiness Level."""
        return 9

    @abstractmethod
    def _default_parameters(self) -> Dict[str, float]:
        """Return default parameters for the pathway."""
        pass

    @abstractmethod
    def _build_inventory(self) -> LifeCycleInventory:
        """Build the life cycle inventory."""
        pass

    @abstractmethod
    def get_capex_data(self) -> Dict:
        """Return CAPEX data for TEA."""
        pass

    @abstractmethod
    def get_opex_data(self) -> Dict:
        """Return OPEX data for TEA."""
        pass

    @abstractmethod
    def get_products(self) -> List[Dict]:
        """Return product outputs with prices."""
        pass

    def get_scaled_inventory(self, functional_unit_kg: float, parameters: Dict = None) -> Dict:
        """
        Get inventory scaled to functional unit.

        Args:
            functional_unit_kg: Functional unit in kg
            parameters: Optional parameter overrides

        Returns:
            Scaled inventory as dict
        """
        # Update parameters if provided
        if parameters:
            old_params = self.parameters.copy()
            self.parameters.update(parameters)
            self.inventory = self._build_inventory()
            self.parameters = old_params

        # Scale inventory
        scaled = self.inventory.scale_to(functional_unit_kg)
        return scaled.to_dict()

    def get_emissions(self) -> Dict:
        """Get emissions for external cost calculation."""
        inv = self.inventory.to_dict()
        return {
            "emissions_air": inv.get("emissions_air", []),
            "emissions_water": inv.get("emissions_water", []),
            "emissions_soil": inv.get("emissions_soil", []),
            "avoided_products": inv.get("avoided_products", []),
        }

    def get_annual_throughput(self) -> float:
        """Get annual throughput in tonnes."""
        return self.capacity

    def get_parameter_distributions(self) -> Dict[str, Dict]:
        """
        Get parameter distributions for uncertainty analysis.
        Prefers empirical/Pedigree distributions from ParameterRepository when available,
        falling back to a ±20% triangular distribution for parameters without literature data.
        """
        repo_dists: Dict[str, Dict[str, Any]] = {}
        if self.parameter_source_mode == "database":
            repo = self._get_repository()
            if repo is not None and repo.exists():
                try:
                    repo_dists = repo.get_uncertainty_distributions(self.code, include_fallback=False)
                except Exception:
                    repo_dists = {}

        distributions: Dict[str, Dict[str, Any]] = {}
        for param, value in self.parameters.items():
            if param in repo_dists:
                distributions[param] = dict(repo_dists[param])
            else:
                distributions[param] = {
                    "type": "triangular",
                    "min": value * 0.8,
                    "mode": value,
                    "max": value * 1.2,
                    "source": "default_20pct",
                }
        return distributions

    def get_cost_distributions(self) -> Dict[str, Dict]:
        """Get cost parameter distributions for TEA uncertainty."""
        return self.get_parameter_distributions()

    def copy_with_modified_parameter(self, parameter: str, factor: float) -> "BasePathway":
        """Create a copy with a modified parameter."""
        new_pathway = copy.deepcopy(self)
        if parameter in new_pathway.parameters:
            new_pathway.parameters[parameter] *= factor
            new_pathway.inventory = new_pathway._build_inventory()
        return new_pathway

    def copy_with_parameters(self, parameters: Dict) -> "BasePathway":
        """Create a copy with modified parameters."""
        new_pathway = copy.deepcopy(self)
        new_pathway.parameters.update(parameters)
        new_pathway.inventory = new_pathway._build_inventory()
        return new_pathway

    def to_dict(self) -> Dict:
        """Export pathway configuration as dict."""
        return {
            "code": self.code,
            "name": self.name,
            "trl": self.trl,
            "country": self.country,
            "year": self.year,
            "capacity_tonnes": self.capacity,
            "parameter_quantile": self.parameter_quantile,
            "parameter_sources": self.parameter_sources,
            "parameters": self.parameters,
            "inventory": self.inventory.to_dict(),
        }

    def evaluate_operating_conditions(self, conditions: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Evaluate dynamic operating conditions using the associated Valorization Pathway Module (VPM)
        if available, or fall back to static pathway parameters.

        Args:
            conditions: Dictionary of operating conditions (e.g., temperature_c, residence_time_min, etc.)

        Returns:
            Dictionary containing VPM evaluation metrics, governing equations, and status.
        """
        cond = conditions or {}
        if self.vpm_class is not None:
            vpm_instance = self.vpm_class()
            report = vpm_instance.validate(cond)
            return {
                "vpm_id": vpm_instance.module_id,
                "governing_equations": vpm_instance.governing_equations,
                "validation": {
                    "is_valid": report.is_valid,
                    "metrics": report.metrics,
                    "details": report.details,
                },
                "operating_conditions": cond,
                "status": "simulated",
            }
        return {
            "vpm_id": None,
            "operating_conditions": cond,
            "status": "static_fallback",
            "parameters": self.parameters.copy(),
        }

