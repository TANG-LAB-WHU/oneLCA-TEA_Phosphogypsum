"""
Mild Ammonium-Mediated Hydrothermal Upcycling of Phosphogypsum to
Hydroxyapatite Nanorods (PG-HAP, Pathway B7).

Converts untreated phosphogypsum (dried at 45 C to preserve 2D lattice water)
with (NH4)2HPO4 and NH3·H2O (pH 11, 120-160 C) into stoichiometric HAP nanorods
for flue-gas CO2/SO2 co-capture and recoverable (NH4)2SO4 fertilizer salts.
"""

from typing import Dict, List

from pgloop.lca.inventory import LifeCycleInventory
from pgloop.pathways.base_pathway import BasePathway
from pgloop.pathways.vpms.hap_hydrothermal import HAPHydrothermalVPM


class HAPHydrothermalPathway(BasePathway):
    """PG converted via mild NH4+-mediated hydrothermal upcycling to HAP nanorods + (NH4)2SO4."""

    vpm_class = HAPHydrothermalVPM

    @property
    def code(self) -> str:
        return "PG-HAP"

    @property
    def name(self) -> str:
        return "HAP Hydrothermal Upcycling"

    @property
    def trl(self) -> int:
        return 5  # Lab-to-pilot validated (batch mass balance & dynamic flue-gas breakthrough)

    def _default_parameters(self) -> Dict[str, float]:
        """
        Default foreground parameters anchored to Li et al. (PKU & WHU)
        batch mass balance (3.092 g PG + 1.321 g DAP -> 1.475 g HAP + (NH4)2SO4 liquor)
        scaled to 1.0 tonne pretreated PG with mild 160 C operation and MVR heat recovery.
        """
        return {
            # Chemical inputs (kg per tonne pretreated PG)
            "dap_kg_per_t": 427.0,  # (NH4)2HPO4 (1.321 / 3.092 * 1000)
            "ammonia_kg_per_t": 80.0,  # Net NH3 makeup for pH 11 & stoichiometric balance
            "process_water_m3_per_t": 1.5,  # Makeup water with 85% closed-loop washing recycle
            # Mild hydrothermal (120-160 C) & MVR crystallization energy
            "electricity_kwh_per_t": 110.0,  # 45 C drying, agitation, centrifugation, MVR compressor
            "steam_mj_per_t": 650.0,  # Mild 160 C hydrothermal heating + crystallization trim steam
            # Co-product yields (kg per kg PG)
            "hap_yield": 0.477,  # 1.475 / 3.092 = 0.4770 t HAP / t PG
            "ammonium_sulfate_yield": 0.700,  # Conservative industrial recovery (up to 0.74 t/t PG)
            # Operating setpoints (passed to VPM)
            "temperature_c": 160.0,  # Optimal CO2/SO2 co-capture synthesis temperature
            "initial_ph": 11.0,
            # Conservative market prices (USD/kg)
            "dap_price_usd_kg": 0.58,  # World Bank / IMARC 2025 NE Asia DAP (~$555-$590/t)
            "ammonia_price_usd_kg": 0.40,  # Consistent with PG-ChemReco
            "hap_market_price_usd_kg": 2.50,  # Conservative industrial sorbent grade (zeolite range $2-$10/kg)
            "ammonium_sulfate_price_usd_kg": 0.20,  # Consistent with PG-ChemReco
        }

    def _build_inventory(self) -> LifeCycleInventory:
        p = self.parameters
        lci = LifeCycleInventory(
            process_name="PG Mild Hydrothermal Upcycling to HAP Nanorods",
            functional_unit="1 kg PG",
            functional_unit_value=1.0,
        )

        # Inputs (per 1 kg pretreated PG)
        lci.add_input("Phosphogypsum", 1.0, "kg")
        lci.add_input("Diammonium phosphate", p["dap_kg_per_t"] / 1000.0, "kg")
        lci.add_input("Ammonia", p["ammonia_kg_per_t"] / 1000.0, "kg")
        lci.add_input("Process water", p["process_water_m3_per_t"] / 1000.0, "m3")
        lci.add_input("Electricity", p["electricity_kwh_per_t"] / 1000.0, "kWh")
        lci.add_input("Heat (Steam)", p["steam_mj_per_t"] / 1000.0, "MJ")

        # Co-product outputs (per 1 kg PG)
        lci.add_output("Hydroxyapatite", p["hap_yield"], "kg")
        lci.add_output("Ammonium sulfate", p["ammonium_sulfate_yield"], "kg")

        # Trace aqueous emissions (99.81% F removal -> aqueous F 0.030 mg/L; metals < 0.05 mg/L)
        lci.add_emission("Fluoride", 4.5e-8, "kg", "water")

        # ISO 14044 system expansion (symmetric avoided-product substitution credits)
        lci.add_avoided_product("Hydroxyapatite", p["hap_yield"], "kg")
        lci.add_avoided_product("Ammonium sulfate", p["ammonium_sulfate_yield"], "kg")

        return lci

    def get_capex_data(self) -> Dict:
        """Mild hydrothermal autoclave + centrifugation + MVR salt crystallization plant."""
        return {
            "equipment": [
                {"name": "Gentle 45 C Belt Dryer & Feeder", "cost": 800000},
                {"name": "Mild Hydrothermal Autoclave System (120-160 C)", "cost": 2600000},
                {"name": "Solid-Liquid Centrifugation & Closed-Loop Wash", "cost": 1200000},
                {"name": "MVR Evaporator & (NH4)2SO4 Crystallizer", "cost": 1900000},
            ],
            "factors": {
                "piping_instrumentation": 0.35,
                "engineering": 0.12,
                "contingency": 0.15,
            },
        }

    def get_opex_data(self) -> Dict:
        p = self.parameters
        return {
            "materials": [
                {
                    "name": "Diammonium phosphate (DAP)",
                    "quantity": p["dap_kg_per_t"],
                    "per_kg_input": 1000,
                    "price": p["dap_price_usd_kg"],
                },
                {
                    "name": "Ammonia (NH3 basis)",
                    "quantity": p["ammonia_kg_per_t"],
                    "per_kg_input": 1000,
                    "price": p["ammonia_price_usd_kg"],
                },
            ],
            "utilities": {
                "electricity_kwh": p["electricity_kwh_per_t"],
                "heat_mj": p["steam_mj_per_t"],
                "water_m3": p["process_water_m3_per_t"],
            },
            "labor": {"hours_per_tonne": 0.8},
            "maintenance_rate": 0.035,
        }

    def get_products(self) -> List[Dict]:
        """Co-product yields per kg PG input (symmetric with all other pathways)."""
        p = self.parameters
        return [
            {
                "name": "Hydroxyapatite nanorods (sorbent grade)",
                "quantity": p["hap_yield"],  # kg HAP per kg PG
                "unit": "kg",
                "price": p["hap_market_price_usd_kg"],
            },
            {
                "name": "Ammonium sulfate (N-P-S fertilizer)",
                "quantity": p["ammonium_sulfate_yield"],  # kg (NH4)2SO4 per kg PG
                "unit": "kg",
                "price": p["ammonium_sulfate_price_usd_kg"],
            },
        ]
