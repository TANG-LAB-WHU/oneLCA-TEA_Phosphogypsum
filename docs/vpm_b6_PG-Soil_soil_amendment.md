# B6 VPM_soil_amendment: Agricultural & Saline-Alkali Soil Amendment

`VPM_soil_amendment` defines the soil geochemistry, cation-exchange reclamation mechanism, and environmental safety boundaries for **direct agricultural and saline-alkali soil application of phosphogypsum** (`PG-Soil`).

> **Implementation Status Note**: In the current codebase, [SoilAmendmentPathway](../pgloop/pathways/pg_soil_amendment.py) sets `vpm_class = None` and evaluates via `BasePathway` static LCI/TEA parameters (`status: "static_fallback"`). The governing equations below formalize the cation-exchange reclamation chemistry and radionuclide/impurity accumulation limits that constrain safe agronomic dosing and define the target interface for a future dynamic `SoilAmendmentVPM` solver.

---

## 1. Core Soil Chemistry & Reclamation Mechanism

Sodic and saline-alkali soils suffer from elevated Exchangeable Sodium Percentage (ESP) and high $\text{pH}$ ($> 8.5$), which disperse clay colloids, collapse soil aggregates, and severely reduce hydraulic conductivity. Phosphogypsum provides a high-solubility source of divalent calcium ($\text{Ca}^{2+}$) and sulfate ($\text{SO}_4^{2-}$) that outperforms conventional agricultural limestone in alkaline soils.

### 1.1 Cation Exchange & Sodicity Reduction
Dissolved $\text{Ca}^{2+}$ from PG displaces adsorbed $\text{Na}^+$ on negatively charged clay-humus exchange complexes:
$$\text{CaSO}_4 \cdot 2\text{H}_2\text{O} \rightleftharpoons \text{Ca}^{2+} + \text{SO}_4^{2-} + 2\text{H}_2\text{O}$$
$$2[\text{Soil-Na}^+] + \text{Ca}^{2+} \rightleftharpoons [\text{Soil-Ca}^{2+}] + 2\text{Na}^+$$

The displaced $\text{Na}^+$ pairs with $\text{SO}_4^{2-}$ to form highly soluble sodium sulfate ($\text{Na}_2\text{SO}_4$), which is leached below the root zone during irrigation or rainfall, restoring soil flocculation and permeability.

### 1.2 Agronomic Nutrient Value & Regulatory Safety Limits
* **Calcium & Sulfur Supply**: Supplies bioavailable $\text{Ca}$ (`ca_available_fraction = 0.23`) and $\text{S}$ (`s_available_fraction = 0.18`), displacing mined agricultural lime (`avoided_lime_factor = 0.5 kg/kg PG`).
* **NORM & Trace Element Guardrails**: Cumulative application rates are strictly constrained by national soil environmental standards (e.g., US EPA 40 CFR 61 Subpart R limit of $370\text{ Bq/kg}$ $^{226}\text{Ra}$ for agricultural PG; China GB 15618 soil risk screening values for $\text{Cd}$, $\text{As}$, $\text{Pb}$, and soluble $\text{F}^-$).

---

## 2. Soil Geochemical & Reclamation Model

The agronomic and environmental performance modeled in [pgloop/pathways/pg_soil_amendment.py](../pgloop/pathways/pg_soil_amendment.py) is governed by three physical-chemical equations:

1. **Gapon Cation-Exchange Equilibrium (ESP Reduction)**:
   $$\frac{\text{ESR}}{1} = K_G \cdot \text{SAR}, \quad \text{SAR} = \frac{[\text{Na}^+]}{\sqrt{([\text{Ca}^{2+}] + [\text{Mg}^{2+}])/2}}$$
   * *Physical Meaning*: Increasing soil-solution $[\text{Ca}^{2+}]$ via PG dissolution lowers the Sodium Adsorption Ratio ($\text{SAR}$) and Exchangeable Sodium Ratio ($\text{ESR}$), driving clay flocculation.
2. **Gypsum Requirement Mass Balance (Target Dynamic VPM Extension)**:
   $$M_{\text{PG}} = \frac{0.086 \cdot \text{CEC} \cdot (\text{ESP}_i - \text{ESP}_f) \cdot \rho_b \cdot d_{\text{root}}}{w_{\text{CaSO}_4} \cdot \eta_{\text{ex}}}$$
   * *Physical Meaning*: Determines required PG dosage $M_{\text{PG}}$ ($\text{t/ha}$) from soil cation exchange capacity ($\text{CEC}$), initial/target ESP, bulk density $\rho_b$, root-zone depth $d_{\text{root}}$, PG purity $w_{\text{CaSO}_4}$, and exchange efficiency $\eta_{\text{ex}}$.
3. **Cumulative Soil Radionuclide Increment**:
   $$\Delta A_{\text{soil,Ra-226}} = \frac{M_{\text{PG,cum}} \cdot A_{\text{PG,Ra-226}}}{\rho_b \cdot d_{\text{plow}}}$$
   * *Physical Meaning*: Tracks incremental $^{226}\text{Ra}$ activity in the plow layer ($d_{\text{plow}} \approx 0.2\text{ m}$) to enforce multi-year radiological safety ceilings.

### 2.1 Key Pathway Parameters
* **Logistics & Field Application**: `transport_km` ($30\text{ km}$), `application_energy_kwh_per_t` ($5\text{ kWh/t}$).
* **Agronomic Composition**: `ca_available_fraction` ($0.23$), `s_available_fraction` ($0.18$).
* **Substitution Credit**: `avoided_lime_factor` ($0.5\text{ kg}$ agricultural lime avoided per $\text{kg}$ PG).

---

## 3. Macro-Scale Engineering Applications & LCA-TEA Mappings

* **Macro Pathway Mapping**:
  * [SoilAmendmentPathway](../pgloop/pathways/pg_soil_amendment.py) (`PG-Soil`, TRL 8): Models low-energy field spreading of pre-qualified PG as a saline-alkali soil conditioner.
* **LCA Environmental Metrics**:
  * **Global Warming Potential (GWP)**: Delivers a **net negative carbon footprint** (`~-18.44 kg CO2-eq/t PG` under open-access Agribalyse 3.2 / USLCI background factors) because minimal diesel transport/spreading emissions are outweighed by avoided agricultural lime production.
  * **Ecotoxicity & Ionizing Radiation**: Must be verified against site-specific PG heavy-metal and $^{226}\text{Ra}$ concentrations before field deployment.
* **TEA Economic Performance**:
  * **Ultra-Low CAPEX**: Requires only field spreading equipment (`$50,000` CAPEX) and minimal labor (`0.1 h/t`), making `PG-Soil` highly cost-competitive within short haul distances (`< 50 km`), though sensitive to regional transport costs and regulatory acceptance.
