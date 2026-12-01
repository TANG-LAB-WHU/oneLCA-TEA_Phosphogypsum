# B0 VPM_stack_disposal: Engineered Stack Disposal (Baseline)

`VPM_stack_disposal` defines the physical environmental transport, leachate percolation, and radon exhalation baseline for **engineered phosphogypsum (PG) stack disposal** (`PG-Stack`). It serves as the reference counterfactual (`B0` Baseline) against which all valorization pathways (`B1`–`B6`) are benchmarked in LCA avoided-damage and TEA Benefit Compensation modeling.

> **Implementation Status Note**: In the current codebase, [StackDisposalPathway](../pgloop/pathways/pg_stack_disposal.py) sets `vpm_class = None` and evaluates via `BasePathway` static LCI/TEA parameters (`status: "static_fallback"`). The governing equations below formalize the underlying physical transport mechanisms encoded in its LCI parameters (`radon_emission_rate`, `p_leach_fraction`, `f_leach_fraction`, `leachate_m3_per_t`) and define the target interface for a future dynamic `StackDisposalVPM` solver.

---

## 1. Core Environmental Principles & Transport Mechanisms

Phosphogypsum stacks are engineered impoundments equipped with HDPE bottom liners, leachate collection ponds, and long-term environmental monitoring. Even under engineered containment, three chronic environmental pathways govern long-term impacts:

### 1.1 Acidic Leachate Percolation (P & F Mobilization)
Residual phosphoric acid ($\text{H}_3\text{PO}_4$) and hydrofluoric/fluosilicic acid ($\text{HF}$, $\text{H}_2\text{SiF}_6$) entrained in wet-process PG dissolve into infiltrating rainwater, producing acidic leachate ($\text{pH} \approx 2.0\text{–}3.5$):
$$\text{CaSO}_4 \cdot 2\text{H}_2\text{O} \rightleftharpoons \text{Ca}^{2+} + \text{SO}_4^{2-} + 2\text{H}_2\text{O}$$
$$\text{P}_2\text{O}_5 + 3\text{H}_2\text{O} \rightarrow 2\text{H}_3\text{PO}_4 \rightleftharpoons 2\text{H}^+ + 2\text{H}_2\text{PO}_4^-$$

Uncontrolled seepage drives freshwater eutrophication (soluble $\text{P}$) and groundwater fluoride contamination ($\text{F}^-$).

### 1.2 NORM Decay & Radon-222 Exhalation
Naturally occurring radium-226 ($^{226}\text{Ra}$, typically $300\text{–}800\text{ Bq/kg}$ in PG; default $500\text{ Bq/kg}$) undergoes alpha decay to gaseous radon-222 ($^{222}\text{Rn}$, half-life $3.82\text{ days}$):
$$^{226}_{88}\text{Ra} \xrightarrow{\alpha} {}^{222}_{86}\text{Rn} + {}^{4}_{2}\text{He}$$

Radon diffuses upward through the unsaturated PG pore matrix and exhales from the exposed stack surface area ($A_{\text{stack}}$, default $2.0\text{ m}^2/\text{t PG}$) into the atmosphere, dominating the **Ionizing Radiation** impact category.

---

## 2. Physical Transport & Emission Model

The baseline environmental emissions modeled in [pgloop/pathways/pg_stack_disposal.py](../pgloop/pathways/pg_stack_disposal.py) follow three governing relationships:

1. **Cumulative Radon-222 Exhalation Flux**:
   $$E_{\text{Rn-222}} = J_{\text{Rn}} \cdot A_{\text{stack}} \cdot \Delta t_{\text{year}}$$
   * *Physical Meaning*: Maps surface radon flux $J_{\text{Rn}}$ (default `radon_emission_rate = 0.5 Bq/(m²·s)`) and cumulative stack footprint $A_{\text{stack}}$ (`stack_area_m2_per_t = 2.0 m²/t`) to annual atmospheric $^{222}\text{Rn}$ release (`Bq/t PG`).
2. **Soluble Impurity Leaching Mass Balance**:
   $$m_{\text{P,leach}} = w_{\text{P}_2\text{O}_5} \cdot 0.436 \cdot f_{\text{P,leach}}, \quad m_{\text{F,leach}} = w_{\text{F}} \cdot f_{\text{F,leach}}$$
   * *Physical Meaning*: Converts PG impurity mass fractions (`p2o5_fraction`, `f_fraction`) via stoichiometric $\text{P}/\text{P}_2\text{O}_5$ factor ($0.436$) and mobility coefficients (`p_leach_fraction = 0.001`, `f_leach_fraction = 0.01`) into waterborne emissions.
3. **1D Porous-Media Radon Diffusion (Target Dynamic VPM Extension)**:
   $$\frac{\partial C_{\text{Rn}}}{\partial t} = D_{\text{eff}} \frac{\partial^2 C_{\text{Rn}}}{\partial z^2} - \lambda_{\text{Rn}} C_{\text{Rn}} + \lambda_{\text{Rn}} \rho_b \varepsilon_{\text{em}} A_{\text{Ra-226}}$$
   * *Physical Meaning*: Governs depth-dependent radon concentration $C_{\text{Rn}}(z, t)$ as a function of effective diffusivity $D_{\text{eff}}$, decay constant $\lambda_{\text{Rn}}$, bulk density $\rho_b$, emanation coefficient $\varepsilon_{\text{em}}$, and $^{226}\text{Ra}$ activity.

### 2.1 Key Pathway Parameters
* **Energy & Handling**: `diesel_kg_per_t` ($2.0\text{ kg/t}$), `electricity_kwh_per_t` ($5.0\text{ kWh/t}$ for leachate pumping and monitoring).
* **Feedstock Composition**: `caso4_fraction` ($0.92$), `p2o5_fraction` ($0.01$), `f_fraction` ($0.006$), `ra226_bq_kg` ($500\text{ Bq/kg}$).
* **Stack & Leachate Geometry**: `stack_area_m2_per_t` ($2.0\text{ m}^2/\text{t}$), `radon_emission_rate` ($0.5\text{ Bq/m}^2\text{/s}$), `leachate_m3_per_t` ($0.1\text{ m}^3/\text{t}$).

---

## 3. Macro-Scale Engineering Role & LCA-TEA Mappings

* **Macro Pathway Mapping**:
  * [StackDisposalPathway](../pgloop/pathways/pg_stack_disposal.py) (`PG-Stack`, TRL 9): Serves as the **Status-Quo Baseline** in `BenefitCompensationModel.calculate_avoided_damage()` to quantify avoided environmental damage when PG is diverted to valorization routes (`B1`–`B6`).
* **LCA Environmental Metrics**:
  * **Global Warming Potential (GWP)**: Low direct fossil footprint (`~10.74 kg CO2-eq/t PG` under MEE 2023 China Grid) driven by diesel transport and pumping electricity.
  * **Ionizing Radiation & Freshwater Eutrophication**: High chronic burdens from $^{222}\text{Rn}$ exhalation and soluble $\text{P}$/$\text{F}$ leachate, which generate substantial **shadow environmental costs** in SLCC.
* **TEA Economic Performance**:
  * **Zero Product Revenue**: Generates no marketable co-products (`get_products() -> []`); incurs land acquisition (`$1.0M`), HDPE liner/leachate CAPEX (`$1.1M`), and ongoing monitoring OPEX, forming the baseline tipping-fee reference for circular economy incentives.
