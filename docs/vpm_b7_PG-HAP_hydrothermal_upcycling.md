# B7 VPM_hap_hydrothermal: Mild Ammonium-Mediated Hydrothermal Upcycling of Phosphogypsum to Hydroxyapatite Nanorods (`PG-HAP`)

`VPM_hap_hydrothermal` defines the atomistic interfacial dissolution mechanism, mild hydrothermal crystallization kinetics, cross-phase impurity partitioning, and multicomponent flue gas $\text{CO}_2/\text{SO}_2$ co-capture model for the **8th phosphogypsum valorization pathway (`PG-HAP`)**, based on the research manuscript *"Lattice Water Unlocks Ammonium-Mediated Interfacial Dissolution of Phosphogypsum to Hydroxyapatite Nanorods for Flue Gas $\text{CO}_2/\text{SO}_2$ Co-Capture"* (Li et al., Peking University & Wuhan University).

> **Implementation Status**: Implemented and registered as the 8th evaluated pathway (`PG-HAP`) via `HAPHydrothermalPathway` (`pgloop/pathways/pg_hap_upcycling.py`) and `HAPHydrothermalVPM` (`pgloop/pathways/vpms/hap_hydrothermal.py`), with open-access background LCI factors in `config/background_factors.yaml`.

---

## 1. Core Chemical Principles & Atomistic Interfacial Mechanism

Conventional chemical upcycling of phosphogypsum (PG) is kinetically bottlenecked by the dense, low-solubility monoclinic gypsum lattice ($\text{CaSO}_4\cdot 2\text{H}_2\text{O}$). Unlike high-temperature calcination (`B1`, $900\text{–}1300^\circ\text{C}$), `PG-HAP` operates under **mild hydrothermal conditions ($120\text{–}200^\circ\text{C}$, optimal $120\text{–}160^\circ\text{C}$; initial $\text{pH} = 11$)** without chemical washing or acid-leaching pretreatment of raw PG (dried gently at $45^\circ\text{C}$ to remove free moisture while **preserving structural 2D crystal water**).

### 1.1 Overall Hydrothermal Reaction & Thermodynamic Driving Force
Using diammonium hydrogen phosphate $(\text{NH}_4)_2\text{HPO}_4$ (nominal $\text{Ca/P} = 1.67$) and aqueous ammonia $\text{NH}_3\cdot\text{H}_2\text{O}$ ($\text{pH} = 11$), monoclinic gypsum ($K_{\text{sp}} \approx 10^{-4.6}$ at $25^\circ\text{C}$) converts completely into thermodynamically favored hexagonal hydroxyapatite ($\text{Ca}_{10}(\text{PO}_4)_6(\text{OH})_2$, $K_{\text{sp}} \approx 10^{-116.8}$ at $25^\circ\text{C}$) while co-producing recoverable ammonium sulfate fertilizer salts:

$$10\text{CaSO}_4 \cdot 2\text{H}_2\text{O} + 6(\text{NH}_4)_2\text{HPO}_4 + 8\text{NH}_3\cdot\text{H}_2\text{O} \rightarrow \text{Ca}_{10}(\text{PO}_4)_6(\text{OH})_2 \downarrow + 10(\text{NH}_4)_2\text{SO}_4 + 26\text{H}_2\text{O}$$

* **Cation Specificity ($\text{NH}_4^+$ vs. $\text{Na}^+/\text{K}^+$)**: At baseline conditions ($\text{pH}\ 11$, $200^\circ\text{C}$, $24\text{ h}$), $\text{NH}_4^+$ uniquely drives complete conversion into sulfate-free stoichiometric HAP nanorods ($\text{Ca/P} = 1.66 \pm 0.02$, bulk residual S $= 0.14\text{ wt\%}$, relative crystallinity $X_c = 68.6\text{–}76.7\%$, diameter $\sim 50\text{ nm}$, length $0.8\text{–}1.5\ \mu\text{m}$, aspect ratio $> 20$). In contrast, monoatomic $\text{Na}^+$ (`Na-HAP`, $X_c = 42.3\%$, surface S $= 0.84\text{ wt\%}$) and $\text{K}^+$ (`K-HAP`, $X_c = 47.0\%$, surface S $= 1.12\text{ wt\%}$) leave persistent recalcitrant anhydrite ($\text{CaSO}_4$) residues.

### 1.2 Atomistic Mechanism: 2D Lattice Water as a Labile Cleavage Plane (AIMD)
Born–Oppenheimer *ab initio* molecular dynamics (AIMD, CP2K `r2SCAN-D4`, $453.15\text{ K} / 180^\circ\text{C}$, $15.0\text{ ps}$) across $\text{CaSO}_4\cdot 2\text{H}_2\text{O}$ (010), $\text{CaSO}_4\cdot 0.5\text{H}_2\text{O}$ (100), and $\text{CaSO}_4$ (001) revealed why preserving structural crystal water unlocks mild conversion:

* **Directional Hydrogen-Bond Attack & $\text{Ca–O}$ Bond Softening**: Tetrahedral $\text{NH}_4^+$ acts as a multidentate $\text{N–H}\cdots\text{O}$ donor ($g_{\text{N–O}}(r)$ first peak at $2.99\text{ \AA}$ on gypsum (010)), screening electrostatic $\text{Ca}^{2+}\text{–SO}_4^{2-}$ attraction and elongating ensemble-averaged surface $\text{Ca–O}$ bonds by **$+0.070\text{ \AA}$** ($2.437 \pm 0.172 \rightarrow 2.507 \pm 0.202\text{ \AA}$; primary $g_{\text{Ca–O}}(r)$ peak shifts $+0.08\text{ \AA}$).
* **Interlayer Delamination ($+118.6\%$ Expansion)**: Intercalation of $\text{NH}_4^+$ into the continuous 2D interlayer crystal-water gallery of gypsum (010) expands the calcium framework span from $7.92 \pm 0.20\text{ \AA}$ to $17.31 \pm 0.20\text{ \AA}$ ($+118.6\%$), advancing the outer $\text{Ca}^{2+}$ boundary by $\Delta Z = +3.90\text{ \AA}$. By contrast, 1D channel-confined hemihydrate expands only $+1.1\%$ ($\Delta d = +0.003\text{ \AA}$) and anhydrous $\text{CaSO}_4$ exhibits only $+7.7\%$ exterior surface relaxation.
* **Interfacial Water Mobilization ($4.16\times$ Diffusivity Gain)**: The alkaline ammonium–phosphate network accelerates interfacial water lateral diffusivity $D_{xy}$ from $2.67 \times 10^{-5}$ to $11.10 \times 10^{-5}\text{ cm}^2/\text{s}$ ($\text{MSD}_{xy}$ rises $4.4\times$ from $3.52$ to $15.51\text{ \AA}^2$ at $t = 3.49\text{ ps}$), sustaining continuous $\text{Ca}^{2+}$ detachment into the boundary layer.

### 1.3 Cross-Phase Elemental Partitioning & Impurity Decontamination
Batch ICP-OES/IC mass balance (Guizhou raw PG: Ca $216.35\text{ g/kg}$, S $180.46\text{ g/kg}$, Si $21.25\text{ g/kg}$, P $3.41\text{ g/kg}$, Ba $2.31\text{ g/kg}$, F $335.7\text{ mg/kg}$) confirms simultaneous sulfur recovery and heavy-metal immobilization:

* **Sulfur & Phosphorus Recovery**: Hydrothermal conversion liberates **$99.64\%$** of solid sulfur (capturing $38.28\%$ of input S and $17.10\%$ of input P in the unwashed mother liquor; $>99.0\%$ cross-phase sulfur selectivity into the liquid fertilizer phase under closed-loop washing), crystallizing upon evaporation into high-purity $(\text{NH}_4)_2\text{SO}_4$ (PDF#76-0579) and $\text{NH}_4\text{H}_2\text{PO}_4$ (PDF#76-2371) N–P–S fertilizer salts.
* **Trace Metal Lattice Sequestration & Fluorine Removal**: Normalized cross-phase partitioning retains **Ba ($99.98\%$)**, **Sr ($99.92\%$)**, **Ti ($99.87\%$)**, and **Fe ($99.65\%$)** almost exclusively inside the insoluble solid HAP matrix, keeping mother-liquor trace metals **$< 0.05\text{ mg/L}$** (compliant with GB 38400-2019 and EU 2019/1009). Solid fluorine drops by **$99.81\%$** to $1.37\text{ mg/kg}$ (aqueous $\text{F}^- = 0.030\text{ mg/L}$).

---

## 2. Microscopic Kinetic, Crystallinity & Co-Capture Model (`VPM_hap_hydrothermal`)

The governing equations for the target `HAPHydrothermalVPM` module (`pgloop/pathways/vpms/hap_hydrothermal.py`) couple hydrothermal phase conversion, structure–activity decoupling, and dynamic fixed-bed acid-gas breakthrough:

1. **$\text{NH}_4^+$-Mediated Interfacial Dissolution & Conversion Kinetics**:
   $$\frac{d\alpha}{dt} = k_0 \cdot f_{\text{2D}}(\theta_{\text{H}_2\text{O}}) \cdot [\text{NH}_4^+]^a [\text{OH}^-]^b \cdot \exp\left(-\frac{E_a}{R T}\right) \cdot (1 - \alpha)^n$$
   * *Physical Meaning*: Couples solid sulfate conversion ($\alpha \in [0, 1]$) to the 2D structural lattice-water factor $f_{\text{2D}}(\theta_{\text{H}_2\text{O}})$ (maximized when drying $T_{\text{dry}} \le 50^\circ\text{C}$), initial alkalinity ($\text{pH} = 9\text{–}11$), and mild hydrothermal temperature ($T = 120\text{–}200^\circ\text{C}$). Complete sulfate elimination is achieved even at $120^\circ\text{C}$ and within $12\text{ h}$ at $\text{pH}\ 11$.
2. **Relative HAP Crystallinity (Landi Peak-to-Valley Metric)**:
   $$X_c = \left(1 - \frac{V_{112/300}}{I_{300}}\right) \times 100\%$$
   * *Physical Meaning*: Quantifies bulk crystallographic ordering from the $(300)$ diffraction intensity ($2\theta \approx 32.9^\circ$) and the $(112)/(300)$ valley intensity ($V_{112/300}$). $X_c$ increases from $32.3\%$ ($120^\circ\text{C}$) to $61.3\%$ ($140^\circ\text{C}$), $73.4\%$ ($160^\circ\text{C}$), and $76.7\%$ ($200^\circ\text{C}$, $24\text{ h}$), before stabilizing at $69.9\text{–}71.4\%$ over $36\text{–}72\text{ h}$ via Ostwald ripening.
3. **Dynamic Fixed-Bed Flue Gas Breakthrough Capacity (Structure–Activity Decoupling)**:
   $$q_i = \left(\frac{F_{\text{in}} \cdot C_{0,i}}{m_{\text{HAP}}}\right) \int_0^{t_{\text{target}}} \left[1 - \frac{C_i(t)}{C_{0,i}}\right] dt \quad (i \in \{\text{CO}_2, \text{SO}_2\})$$
   * *Physical Meaning*: Integrates multicomponent breakthrough curves ($120^\circ\text{C}$, $1\text{ bar}$, dry simulated flue gas: $12.21\text{ vol\% CO}_2$, $0.25\text{ vol\% SO}_2$ / $2500\text{ ppm}$, $6.11\text{ vol\% O}_2$, balance $\text{N}_2$) at breakthrough point ($C/C_0 = 0.05$), half-saturation ($0.50$), and saturation ($1.00$). Crucially, **active-site exposure decouples from bulk crystallinity**:
     * **$\text{SO}_2$ saturation capacity** peaks at **$120^\circ\text{C}$ synthesis** ($0.128\text{ mmol/g}$, $>1000\text{ s}$ zero-effluent delay; $0.080\text{–}0.099\text{ mmol/g}$ at $200^\circ\text{C}$).
     * **$\text{CO}_2$ breakthrough capacity** peaks at **$160^\circ\text{C}$ synthesis** ($0.130\text{ mmol/g}$ at BP, $X_c = 73.4\%$; saturation up to $0.226\text{ mmol/g}$), well below the $200^\circ\text{C}$ Ostwald-ripening coarsening regime.
     * The fully oxidized inorganic apatite lattice maintains chemical resilience under $6.11\text{ vol\% O}_2$ and $2500\text{ ppm SO}_2$, avoiding oxidative amine degradation and acid-induced MOF/zeolite collapse.
4. **Mild Hydrothermal & Closed-Loop Evaporation Energy Balance**:
   $$Q_{\text{total}} = m_{\text{slurry}} c_p (T_{\text{rxn}} - T_0) + Q_{\text{loss}} + m_{\text{water,evap}} \Delta H_{\text{vap}} \cdot (1 - \eta_{\text{MVR}})$$
   * *Physical Meaning*: Balances autoclave heating ($120\text{–}160^\circ\text{C}$) and mother-liquor salt crystallization heat (with optional Mechanical Vapor Recompression recovery $\eta_{\text{MVR}}$).

### 2.1 Target VPM Schema Definition
* **Inputs (`HAPHydrothermalInputSchema`)**:
  * `temperature_c`: Hydrothermal temperature ($120^\circ\text{C}$ to $200^\circ\text{C}$; optimal mild window $120\text{–}160^\circ\text{C}$).
  * `initial_ph`: Initial suspension pH ($9.0$ to $11.5$; optimal $11.0$).
  * `duration_h`: Hydrothermal reaction duration ($12$ to $72\text{ h}$; optimal $12\text{–}24\text{ h}$).
  * `ca_p_molar_ratio`: Nominal $\text{Ca/P}$ molar ratio ($1.50$ to $1.80$; nominal $1.67$).
  * `drying_temp_c`: Raw PG drying temperature ($\le 50^\circ\text{C}$ to preserve 2D lattice water; default $45^\circ\text{C}$).
  * `water_recycle_ratio`: Closed-loop washing & mother-liquor recycle fraction ($0.0$ to $0.95$).
* **Outputs (`HAPHydrothermalOutputSchema`)**:
  * `sulfate_conversion`: Solid sulfur liberation fraction ($0.0$ to $1.0$; $0.9964$ at baseline).
  * `hap_crystallinity_pct`: Relative XRD crystallinity $X_c$ ($32.3\%$ to $76.7\%$).
  * `co2_bp_capacity_mmol_g`: Dynamic $\text{CO}_2$ breakthrough capacity ($0.030$ to $0.130\text{ mmol/g}$; SP up to $0.226\text{ mmol/g}$).
  * `so2_sp_capacity_mmol_g`: Dynamic $\text{SO}_2$ saturation capacity ($0.013$ to $0.128\text{ mmol/g}$).
  * `hap_yield_t_per_t_pg`: Solid HAP nanorod yield ($\sim 0.48\text{ t/t PG}$).
  * `ammonium_sulfate_yield_t_per_t_pg`: Recoverable $(\text{NH}_4)_2\text{SO}_4$ equivalent yield (up to $\sim 0.74\text{ t/t PG}$ under closed-loop washing).

---

## 3. Macro-Scale Engineering Applications & LCA-TEA Mappings

Scaling the verified batch yields (`3.092 g` PG + `1.321 g` $(\text{NH}_4)_2\text{HPO}_4$ $\rightarrow$ `1.475 g` dry HAP + `0.107 L` $(\text{NH}_4)_2\text{SO}_4$ mother liquor) defines the foreground LCI/TEA inventory for `PG-HAP` (basis: **1.0 tonne pretreated PG**):

* **Macro Pathway Mapping (`PG-HAP`, estimated TRL 4–5 lab-to-pilot)**:
  * **Foreground Inputs (per t PG)**: `1.0 t` pretreated PG, `0.43 t` $(\text{NH}_4)_2\text{HPO}_4$ (DAP), aqueous $\text{NH}_3\cdot\text{H}_2\text{O}$ for $\text{pH}\ 11$ adjustment, mild hydrothermal steam/heat ($120\text{–}160^\circ\text{C}$), agitation/centrifugation electricity, and closed-loop evaporation/MVR energy.
  * **Co-Products & ISO 14044 Avoided-Product Credits**:
    * **`~0.48 t` $\text{NH}_4$-HAP nanorods**: High-value inorganic acid-gas sorbent (displacing synthetic stoichiometric HAP or $\text{O}_2$-sensitive amine/zeolite sorbents in pre-desulfurized flue gas streams).
    * **Up to `~0.74 t` $(\text{NH}_4)_2\text{SO}_4$ equivalent** (N–P–S fertilizer salt): Directly displaces commercial ammonium sulfate fertilizer (`1.15 kg CO2-eq/kg` in `config/background_factors.yaml`), avoiding the low-value $\text{Na}_2\text{SO}_4$ brine waste generated by alkali ($\text{Na}^+/\text{K}^+$) routes.
* **LCA Environmental Metrics**:
  * **Global Warming Potential (GWP) & Acidification (AP)**: Driven primarily by upstream $(\text{NH}_4)_2\text{HPO}_4$ and $\text{NH}_3\cdot\text{H}_2\text{O}$ reagents plus hydrothermal/evaporation heat; operating in the mild $120\text{–}160^\circ\text{C}$ window (unlocked by structure–activity decoupling) cuts thermal energy relative to $200^\circ\text{C}$ while maximizing $\text{SO}_2$/$\text{CO}_2$ capture, and $(\text{NH}_4)_2\text{SO}_4$ + HAP substitution credits substantially offset upstream reagent burdens.
  * **Toxicity & Water Eutrophication**: Lattice sequestration of $>99.6\%$ of Ba, Sr, Ti, and Fe in solid HAP and $99.81\%$ fluorine reduction protect recovered fertilizer purity and prevent secondary leaching.
* **TEA Economic Performance**:
  * **Dual Revenue Streams**: Combines high-margin functional HAP nanorods (industrial sorbent / adsorbent market) with bulk N–P–S ammonium sulfate fertilizer revenue, providing stronger revenue offset against reagent CAPEX/OPEX than low-margin building-material routes (`PG-CementProd`, `PG-ConstructMat`).
  * **Key Scale-Up Levers**: Closed-loop water and ammonia recycling, MVR heat integration for mother-liquor crystallization, and cyclic $\text{CO}_2/\text{SO}_2$ regeneration under humid, $\text{NO}_x$-containing industrial flue gas.
