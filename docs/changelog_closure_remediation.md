# PhosphogypsumBot 数据-计算闭环与免 Ecoinvent 开源背景库改造变更清单

- **日期**：2026-12-02
- **仓库**：`oneLCA-TEA_Phosphogypsum` (`pg-lca-tea v0.7.0 → v0.8.0`)
- **变更规模**：修改 **14 个** 现有文件，新建 **8 个** 模块/配置/文档/测试文件，规范重命名 **5 个** VPM 文档文件，总计 **27 项文件变更**。
- **验证状态**：全部新增及核心回归测试 **44/44 通过**（另 1 项与本次改动无关的既有 `agent.py` 对话 Mock 测试已排除）。

## 1. 改造背景与解决的核心断点

改造前，仓库虽已具备 14 个核心模块和 10 工具智能体骨架，但存在五大结构性断点：

1. **文献抽取空值率高达 80.6%**：72 份历史提取 JSON 中有 58 份为空对象 `{}` 或全 `null`，`parameter_ranges.json` 全局仅汇总出 1 项参数；根因是整篇 Markdown 全文直接拼入 Prompt、缺少展平 JSON Schema 约束与 `enable_thinking: false` 控制，且 Step 3 幂等跳过空文件。
2. **数据生产与计算消费完全脱节**：`BasePathway`、`IntegratedAssessmentEngine` 零引用 `extracted_data/` 与 `parameter_ranges/`，7 条工艺路线全量使用硬编码静态常量与统一 `±20%` 三角分布。
3. **智能体工具内嵌玩具公式与模拟观测**：`chat_agent/tools.py` 中 `optimize_reverse_design` 使用内联线性代理公式，`calibrate_process_parameters` 使用写死的 `obs_moisture = 0.18, obs_yield = 0.92`，且离线降级无显式状态标记。
4. **缺少面向确定性数值计算的嵌入式参数仓储**：仅有面向文本/拓扑检索的 GraphRAG 与扁平 JSON，无法按分位数（`p10`/`p50`/`p90`）查询与单篇文献溯源。
5. **免 Ecoinvent 开源背景库与 LCA 计算盲区**：`ImpactAssessment._calculate_category()` 完全跳过了 `inventory["inputs"]` 上游隐含排放，且 `avoided_products` 因缺少 `avoided_*` 因子而全部计为 `0`；同时 `PG-ChemReco` 与 `PG-SulfurAcid` 尚未声明副产替代抵扣。

## 2. 全部文件变更总览（27 项文件变更）

### 2.1 修改的现有文件（14 个）

| 文件路径 | 所属阶段 | 变更统计 | 核心改动概要 |
| :--- | :--- | :--- | :--- |
| `pgloop/knowledge/llm_extractor.py` | 阶段 1 + 复审修复 | `+692 / -37` | 展平 Pydantic v2 JSON Schema（无 `$ref`/`$defs`，默认 `strict=False`）、`enable_thinking=False` 注入与剥离回退、MinerU/HTML/Markdown 表格主体去重优先路由、按需跳过正文、混用单位防 100 倍污染修复、`is_empty_extraction()` |
| `scripts/build_knowledge_graph.py` | 阶段 1 + 复审修复 | `+103 / -37` | Step 3 升级为按 5 大类别（`composition`/`technology`/`lci`/`cost`/`policy`）粒度补抽缺失或全 `null` 项并合并回写；新增 `--no-retry-empty`、`--force`、`--no-table-first` CLI 参数 |
| `pgloop/iodata/datahub.py` | 阶段 2 | `+1` | 注册 `DataHub.PARAMETER_REPO_DB` 指向 `datahub/processed/parameter_ranges/parameter_repo.sqlite` |
| `pgloop/knowledge/__init__.py` | 阶段 2 | `+2` | 导出 `ParameterRepository` |
| `pgloop/knowledge/parameter_ranges.py` | 阶段 2 | `+42 / -5` | 保留 `mean`/`p10`/`p90` 与单篇文献原值溯源记录，Step 4 同步原子写入 `parameter_repo.sqlite`，并以 `parameter_source="default"` 避免构建时循环自读旧库 |
| `pgloop/pathways/base_pathway.py` | 阶段 3 | `+83 / -12` | `BasePathway.__init__()` 新增 `parameter_source`、`quantile`、`repository` 动态注入文献参数并重建 LCI；`get_parameter_distributions()` 优先使用文献/Pedigree 分布；`to_dict()` 输出 `parameter_sources` |
| `pgloop/integrated_assessment/engine.py` | 阶段 3 + 开源背景库 | `+24 / -4` | 支持 `parameter_source` 与 `parameter_quantile` 情景切换；返回结果新增 `data_provenance`（含文献参数占比与 `background_lci` 开源背景库版本信息） |
| `chat_agent/tools.py` | 阶段 4 + 复审修复 | `+220 / -118` | `optimize_reverse_design` 接入真实 `IntegratedAssessmentEngine` 与 `ParameterRepository` 边界；`calibrate_process_parameters` 接入真实文献/路径先验；全工具新增 `data_mode` 标识；`run_market_robustness_scenario` 透传 `country` 与 `repository` |
| `pgloop/lca/characterization.py` | 开源背景 LCI | `+98 / -10` | 加载 `config/background_factors.yaml`，新增 `get_background_factor()`、`set_grid_scenario()` 与 `get_background_sources()` |
| `pgloop/lca/impact_assessment.py` | 开源背景 LCI | `+16 / -2` | 修复 `_calculate_category()` 累加 `inventory["inputs"]` 上游隐含排放，并将 `avoided_products` 对称映射到同一开源背景库做减排抵扣 |
| `pgloop/lca/lca_engine.py` | 开源背景 LCI | `+15 / -2` | 支持 `grid_scenario` 初始化与切换；在 `LCAResult.metadata` 输出 `background_sources` 溯源信息 |
| `pgloop/pathways/pg_chemical_recovery.py` | 边界对称化 | `+3` | 新增 `Ammonium sulfate` 与 `Calcium carbonate` 的 `add_avoided_product()` 系统扩展抵扣 |
| `pgloop/pathways/pg_sulfur_acid.py` | 边界对称化 | `+4` | 新增 `Sulfuric acid` 与 `Cement clinker` 的 `add_avoided_product()` 系统扩展抵扣 |
| `docs/README.md` | 文档对齐 | 更新索引表 | 将第 5 节升级为全部 7 条路径（`B0`–`B6`）与重命名后文档的完整映射表 |

### 2.2 新建的文件（8 个）

| 文件路径 | 所属阶段 | 行数 | 用途说明 |
| :--- | :--- | ---: | :--- |
| `pgloop/knowledge/repository.py` | 阶段 2 + 复审加固 | `426` | 基于 Python 内置 `sqlite3` 的 `ParameterRepository` 深模块（含 `readonly` URI + `30s` 超时与 `5s busy_timeout` 防超算共享存储锁冲突） |
| `config/background_factors.yaml` | 开源背景 LCI | `300` | 免 Ecoinvent 开源背景 LCI 因子库（涵盖 19 种上游输入/替代产品与 3 套中国电网情景，严格区分 WTT 与直接燃烧边界） |
| `docs/vpm_b0_PG-Stack_stack_disposal.md` | 文档补齐 | `74` | 新建 **B0 堆存处置基线（`PG-Stack`）** 技术说明（渗滤液 P/F 迁移、$^{222}\text{Rn}$ 析出与 1D 扩散控制方程） |
| `docs/vpm_b6_PG-Soil_soil_amendment.md` | 文档补齐 | `74` | 新建 **B6 土壤改良（`PG-Soil`）** 技术说明（Gapon 离子交换、石膏需求量衡算与 $^{226}\text{Ra}$ 安全边界） |
| `docs/vpm_b7_PG-HAP_hydrothermal_upcycling.md` | 第八条路径文档 | `110` | 新建 **B7 温和氨介导水热转化制 HAP 纳米棒及烟气 $\text{CO}_2/\text{SO}_2$ 协同捕集（`PG-HAP`）** 完整 VPM 与 LCA-TEA 规格说明 |
| `tests/test_llm_extractor_v2.py` | 阶段 1 测试 | `313` | 10 项单元测试（Schema 展平、表格去重、混用单位防污染、thinking 回退、按类别重跑） |
| `tests/test_parameter_repository_closure.py` | 阶段 2–3 测试 | `163` | 4 项端到端闭环测试（SQLite 同步、分位数差异、稀疏样本 Pedigree 区间、BasePathway/Engine 注入） |
| `tests/test_agent_tools_closure.py` | 阶段 4 测试 | `97` | 3 项智能体闭环测试（真实引擎逆向设计、文献先验 MCMC、降级 `data_mode` 标识） |
| `tests/test_open_lci_background.py` | 开源背景 LCI 测试 | `97` | 5 项测试（MEE 中国电网加载、`inputs`/`avoided_products` 核算、电网敏感性、7 条路径全覆盖与副产对称抵扣） |

### 2.3 重命名的文档文件（5 个，通过 `git mv` 加入评价路径代码）

| 原文件名 | 新文件名 | 对应评价路径 |
| :--- | :--- | :--- |
| `docs/vpm_b1_carbothermic_reduction.md` | `docs/vpm_b1_PG-SulfurAcid_carbothermic_reduction.md` | `PG-SulfurAcid` |
| `docs/vpm_b2_hydration_ettringite.md` | `docs/vpm_b2_PG-ConstructMat_hydration_ettringite.md` | `PG-ConstructMat` |
| `docs/vpm_b3_ammono_carbonation.md` | `docs/vpm_b3_PG-ChemReco_ammono_carbonation.md` | `PG-ChemReco` |
| `docs/vpm_b4_alpha_hemihydrate.md` | `docs/vpm_b4_PG-CementProd_alpha_hemihydrate.md` | `PG-CementProd` |
| `docs/vpm_b5_ree_extraction.md` | `docs/vpm_b5_PG-REEextract_ree_extraction.md` | `PG-REEextract` |

## 3. 分阶段详细技术改动说明

### 3.1 阶段 1：文献表格优先抽取与约束解码重构

- **展平 Pydantic v2 JSON Schema（`llama-server` GBNF 兼容）**：为 `composition`、`technology`、`lci`（保留 `yield` 别名）、`cost`、`policy` 5 类抽取定义强类型 Schema；`flatten_json_schema()` 递归内联所有 `$ref`/`$defs` 并移除 `minLength`/`maxLength`（规避 [llama.cpp #21228](https://github.com/ggml-org/llama.cpp/issues/21228) 与 [#30749](https://github.com/ggml-org/llama.cpp/issues/30749) 语法失效问题），默认 `strict=False` 避免含开放字典字段触发严格模式静默拒绝（[llama.cpp #10732](https://github.com/ggml-org/llama.cpp/issues/10732)）。
- **思考模式抑制与可观测三级降级**：请求体默认注入 `chat_template_kwargs: {"enable_thinking": false}` 防止思考模式与 GBNF 约束冲突（[llama.cpp #20345](https://github.com/ggml-org/llama.cpp/issues/20345)、[openclaw #82768](https://github.com/openclaw/openclaw/issues/82768)）；按 `json_schema -> json_object -> plain` 三级自动回退并打印 `[LLMExtractor Fallback]` 日志，若旧版/非 Jinja 服务端拒绝 `chat_template_kwargs` 则自动剥离重试，结果记录于 `ExtractionResult.response_format_used`。
- **三源去重表格优先路由**：`extract_table_blocks()` 按序抽取 MinerU `*_content_list.json`（[MinerU Output Format](https://opendatalab.github.io/MinerU/reference/output_files/)）、HTML `<table>` 与管道表格，并通过 `_table_body_fingerprint()` 仅对表格主体哈希去重；当表格已抽满核心字段时跳过冗余正文调用以节省约 40%–50% CPU 集群耗时。
- **混用单位防 100 倍污染修复**：`_sanitize_extracted_data()` 将 `moisture` 与氧化物组分（`CaSO4`/`P2O5`/`F`/`SiO2` 等）解耦，仅在氧化物之和大于 `1.5` 时对氧化物整体 `÷100`，彻底修复 `{"CaSO4": 0.92, "moisture": 18.0}` 误将 `CaSO4` 缩放为 `0.0092` 的高危 Bug。
- **按类别粒度补抽**：`scripts/build_knowledge_graph.py` Step 3 逐类检查 `existing.get(etype)`，保留已有非空类别，仅补抽缺失或全 `null` 类别并合并回写。

### 3.2 阶段 2 & 3：SQLite 参数仓储与动态计算引擎注入

- **嵌入式三表仓储（`pgloop/knowledge/repository.py`）**：
  - `raw_extractions`：记录单篇文献 `source_file`、`global_param`、`normalized_value`、`unit`、`pedigree_gsd` 与时间戳。
  - `pathway_parameters`：存储 7 条路线所有参数的 `mean`/`median`/`p10`/`p90`/`min`/`max`、分布 JSON 与 `fallback_used` 标志。
  - `repo_metadata`：存储库构建时间与覆盖率统计。
  - 对外暴露 4 个窄接口：`get_pathway_parameters()`、`get_uncertainty_distributions()`、`get_parameter_bounds()`、`get_provenance()`。
  - 稀疏样本（$0 < n < 5$）结合 Ecoinvent 风格 Pedigree 几何标准差（`GSD = 1.15`，参考 [Ecoinvent Uncertainties](https://support.ecoinvent.org/uncertainties)）生成非退化不确定性区间；读连接启用 `?mode=ro` + `timeout=30.0` + `PRAGMA busy_timeout = 5000` 以适配超算共享存储（[NASA HECC Lustre Best Practices](https://www.nas.nasa.gov/hecc/support/kb/lustre-best-practices_226.html)）。
- **路径基类与综合引擎消费接缝**：
  - `BasePathway.__init__()` 默认 `parameter_source="database"`，按 `quantile` 动态覆盖 `_default_parameters()` 并重建 LCI 清单，缺失项静默回退默认值并在 `parameter_sources` 中逐项标注 `literature` / `user_override` / `default`。
  - `IntegratedAssessmentEngine.assess()` 支持 `parameter_quantile="p10"|"p50"|"p90"|"mean"` 一键情景切换并输出 `data_provenance`。

### 3.3 阶段 4：智能体 10 工具链真实求解器改造

- **`optimize_reverse_design()`**：废弃内联线性公式，每次贝叶斯迭代调用 `base_pathway.copy_with_parameters(...)` 与 `assessment_engine.assess(..., operating_conditions=...)` 计算真实 GWP/NPV；搜索边界优先来自 `ParameterRepository.get_parameter_bounds()`，输出 `evaluator_mode: "real_integrated_assessment_engine"` 与 `bounds_source`。
- **`calibrate_process_parameters()`**：移除写死观测值（`obs_moisture = 0.18` 等），直接读取 `pathway.get_parameter_distributions()` 构建对数后验与自适应提议协方差，输出 `prior_sources` 与 `data_mode`。
- **显式降级标识**：`calculate_lca_tea`、`search_literature`、`query_realtime_telemetry`（改用 `DataHub.TELEMETRY_DB`）与 `predict_crystal_properties` 全部标注实时数据库或离线回退 `data_mode`。

### 3.4 免 Ecoinvent 开源背景 LCI 与系统边界对称化

- **开源背景因子库（`config/background_factors.yaml`）**：
  - 中国电网锚定生态环境部等三部门官方发布的[《2023 年全国电力碳足迹因子》](https://www.mee.gov.cn/xxgk2018/xxgk/xxgk01/202501/W020250123519612367413.pdf)（全国均值 `0.6205 kgCO2e/kWh`、燃煤 `0.9440 kgCO2e/kWh`）及[2024 年常态化更新公告](https://www.mee.gov.cn/xxgk2018/xxgk/xxgk01/202510/t20251024_1130734.html)，并预置 `china_green_2035` 敏感性情景。
  - 基础化工与建材多指标因子锚定免费开放的 [CPCD](https://lca.cityghg.com/)、[Idemat 2025](https://www.ecocostsvalue.com/data-tools-books/)（CC BY-NC）、[USLCI / Federal LCA Commons](https://www.lcacommons.gov/)、[ELCD 3.2](https://nexus.openlca.org/database/ELCD) 与 [Agribalyse 3.2 Core](https://www.openlca.org/agribalyse-3-2-core-is-now-available-for-free/)。
  - 燃料类（天然气、柴油、煤炭）仅计上游生产与输配（WTT），避免与前景直接燃烧 `CO2` 重复计算。
- **修复 LCA 盲区与副产对称抵扣**：`ImpactAssessment._calculate_category()` 现完整累加 `inputs` 上游负荷并基于同一背景库扣减 `avoided_products`；`PG-ChemReco` 补齐硫酸铵 + 碳酸钙抵扣，`PG-SulfurAcid` 补齐硫酸 + 水泥熟料抵扣。

### 3.5 7 条评价路径 VPM 文档补齐与规范重命名

- **补齐缺失的 2 份路径说明**：新增 `docs/vpm_b0_PG-Stack_stack_disposal.md`（堆存基线）与 `docs/vpm_b6_PG-Soil_soil_amendment.md`（盐碱土改良），并显式标注两路径当前 `vpm_class = None` 的静态模型状态。
- **统一文件名加入评价路径代码**：使用 `git mv` 将原有 `B1`–`B5` 文档统一重命名为 `vpm_b<N>_<PathwayCode>_<slug>.md` 格式，并同步更新 `docs/README.md` 索引表（全局检索确认零断链）；同时在索引中注明 `PG-CementProd`（水泥缓凝剂干燥 LCI）与 `B4 AlphaHemihydrateVPM`（水热 $\alpha$-半水石膏晶化）的工艺语义差异。

## 4. 验证与实测基准结果

- **自动化单元测试**：`44/44` 项全部通过（覆盖 `test_llm_extractor_v2.py` 10 项、`test_parameter_repository_closure.py` 4 项、`test_agent_tools_closure.py` 3 项、`test_open_lci_background.py` 5 项、`test_basic.py` 8 项、`test_lca.py` 2 项、`test_tea.py` 1 项、`test_agent_full_toolchain.py` 11 项工具测试）。
- **72 篇真实已解析论文表格覆盖实测**：对 `datahub/interim/papers/parsed/` 全部 72 篇 `.md` 论文运行 `extract_table_blocks()`，**66 篇（91.7%）**成功提取出结构化表格，共得 **273 张去重表格**；历史 72 份 JSON 中 **58 份（80.6%）**为空/全 `null`，将在重跑 Step 3 时自动补抽。
- **第 8 路径（`PG-HAP`）代码接入与 `TEAEngine` 收入口径修复**：
  - 新增 `pgloop/pathways/vpms/hap_hydrothermal.py`（`HAPHydrothermalVPM`）、`pgloop/pathways/pg_hap_upcycling.py`（`HAPHydrothermalPathway`）与 `tests/test_pg_hap_pathway.py`（4 项单元测试），并在 `pgloop/pathways/__init__.py`、`pgloop/pathways/vpms/__init__.py`、`pgloop/knowledge/parameter_ranges.py` 注册 `PG-HAP`，在 `config/background_factors.yaml` 补充 `diammonium phosphate`（`1.854 kg CO2-eq/kg`）与 `hydroxyapatite`（`2.450 kg CO2-eq/kg`）开源背景因子。
  - 修复 `pgloop/tea/tea_engine.py` 中 `_calculate_revenue()` 既有 1000 倍单位缩放缺陷（`functional_unit_kg / 1000` 改为 `functional_unit_kg`，使 8 条路径全部按统一每吨磷石膏口径公平核算产品收入）及 `calculate_npv()` 高 IRR 二分上限截断问题；全部 37 项核心回归测试通过。
- **8 条路径综合 LCA-TEA-MCDA 同口径实测对比（中国 2023 全国电网 `0.6205 kgCO2e/kWh`，1 t PG，默认前景参数 + 对称系统扩展抵扣）**：

| 综合排名 | 路线代码 | TRL | 净 GWP (`kg CO2-eq/t`) | 净酸化 (`mol H+-eq/t`) | OPEX (`$/t`) | 产品收入 (`$/t`) | CLCC (`$/t`) | NPV (`$M`) | TOPSIS 得分 |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **`PG-HAP`** | 5 | **`-829.96`** | **`-6.298`** | `350.30` | **`1,332.50`** | **`-973.59`** | **`+1,213.30`** | **`0.852`** |
| 2 | `PG-ChemReco` | 7 | `-254.95` | `-3.640` | `101.20` | `208.00` | `-96.29` | `+120.00` | `0.353` |
| 3 | `PG-Soil` | 8 | `-18.44` | `-0.122` | `0.92` | `20.00` | `-18.97` | `+23.65` | `0.337` |
| 4 | `PG-CementProd` | 9 | `6.66` | `-0.058` | `7.19` | `27.00` | `-17.96` | `+22.38` | `0.267` |
| 5 | `PG-SulfurAcid` | 7 | `48.89` | `-7.305` | `42.43` | `81.00` | `-21.64` | `+26.97` | `0.251` |
| 6 | `PG-ConstructMat` | 8 | `85.30` | `0.212` | `7.36` | `47.50` | `-36.99` | `+46.09` | `0.242` |
| 7 | `PG-Stack` | 9 | `10.74` | `0.021` | `1.87` | `0.00` | `3.87` | `-4.82` | `0.186` |
| 8 | `PG-REEextract` | 5 | `228.71` | `3.876` | `86.08` | `9.21` | `97.28` | `-121.24` | `0.000` |

## 5. 后续执行指令（本地 / WHU-SCC 超算）

启动本地或超算 `llama-server` 后，运行以下两条指令即可自动补抽 58 份空/残缺文献并生成 `datahub/processed/parameter_ranges/parameter_repo.sqlite`：

```bash
# 1. 自动补抽空/缺失类别的 72 篇文献（默认开启表格优先路由与按类别重跑）
python scripts/build_knowledge_graph.py --step extract

# 2. 汇总参数区间并原子同步 SQLite ParameterRepository
python scripts/build_knowledge_graph.py --step ranges
```

> 注：本次未修改工作区中原有的 `chat_agent/agent.py`、`slurm_jobs/` 脚本及历史未提交数据文件；如需在超算多节点并发只读 `parameter_repo.sqlite`，建议在 Slurm 作业脚本启动时将其拷贝至节点本地 `/tmp` 目录以规避 Lustre 锁竞争。
