"""
Uses Large Language Models to extract structured LCA/TEA data from text.
Calls llama-server's OpenAI-compatible /v1/chat/completions endpoint.
"""

from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

_DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
_DEFAULT_MODEL = "Qwen/Qwen3.8-Flash-Next"


def _read_env_int(*names: str, default: int = 0) -> int:
    """Read first valid integer environment variable."""
    for name in names:
        raw = os.getenv(name)
        if raw is None or str(raw).strip() == "":
            continue
        try:
            return int(raw)
        except ValueError:
            continue
    return default


def _read_env_float(*names: str, default: float = 0.0) -> float:
    """Read first valid float environment variable."""
    for name in names:
        raw = os.getenv(name)
        if raw is None or str(raw).strip() == "":
            continue
        try:
            return float(raw)
        except ValueError:
            continue
    return default


def _read_env_bool(*names: str, default: bool = False) -> bool:
    """Read first valid boolean environment variable."""
    for name in names:
        raw = os.getenv(name)
        if raw is None or str(raw).strip() == "":
            continue
        return str(raw).strip().lower() not in {"0", "false", "off", "no"}
    return default


def _is_local_base_url(url: str) -> bool:
    """Return True when URL host points to localhost."""
    try:
        host = urlparse(url).hostname
    except Exception:
        return False
    return host in {"127.0.0.1", "localhost", "::1"}


def _normalize_timeout(value: float) -> Optional[float]:
    """Treat non-positive timeout as no timeout override."""
    return value if value > 0 else None


@dataclass
class ExtractionResult:
    """Result of LLM extraction."""

    success: bool
    data: Dict[str, Any]
    raw_response: str
    confidence: float
    errors: List[str]
    response_format_used: str = "plain"


# =============================================================================
# Pydantic v2 Schemas (flattened to GBNF-safe JSON Schema for llama-server)
# =============================================================================


class CompositionSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    CaSO4: Optional[float] = Field(default=None, description="Mass fraction (0-1) or wt%")
    P2O5: Optional[float] = Field(default=None, description="Mass fraction (0-1) or wt%")
    F: Optional[float] = Field(default=None, description="Mass fraction (0-1) or wt%")
    SiO2: Optional[float] = Field(default=None, description="Mass fraction (0-1) or wt%")
    Fe2O3: Optional[float] = Field(default=None, description="Mass fraction (0-1) or wt%")
    Al2O3: Optional[float] = Field(default=None, description="Mass fraction (0-1) or wt%")
    MgO: Optional[float] = Field(default=None, description="Mass fraction (0-1) or wt%")
    K2O: Optional[float] = Field(default=None, description="Mass fraction (0-1) or wt%")
    Na2O: Optional[float] = Field(default=None, description="Mass fraction (0-1) or wt%")
    heavy_metals: Optional[Dict[str, float]] = Field(
        default=None, description="Element symbol to concentration (mg/kg)"
    )
    ra226: Optional[float] = Field(default=None, description="Activity concentration (Bq/kg)")
    pH: Optional[float] = Field(default=None, description="pH value")
    moisture: Optional[float] = Field(default=None, description="Moisture mass fraction (0-1)")
    particle_size_d50: Optional[float] = Field(default=None, description="Median particle size (um)")
    whiteness: Optional[float] = Field(default=None, description="Whiteness index")


class TechnologySchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: Optional[str] = None
    description: Optional[str] = None
    type: Optional[str] = None
    trl: Optional[int] = None
    scale_factor: Optional[str] = None
    complexity: Optional[str] = None
    novel_technology: Optional[bool] = None
    input_materials: Optional[List[str]] = None
    output_products: Optional[List[str]] = None
    process_conditions: Optional[Dict[str, Union[str, float, int]]] = None


class ChemicalConsumptionItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    amount: Optional[float] = None
    unit: Optional[str] = None


class EmissionItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    substance: str
    amount: Optional[float] = None
    unit: Optional[str] = None


class SolidWasteItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str
    amount: Optional[float] = None
    unit: Optional[str] = None


class LCISchema(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    functional_unit: Optional[str] = None
    energy_consumption: Optional[Dict[str, Union[str, float, int]]] = None
    chemical_consumption: Optional[List[ChemicalConsumptionItem]] = None
    water_consumption: Optional[Union[str, float]] = None
    emissions_air: Optional[List[EmissionItem]] = None
    emissions_water: Optional[List[EmissionItem]] = None
    solid_waste: Optional[List[SolidWasteItem]] = None
    yield_value: Optional[Union[str, float]] = Field(default=None, alias="yield")


class CostSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    capex: Optional[Union[str, float]] = None
    opex: Optional[Union[str, float]] = None
    revenue: Optional[Union[str, float]] = None
    payback_period: Optional[Union[str, float]] = None
    irr: Optional[Union[str, float]] = None
    npv: Optional[Union[str, float]] = None
    chemical_cost: Optional[Union[str, float]] = None
    energy_cost: Optional[Union[str, float]] = None
    labor_cost: Optional[Union[str, float]] = None


class PolicySchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    subsidy_dependency: Optional[str] = None
    carbon_credits: Optional[str] = None
    regulatory_status: Optional[str] = None
    standards_compliance: Optional[List[str]] = None
    trade_exposure: Optional[str] = None
    market_status: Optional[str] = None


EXTRACTION_SCHEMAS: Dict[str, Type[BaseModel]] = {
    "composition": CompositionSchema,
    "technology": TechnologySchema,
    "lci": LCISchema,
    "cost": CostSchema,
    "policy": PolicySchema,
}

# Strip keywords known to break or bloat llama.cpp json-schema-to-grammar conversion
_UNSUPPORTED_GRAMMAR_KEYS = {"title", "default", "minLength", "maxLength", "examples"}


def flatten_json_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Dereference all `$ref` / `$defs` and strip unsupported JSON Schema keywords
    so llama-server's GBNF grammar compiler handles the schema reliably.
    """
    defs = copy.deepcopy(schema.get("$defs") or schema.get("definitions") or {})

    def _resolve(node: Any, seen: frozenset[str] = frozenset()) -> Any:
        if isinstance(node, list):
            return [_resolve(item, seen) for item in node]
        if not isinstance(node, dict):
            return node

        if "$ref" in node:
            ref_path = str(node["$ref"])
            ref_name = ref_path.rsplit("/", 1)[-1]
            if ref_name in defs and ref_name not in seen:
                resolved = _resolve(copy.deepcopy(defs[ref_name]), seen | {ref_name})
                if "description" in node and isinstance(resolved, dict):
                    resolved.setdefault("description", node["description"])
                return resolved

        cleaned: Dict[str, Any] = {}
        for key, value in node.items():
            if key in ("$defs", "definitions") or key in _UNSUPPORTED_GRAMMAR_KEYS:
                continue
            cleaned[key] = _resolve(value, seen)
        return cleaned

    return _resolve(schema)


def get_flattened_response_format(
    extraction_type: str, strict: bool = False
) -> Optional[Dict[str, Any]]:
    """
    Build an OpenAI/llama-server compatible `json_schema` response_format dict.

    Defaults to `strict=False` because extraction schemas contain optional fields
    and open dictionaries (e.g., heavy_metals, energy_consumption); llama-server
    still compiles the full schema into GBNF grammar without triggering OpenAI
    strict-mode rejection.
    """
    model_cls = EXTRACTION_SCHEMAS.get(extraction_type)
    if model_cls is None:
        return None
    raw_schema = model_cls.model_json_schema(by_alias=True)
    flat_schema = flatten_json_schema(raw_schema)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": f"pg_{extraction_type}_extraction",
            "strict": strict,
            "schema": flat_schema,
        },
    }


# Extraction prompts for different data types
EXTRACTION_PROMPTS = {
    "composition": """
Extract phosphogypsum composition data from the text.
Return JSON with these fields (use null if not found):
- CaSO4: mass fraction (0-1)
- P2O5: mass fraction (0-1)
- F: mass fraction (0-1)
- SiO2: mass fraction (0-1)
- Fe2O3: mass fraction (0-1)
- Al2O3: mass fraction (0-1)
- MgO: mass fraction (0-1)
- K2O: mass fraction (0-1)
- Na2O: mass fraction (0-1)
- heavy_metals: object mapping element (e.g., "As", "Cd", "Cr", "Hg", "Pb") to concentration (mg/kg)
- ra226: activity concentration (Bq/kg)
- pH: value
- moisture: mass fraction (0-1)
- particle_size_d50: microns
- whiteness: index value

Text: {text}
Return ONLY valid JSON.
""",
    "technology": """
Extract treatment technology data aligned with technical risk assessment criteria.
Return JSON with these fields (use null if not found):
- name: technology name
- description: brief description
- type: "purification", "calcination", "crystallization", "granulation", "decomposition", "other"
- trl: estimated Technology Readiness Level (1-9 integer)
- scale_factor: inferred scale relative to lab/pilot
  (e.g., "lab scale", "pilot scale", "industrial", or ratio)
- complexity: "low", "medium", or "high" (based on number of steps/conditions)
- novel_technology: boolean (true if described as novel/innovative/new method)
- input_materials: list of strings
- output_products: list of strings
- process_conditions: object (temp, pressure, residence_time, etc.)

Text: {text}
Return ONLY valid JSON.
""",
    "lci": """
Extract Life Cycle Inventory (LCI) data for environmental impact assessment.
Return JSON with these fields (use null if not found):
- functional_unit: e.g., "1 kg PG", "1 tonne PG"
- energy_consumption: object mapping source
  (electricity, natural_gas, coal, steam) to value_with_unit
- chemical_consumption: list of objects {{ "name": string, "amount": float, "unit": string }}
- water_consumption: value_with_unit
- emissions_air: list of objects {{ "substance": string, "amount": float, "unit": string }}
  (e.g., CO2, SO2, NOx, HF, PM)
- emissions_water: list of objects {{ "substance": string, "amount": float, "unit": string }}
  (e.g., P, F, COD, heavy metals)
- solid_waste: list of objects {{ "type": string, "amount": float, "unit": string }}
- yield: product yield (percentage or mass/mass)

Text: {text}
Return ONLY valid JSON.
""",
    "cost": """
Extract Techno-Economic Analysis (TEA) and cost data.
Return JSON with these fields (use null if not found):
- capex: Capital Expenditure (value + currency + base year)
- opex: Operating Expenditure (value + currency + unit per functional unit)
- revenue: Product selling price/revenue (value + currency + unit)
- payback_period: years
- irr: Internal Rate of Return (%)
- npv: Net Present Value (value + currency)
- chemical_cost: value + currency + unit
- energy_cost: value + currency + unit
- labor_cost: value + currency + unit

Text: {text}
Return ONLY valid JSON.
""",
    "policy": """
Extract policy, regulatory, and market context data for risk assessment.
Return JSON with these fields (use null if not found):
- subsidy_dependency: textual evidence of subsidies, grants, or tax incentives
- carbon_credits: mention of carbon trading, credits, or taxes (ETS)
- regulatory_status: "permitted", "restricted", "banned", or related description
- standards_compliance: list of standards mentioned (e.g., "GB 8978-1996", "ASTM C1398")
- trade_exposure: mention of import/export, international market, or local-only scope
- market_status: "growing", "stable", "declining"

Text: {text}
Return ONLY valid JSON.
""",
}


SECTION_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "composition": (
        "caso4", "p2o5", "xrf", "xrd", "composition", "chemical analysis",
        "moisture", "ra-226", "ra226", "radionuclide", "heavy metal",
        "fluoride", "wt%", "bq/kg", "成分", "放射性", "含水率", "重金属",
    ),
    "technology": (
        "process", "method", "calcination", "leaching", "carbonation",
        "hydrothermal", "temperature", "kiln", "reactor", "trl", "pilot",
        "industrial", "工艺", "煅烧", "浸出", "碳化", "温度",
    ),
    "lci": (
        "lca", "lci", "inventory", "functional unit", "kwh", "mj", "gj",
        "electricity", "steam", "coal", "natural gas", "co2", "so2", "gwp",
        "emission", "water", "yield", "recovery", "生命周期", "清单", "能耗",
        "电耗", "碳排放", "收率", "浸出率",
    ),
    "cost": (
        "tea", "cost", "capex", "opex", "npv", "irr", "payback", "usd",
        "cny", "rmb", "eur", "price", "revenue", "profit", "economic",
        "investment", "成本", "投资", "收益", "净现值", "回收期", "经济",
    ),
    "policy": (
        "policy", "regulation", "standard", "subsidy", "tax", "carbon",
        "ets", "epa", "gb ", "astm", "directive", "market", "政策", "标准",
        "补贴", "法规", "碳税",
    ),
}

_HTML_TABLE_RE = re.compile(r"<table[\s\S]*?</table>", flags=re.IGNORECASE)
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")


def _extract_mineru_content_list_tables(document_path: Optional[Path]) -> List[str]:
    """Load structured table blocks from sibling MinerU `*_content_list.json` if present."""
    if document_path is None:
        return []
    candidates = sorted(document_path.parent.glob("*_content_list.json"))
    tables: List[str] = []
    for cl_path in candidates:
        try:
            with open(cl_path, "r", encoding="utf-8") as f:
                items = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(items, list):
            continue
        for idx, item in enumerate(items, 1):
            if not isinstance(item, dict) or item.get("type") != "table":
                continue
            caption = item.get("table_caption") or []
            caption_str = (
                " ".join(str(c).strip() for c in caption if c)
                if isinstance(caption, list)
                else str(caption).strip()
            )
            body = str(item.get("table_body") or "").strip()
            footnote = item.get("table_footnote") or []
            footnote_str = (
                " ".join(str(fn).strip() for fn in footnote if fn)
                if isinstance(footnote, list)
                else str(footnote).strip()
            )
            if not body:
                continue
            parts = [f"[Table {idx}]"]
            if caption_str:
                parts.append(f"Caption: {caption_str}")
            parts.append(body)
            if footnote_str:
                parts.append(f"Footnote: {footnote_str}")
            tables.append("\n".join(parts))
    return tables


def _table_body_fingerprint(raw_block: str) -> str:
    """Hash the core table body (HTML <table> or pipe rows) so MinerU JSON and Markdown tables dedup cleanly."""
    html_match = _HTML_TABLE_RE.search(raw_block)
    if html_match:
        core = html_match.group(0)
    else:
        pipe_lines = [ln for ln in raw_block.splitlines() if "|" in ln]
        core = "\n".join(pipe_lines) if pipe_lines else raw_block
    return re.sub(r"\s+", "", core).lower()[:240]


def extract_table_blocks(markdown_text: str, document_path: Optional[Path] = None) -> List[str]:
    """
    Extract table blocks with captions using a table-first strategy:
    1. MinerU `*_content_list.json` table entries
    2. HTML `<table>...</table>` blocks in Markdown
    3. Pipe-delimited Markdown tables
    """
    blocks: List[str] = []
    seen_fingerprints: set[str] = set()

    def _add_block(raw_block: str) -> None:
        fp = _table_body_fingerprint(raw_block)
        if fp and fp not in seen_fingerprints:
            seen_fingerprints.add(fp)
            blocks.append(raw_block.strip())

    for tbl in _extract_mineru_content_list_tables(document_path):
        _add_block(tbl)

    for match in _HTML_TABLE_RE.finditer(markdown_text):
        prefix_lines = [
            ln.strip() for ln in markdown_text[: match.start()].splitlines() if ln.strip()
        ]
        context = "\n".join(prefix_lines[-2:]) if prefix_lines else ""
        tbl_html = match.group(0).strip()
        _add_block(f"{context}\n{tbl_html}" if context else tbl_html)

    lines = markdown_text.splitlines()
    i = 0
    while i < len(lines) - 1:
        if "|" in lines[i] and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            start = i
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                j += 1
            ctx_lines: List[str] = []
            k = start - 1
            while k >= 0 and len(ctx_lines) < 2:
                stripped = lines[k].strip()
                if stripped and not stripped.startswith("|"):
                    ctx_lines.append(stripped)
                k -= 1
            ctx_lines.reverse()
            _add_block("\n".join(ctx_lines + lines[start:j]))
            i = j
        else:
            i += 1

    return blocks


def extract_relevant_body_sections(
    markdown_text: str,
    extraction_type: str,
    max_chars: int = 12000,
) -> str:
    """Select high-signal body sections for `extraction_type` to avoid long-context dilution."""
    body_only = _HTML_TABLE_RE.sub("\n[TABLE OMITTED]\n", markdown_text)
    if len(body_only) <= max_chars:
        return body_only

    keywords = SECTION_KEYWORDS.get(extraction_type, ())
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", body_only) if p.strip()]
    if not paragraphs:
        return body_only[:max_chars]

    selected_indices: set[int] = set()
    budget = 0
    for idx, para in enumerate(paragraphs[:4]):
        if budget + len(para) <= 1800:
            selected_indices.add(idx)
            budget += len(para) + 2

    scored: List[Tuple[int, int]] = []
    for idx, para in enumerate(paragraphs):
        if idx in selected_indices:
            continue
        lower = para.lower()
        hits = sum(1 for kw in keywords if kw in lower)
        if re.search(r"\d+(?:\.\d+)?\s*(?:%|wt%|kwh|mj|gj|usd|bq/kg|mg/kg|°c|t\b)", lower):
            hits += 2
        if hits > 0:
            scored.append((hits, idx))

    scored.sort(key=lambda x: (-x[0], x[1]))
    for _, idx in scored:
        para_len = len(paragraphs[idx]) + 2
        if budget + para_len > max_chars:
            continue
        selected_indices.add(idx)
        budget += para_len
        if budget >= max_chars * 0.95:
            break

    return "\n\n".join(paragraphs[i] for i in sorted(selected_indices))


def _is_populated_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set)):
        return any(_is_populated_value(v) for v in value)
    if isinstance(value, dict):
        return any(_is_populated_value(v) for v in value.values())
    return True


def merge_extracted_records(primary: Dict[str, Any], secondary: Dict[str, Any]) -> Dict[str, Any]:
    """Merge records preferring non-null values from `primary` (table-first) over `secondary`."""
    merged: Dict[str, Any] = copy.deepcopy(primary)
    for key, sec_val in secondary.items():
        if not _is_populated_value(sec_val):
            continue
        prim_val = merged.get(key)
        if not _is_populated_value(prim_val):
            merged[key] = copy.deepcopy(sec_val)
        elif isinstance(prim_val, dict) and isinstance(sec_val, dict):
            for sub_k, sub_v in sec_val.items():
                if _is_populated_value(sub_v) and not _is_populated_value(prim_val.get(sub_k)):
                    prim_val[sub_k] = copy.deepcopy(sub_v)
    return merged


def count_populated_fields(data: Any) -> int:
    """Count leaf fields with meaningful non-null values (excluding boilerplate functional_unit)."""
    if not isinstance(data, dict):
        return 1 if _is_populated_value(data) else 0
    count = 0
    for key, val in data.items():
        if key == "functional_unit" and isinstance(val, str):
            continue
        if isinstance(val, dict):
            count += count_populated_fields(val)
        elif _is_populated_value(val):
            count += 1
    return count


def is_empty_extraction(extracted_doc: Any) -> bool:
    """Return True if a saved `*_extracted.json` payload is `{}` or all-null/boilerplate-only."""
    if not isinstance(extracted_doc, dict) or not extracted_doc:
        return True
    return count_populated_fields(extracted_doc) == 0


def _sanitize_extracted_data(extraction_type: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate against Pydantic schema (softly) and normalize wt% -> mass fraction safely."""
    if not isinstance(data, dict):
        return {}
    model_cls = EXTRACTION_SCHEMAS.get(extraction_type)
    if model_cls is not None:
        try:
            data = model_cls.model_validate(data).model_dump(by_alias=True)
        except Exception:
            pass

    if extraction_type == "composition":
        # Handle oxides jointly only when their sum indicates a wt% table (> 1.5),
        # preventing a wt% moisture value from scaling already-normalized 0-1 oxides.
        oxide_keys = ("CaSO4", "P2O5", "F", "SiO2", "Fe2O3", "Al2O3", "MgO", "K2O", "Na2O")
        valid_oxides = [
            data[k]
            for k in oxide_keys
            if isinstance(data.get(k), (int, float)) and 0.0 <= data[k] <= 100.0
        ]
        oxides_in_wt_percent = sum(valid_oxides) > 1.5
        for key in oxide_keys:
            val = data.get(key)
            if isinstance(val, (int, float)):
                if val < 0 or val > 100.0:
                    data[key] = None
                elif oxides_in_wt_percent or val > 1.0:
                    data[key] = round(val / 100.0, 6)

        # Normalize moisture independently
        m_val = data.get("moisture")
        if isinstance(m_val, (int, float)):
            if m_val < 0 or m_val > 100.0:
                data["moisture"] = None
            elif m_val > 1.0:
                data["moisture"] = round(m_val / 100.0, 6)
    return data


class LLMExtractor:
    """
    Extracts structured data from text using LLMs.

    Uses llama-server's OpenAI-compatible Chat Completions API with flattened
    Pydantic JSON Schema constrained decoding and table-first document routing.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.model = model or os.getenv("LLM_MODEL", _DEFAULT_MODEL)
        self.base_url = base_url or os.getenv("LLM_BASE_URL", _DEFAULT_BASE_URL)
        self.api_key = api_key or os.getenv("LLM_API_KEY", "sk-no-key-required")
        self.llm_timeout = _normalize_timeout(_read_env_float("LLM_TIMEOUT", default=180.0))
        default_trust_env = not _is_local_base_url(self.base_url)
        self.llm_trust_env = _read_env_bool("LLM_TRUST_ENV", default=default_trust_env)
        self.llm_context_length = _read_env_int("LLM_CONTEXT_LENGTH", default=0)
        self.prefer_json_mode = os.getenv("LLM_JSON_MODE", "1").lower() not in {"0", "false", "off"}
        self.prefer_json_schema = _read_env_bool("LLM_JSON_SCHEMA", default=True)
        self.disable_thinking_for_extraction = _read_env_bool(
            "LLM_DISABLE_THINKING_FOR_EXTRACTION", default=True
        )
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import DefaultHttpxClient, OpenAI

            client_kwargs: Dict[str, Any] = {"base_url": self.base_url, "api_key": self.api_key}
            http_client_kwargs: Dict[str, Any] = {"trust_env": self.llm_trust_env}
            if self.llm_timeout is not None:
                client_kwargs["timeout"] = self.llm_timeout
                http_client_kwargs["timeout"] = self.llm_timeout
            try:
                client_kwargs["http_client"] = DefaultHttpxClient(**http_client_kwargs)
            except TypeError:
                pass
            self._client = OpenAI(**client_kwargs)
        return self._client

    def _build_extra_body(
        self, existing: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        """Attach context hints and disable thinking mode during grammar-constrained extraction."""
        extra_body: Dict[str, Any] = dict(existing or {})
        if self.llm_context_length > 0:
            options = dict(extra_body.get("options") or {})
            options.setdefault("num_ctx", self.llm_context_length)
            extra_body["options"] = options
        if self.disable_thinking_for_extraction:
            chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
            chat_template_kwargs.setdefault("enable_thinking", False)
            extra_body["chat_template_kwargs"] = chat_template_kwargs
        return extra_body or None

    def extract(
        self, text: str, extraction_type: str, custom_prompt: Optional[str] = None
    ) -> ExtractionResult:
        if extraction_type not in EXTRACTION_PROMPTS and not custom_prompt:
            raise ValueError(f"Unknown extraction type: {extraction_type}")

        prompt = custom_prompt or EXTRACTION_PROMPTS[extraction_type]
        prompt = prompt.format(text=text)

        try:
            client = self._get_client()
            request_kwargs: Dict[str, Any] = dict(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a data extraction assistant specialized in Life Cycle "
                            "Assessment and Techno-Economic Analysis of phosphogypsum "
                            "treatment. Extract structured data accurately. "
                            "Return only a valid JSON object matching the schema. "
                            "No markdown, no explanations."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=2000,
            )
            extra_body = self._build_extra_body()
            if extra_body:
                request_kwargs["extra_body"] = extra_body

            # Tiered response_format: flattened json_schema -> json_object -> plain
            # If chat_template_kwargs is rejected by an older/non-jinja server, retry without it.
            response_formats: List[Tuple[str, Optional[Dict[str, Any]]]] = []
            if self.prefer_json_mode:
                if self.prefer_json_schema and not custom_prompt:
                    schema_fmt = get_flattened_response_format(extraction_type)
                    if schema_fmt is not None:
                        response_formats.append(("json_schema", schema_fmt))
                response_formats.append(("json_object", {"type": "json_object"}))
            response_formats.append(("plain", None))

            extra_body_variants: List[Tuple[str, Optional[Dict[str, Any]]]] = [("", extra_body)]
            if extra_body and "chat_template_kwargs" in extra_body:
                stripped_extra = {k: v for k, v in extra_body.items() if k != "chat_template_kwargs"}
                extra_body_variants.append(("_no_thinking_kwarg", stripped_extra or None))

            response = None
            format_used = "plain"
            last_exc: Optional[Exception] = None
            for variant_suffix, eb in extra_body_variants:
                for fmt_name, fmt in response_formats:
                    attempt_kwargs = dict(request_kwargs)
                    attempt_kwargs.pop("extra_body", None)
                    if eb:
                        attempt_kwargs["extra_body"] = eb
                    if fmt is not None:
                        attempt_kwargs["response_format"] = fmt
                    try:
                        response = client.chat.completions.create(**attempt_kwargs)
                        format_used = f"{fmt_name}{variant_suffix}"
                        break
                    except Exception as exc:
                        last_exc = exc
                        print(
                            f"[LLMExtractor Fallback] {extraction_type} failed with "
                            f"{fmt_name}{variant_suffix}: {exc}"
                        )
                        continue
                if response is not None:
                    break

            if response is None:
                raise last_exc or RuntimeError("LLM completion failed")

            raw_response = response.choices[0].message.content or ""
            data, errors = self._parse_json_response(raw_response)
            if not errors:
                data = _sanitize_extracted_data(extraction_type, data)

            populated = count_populated_fields(data)
            confidence = (
                0.85
                if (len(errors) == 0 and populated > 0)
                else (0.5 if len(errors) == 0 else 0.2)
            )

            return ExtractionResult(
                success=len(errors) == 0,
                data=data,
                raw_response=raw_response,
                confidence=confidence,
                errors=errors,
                response_format_used=format_used,
            )

        except Exception as e:
            return ExtractionResult(
                success=False, data={}, raw_response="", confidence=0.0, errors=[str(e)]
            )

    def _parse_json_response(self, response: str) -> tuple[Dict, List[str]]:
        """Parse JSON from LLM response with robust multi-stage fallbacks."""
        errors: List[str] = []
        if not response or not response.strip():
            errors.append("Empty response from LLM")
            return {}, errors

        cleaned_response = re.sub(r"<think>[\s\S]*?</think>", "", response).strip()
        if not cleaned_response:
            cleaned_response = response

        try:
            data = json.loads(cleaned_response, strict=False)
            if isinstance(data, dict):
                return data, errors
        except (json.JSONDecodeError, TypeError):
            pass

        json_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", cleaned_response)
        if json_match:
            try:
                data = json.loads(json_match.group(1).strip(), strict=False)
                if isinstance(data, dict):
                    return data, errors
            except (json.JSONDecodeError, TypeError):
                pass

        first_brace = cleaned_response.find("{")
        last_brace = cleaned_response.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidate = cleaned_response[first_brace : last_brace + 1].strip()
            try:
                data = json.loads(candidate, strict=False)
                if isinstance(data, dict):
                    return data, errors
            except (json.JSONDecodeError, TypeError):
                cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
                try:
                    data = json.loads(cleaned, strict=False)
                    if isinstance(data, dict):
                        return data, errors
                except (json.JSONDecodeError, TypeError):
                    pass

        if first_brace != -1:
            candidate = cleaned_response[first_brace:].strip()
            cleaned = re.sub(r",\s*$", "", candidate)
            open_braces = cleaned.count("{") - cleaned.count("}")
            open_brackets = cleaned.count("[") - cleaned.count("]")
            if open_brackets > 0 or open_braces > 0:
                repaired = cleaned + ("]" * max(0, open_brackets)) + ("}" * max(0, open_braces))
                repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
                try:
                    data = json.loads(repaired, strict=False)
                    if isinstance(data, dict):
                        return data, errors
                except (json.JSONDecodeError, TypeError):
                    pass

        errors.append("Failed to parse JSON from LLM response")
        return {}, errors

    @staticmethod
    def _strip_references(text: str) -> str:
        """Strip references/bibliography section from end of paper to avoid context overflow."""
        patterns = [
            r"\n#{1,3}\s*(?:References|REFERENCES|References and Notes|Bibliography|参考文献)[\s\S]*$",
            r"\n(?:\*\*References\*\*|\*\*REFERENCES\*\*|References\s*\n===+)[\s\S]*$",
        ]
        for pat in patterns:
            match = re.search(pat, text, flags=re.IGNORECASE)
            if match and match.start() > len(text) * 0.4:
                return text[: match.start()].strip()
        return text

    @staticmethod
    def _is_table_result_sufficient(ext_type: str, data: Dict[str, Any]) -> bool:
        """Return True when table extraction already captured sufficient core fields to skip body pass."""
        populated = count_populated_fields(data)
        if ext_type == "composition":
            return data.get("CaSO4") is not None and data.get("moisture") is not None and populated >= 4
        return populated >= 4

    def extract_from_document(
        self,
        document_path: Union[str, Path],
        extraction_types: Optional[List[str]] = None,
        table_first: bool = True,
        max_table_chars: int = 12000,
        max_body_chars: int = 12000,
        skip_body_if_table_sufficient: bool = True,
    ) -> Dict[str, ExtractionResult]:
        """
        Extract multiple data types from a scientific document.

        When `table_first=True` (default):
        1. Extracts deduplicated table blocks (MinerU content_list.json, HTML tables, Markdown tables).
        2. Runs high-precision table extraction first for quantitative types.
        3. Runs keyword-routed body extraction only when core fields remain missing, merging without overwriting table values.
        """
        document_path = Path(document_path)

        with open(document_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        text = self._strip_references(raw_text)
        types = extraction_types or list(EXTRACTION_PROMPTS.keys())

        if not table_first:
            return {ext_type: self.extract(text, ext_type) for ext_type in types}

        table_blocks = extract_table_blocks(text, document_path=document_path)
        table_context = "\n\n".join(table_blocks)[:max_table_chars] if table_blocks else ""

        results: Dict[str, ExtractionResult] = {}
        table_priority_types = {"composition", "lci", "cost", "technology"}

        for ext_type in types:
            table_res: Optional[ExtractionResult] = None
            if table_context and ext_type in table_priority_types:
                table_res = self.extract(table_context, ext_type)
                if (
                    skip_body_if_table_sufficient
                    and table_res.success
                    and self._is_table_result_sufficient(ext_type, table_res.data)
                ):
                    results[ext_type] = table_res
                    continue

            body_context = extract_relevant_body_sections(text, ext_type, max_chars=max_body_chars)
            body_res = self.extract(body_context, ext_type)

            if table_res is not None and table_res.success and body_res.success:
                merged = merge_extracted_records(table_res.data, body_res.data)
                merged = _sanitize_extracted_data(ext_type, merged)
                results[ext_type] = ExtractionResult(
                    success=True,
                    data=merged,
                    raw_response=table_res.raw_response or body_res.raw_response,
                    confidence=max(table_res.confidence, body_res.confidence),
                    errors=[],
                    response_format_used=table_res.response_format_used,
                )
            elif table_res is not None and table_res.success:
                results[ext_type] = table_res
            else:
                results[ext_type] = body_res

        return results

    def batch_extract(self, texts: List[str], extraction_type: str) -> List[ExtractionResult]:
        """Extract from multiple texts."""
        return [self.extract(text, extraction_type) for text in texts]
