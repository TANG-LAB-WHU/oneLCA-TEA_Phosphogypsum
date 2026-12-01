"""
Unit tests for upgraded LLMExtractor (table-first routing, flattened Pydantic
JSON Schema for llama-server GBNF, thinking suppression, and empty-JSON retry).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pgloop.knowledge.llm_extractor import (
    EXTRACTION_SCHEMAS,
    LLMExtractor,
    count_populated_fields,
    extract_relevant_body_sections,
    extract_table_blocks,
    flatten_json_schema,
    get_flattened_response_format,
    is_empty_extraction,
    merge_extracted_records,
)


def _has_forbidden_keys(node, forbidden=("$ref", "$defs", "definitions", "minLength", "maxLength")) -> bool:
    if isinstance(node, list):
        return any(_has_forbidden_keys(item, forbidden) for item in node)
    if isinstance(node, dict):
        for k, v in node.items():
            if k in forbidden:
                return True
            if _has_forbidden_keys(v, forbidden):
                return True
    return False


def test_flattened_json_schemas_have_no_refs_or_defs():
    """All 5 extraction schemas must flatten cleanly with zero $ref/$defs for llama-server."""
    for ext_type in EXTRACTION_SCHEMAS:
        fmt = get_flattened_response_format(ext_type)
        assert fmt is not None
        assert fmt["type"] == "json_schema"
        schema = fmt["json_schema"]["schema"]
        assert not _has_forbidden_keys(schema), f"{ext_type} schema still contains $ref/$defs"

    # LCI schema must expose `yield` alias
    lci_props = get_flattened_response_format("lci")["json_schema"]["schema"]["properties"]
    assert "yield" in lci_props


def test_extract_table_blocks_from_markdown_html_and_mineru(tmp_path: Path):
    """Table-first extractor should capture MinerU content_list.json, HTML, and Markdown tables."""
    md_file = tmp_path / "paper.md"
    md_text = (
        "# Phosphogypsum Cement Study\n\n"
        "Table 1. Chemical composition of raw PG (wt%)\n"
        "| Oxide | Value |\n"
        "| --- | --- |\n"
        "| CaSO4 | 92.4 |\n"
        "| P2O5 | 1.1 |\n\n"
        "Table 2. Energy balance\n"
        "<table><tr><th>Item</th><th>Value</th></tr><tr><td>Electricity</td><td>22 kWh/t</td></tr></table>\n"
    )
    md_file.write_text(md_text, encoding="utf-8")

    cl_file = tmp_path / "paper_content_list.json"
    cl_file.write_text(
        json.dumps(
            [
                {
                    "type": "table",
                    "table_caption": ["Table 3. TEA Summary"],
                    "table_body": "<table><tr><td>OPEX</td><td>14.5 USD/t</td></tr></table>",
                    "table_footnote": ["Basis: 1 tonne PG"],
                }
            ]
        ),
        encoding="utf-8",
    )

    blocks = extract_table_blocks(md_text, document_path=md_file)
    assert len(blocks) == 3
    joined = "\n".join(blocks)
    assert "CaSO4" in joined
    assert "22 kWh/t" in joined
    assert "14.5 USD/t" in joined


def test_extract_sends_flattened_schema_and_disables_thinking():
    """LLMExtractor.extract should send flattened json_schema + enable_thinking=False and fallback cleanly."""
    extractor = LLMExtractor(model="qwen-test", base_url="http://127.0.0.1:11434/v1")

    captured_calls = []

    def fake_create(**kwargs):
        captured_calls.append(kwargs)
        # Simulate server rejecting json_schema on first call, accepting json_object on second
        if kwargs.get("response_format", {}).get("type") == "json_schema":
            raise RuntimeError("json_schema unsupported")
        content = json.dumps({"CaSO4": 93.2, "P2O5": 0.85, "ra226": 420.0})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = fake_create
    extractor._client = fake_client

    res = extractor.extract("CaSO4 is 93.2 wt%, P2O5 is 0.85 wt%, Ra-226 is 420 Bq/kg.", "composition")
    assert res.success is True
    assert len(captured_calls) == 2
    assert captured_calls[0]["response_format"]["type"] == "json_schema"
    assert captured_calls[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert captured_calls[1]["response_format"]["type"] == "json_object"
    # wt% automatically normalized to mass fraction
    assert pytest.approx(res.data["CaSO4"], rel=1e-4) == 0.932
    assert pytest.approx(res.data["P2O5"], rel=1e-4) == 0.0085
    assert res.data["ra226"] == 420.0


def test_extract_from_document_table_first_priority_merge(tmp_path: Path):
    """Table-first values must take precedence while missing fields are filled from body text."""
    md_file = tmp_path / "sample.md"
    md_file.write_text(
        "# Study\n\n"
        "Table 1. XRF composition\n"
        "| Component | wt% |\n"
        "| --- | --- |\n"
        "| CaSO4 | 94.0 |\n\n"
        "The moisture content measured in the laboratory was 18%.\n",
        encoding="utf-8",
    )

    extractor = LLMExtractor(model="qwen-test", base_url="http://127.0.0.1:11434/v1")
    responses = [
        json.dumps({"CaSO4": 0.94, "moisture": None}),
        json.dumps({"CaSO4": 0.90, "moisture": 0.18}),
    ]
    call_idx = {"n": 0}

    def fake_create(**kwargs):
        content = responses[call_idx["n"]]
        call_idx["n"] += 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = fake_create
    extractor._client = fake_client

    results = extractor.extract_from_document(md_file, extraction_types=["composition"], table_first=True)
    comp = results["composition"].data
    assert comp["CaSO4"] == 0.94  # table value preserved over body value
    assert comp["moisture"] == 0.18  # missing field filled from body


def test_is_empty_extraction_detects_empty_and_all_null_payloads():
    """Empty dicts and all-null / boilerplate-only JSONs must be flagged for retry."""
    assert is_empty_extraction({}) is True
    assert is_empty_extraction(
        {
            "composition": {"CaSO4": None, "P2O5": None},
            "lci": {"functional_unit": "1 tonne PG", "energy_consumption": None, "yield": None},
            "cost": {"capex": None, "opex": None},
        }
    ) is True
    assert is_empty_extraction({"composition": {"CaSO4": 0.92}}) is False
    assert count_populated_fields({"composition": {"CaSO4": 0.92, "P2O5": None}}) == 1


def test_step3_retries_empty_json_files(tmp_path: Path, monkeypatch):
    """step3_extract_structured_data(retry_empty=True) must re-extract empty/all-null JSONs."""
    import scripts.build_knowledge_graph as bkg

    parsed_dir = tmp_path / "parsed"
    extracted_dir = tmp_path / "extracted"
    parsed_dir.mkdir()
    extracted_dir.mkdir()

    (parsed_dir / "paper1.md").write_text("# Paper 1\nCaSO4 92%", encoding="utf-8")
    (parsed_dir / "paper2.md").write_text("# Paper 2\nCaSO4 95%", encoding="utf-8")

    # paper1 has an empty JSON from a failed run; paper2 already has real data
    (extracted_dir / "paper1_extracted.json").write_text("{}", encoding="utf-8")
    (extracted_dir / "paper2_extracted.json").write_text(
        json.dumps({"composition": {"CaSO4": 0.95}}), encoding="utf-8"
    )

    extracted_paths = []

    class DummyExtractor:
        model = "dummy-model"

        def extract_from_document(self, md_path, extraction_types=None, table_first=True):
            extracted_paths.append(Path(md_path).name)
            return {
                "composition": SimpleNamespace(
                    success=True, data={"CaSO4": 0.92}, errors=[]
                )
            }

    monkeypatch.setattr(bkg, "PARSED_DIR", parsed_dir)
    monkeypatch.setattr(bkg, "EXTRACTED_DIR", extracted_dir)
    monkeypatch.setattr(bkg, "LLMExtractor", DummyExtractor)

    bkg.step3_extract_structured_data(retry_empty=True, force=False, table_first=True)
    # paper1 was empty ({}) and paper2 only had composition (missing technology/lci/cost/policy)
    assert extracted_paths == ["paper1.md", "paper2.md"]
    saved1 = json.loads((extracted_dir / "paper1_extracted.json").read_text(encoding="utf-8"))
    assert saved1["composition"]["CaSO4"] == 0.92


def test_mixed_unit_composition_sanitization_does_not_corrupt_oxides():
    """A wt% moisture (18.0) must NOT divide already-normalized 0-1 oxides by 100."""
    from pgloop.knowledge.llm_extractor import _sanitize_extracted_data

    mixed = {"CaSO4": 0.92, "P2O5": 0.012, "moisture": 18.0}
    sanitized = _sanitize_extracted_data("composition", dict(mixed))
    assert pytest.approx(sanitized["CaSO4"], rel=1e-4) == 0.92
    assert pytest.approx(sanitized["P2O5"], rel=1e-4) == 0.012
    assert pytest.approx(sanitized["moisture"], rel=1e-4) == 0.18

    # Meanwhile a full wt% oxide table (sum > 1.5) scales all oxides consistently
    wt_table = {"CaSO4": 93.2, "P2O5": 0.85, "F": 0.6, "moisture": 15.0}
    sanitized_wt = _sanitize_extracted_data("composition", dict(wt_table))
    assert pytest.approx(sanitized_wt["CaSO4"], rel=1e-4) == 0.932
    assert pytest.approx(sanitized_wt["P2O5"], rel=1e-4) == 0.0085
    assert pytest.approx(sanitized_wt["F"], rel=1e-4) == 0.006
    assert pytest.approx(sanitized_wt["moisture"], rel=1e-4) == 0.15


def test_mineru_and_markdown_duplicate_tables_deduplicated(tmp_path: Path):
    """Identical HTML tables in MinerU content_list.json and .md must only appear once."""
    html_tbl = "<table><tr><th>Item</th><th>Value</th></tr><tr><td>CaSO4</td><td>92%</td></tr></table>"
    md_file = tmp_path / "dup.md"
    md_file.write_text(f"Table 1. Composition\n{html_tbl}\n", encoding="utf-8")
    (tmp_path / "dup_content_list.json").write_text(
        json.dumps([{"type": "table", "table_caption": ["Table 1"], "table_body": html_tbl}]),
        encoding="utf-8",
    )
    blocks = extract_table_blocks(md_file.read_text(encoding="utf-8"), document_path=md_file)
    assert len(blocks) == 1


def test_chat_template_kwargs_fallback_and_sufficient_table_skip(tmp_path: Path):
    """Older servers rejecting chat_template_kwargs should recover cleanly, and rich tables skip body pass."""
    extractor = LLMExtractor(model="qwen-test", base_url="http://127.0.0.1:11434/v1")

    def fake_create(**kwargs):
        if "chat_template_kwargs" in (kwargs.get("extra_body") or {}):
            raise RuntimeError("unknown field chat_template_kwargs")
        content = json.dumps({"CaSO4": 0.93, "P2O5": 0.01, "F": 0.005, "moisture": 0.16})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = fake_create
    extractor._client = fake_client

    md_file = tmp_path / "rich.md"
    md_file.write_text(
        "Table 1\n| Oxide | wt% |\n| --- | --- |\n| CaSO4 | 93 |\n\nLong body text...",
        encoding="utf-8",
    )
    results = extractor.extract_from_document(md_file, extraction_types=["composition"], table_first=True)
    res = results["composition"]
    assert res.success is True
    assert res.response_format_used == "json_schema_no_thinking_kwarg"
    # Table had >= 4 populated fields including CaSO4 + moisture -> body call skipped (only 1 extract() call)
    assert res.data["CaSO4"] == 0.93
    assert res.data["moisture"] == 0.16


def test_step3_per_category_retry_preserves_existing_and_fills_missing(tmp_path: Path, monkeypatch):
    """Partial JSONs (e.g., only cost populated) must preserve cost and only retry missing categories."""
    import scripts.build_knowledge_graph as bkg

    parsed_dir = tmp_path / "parsed"
    extracted_dir = tmp_path / "extracted"
    parsed_dir.mkdir()
    extracted_dir.mkdir()

    (parsed_dir / "partial.md").write_text("# Partial\nCaSO4 91%", encoding="utf-8")
    (extracted_dir / "partial_extracted.json").write_text(
        json.dumps({"cost": {"opex": "12 USD/t"}}), encoding="utf-8"
    )

    requested_types = []

    class DummyExtractor:
        model = "dummy-model"

        def extract_from_document(self, md_path, extraction_types=None, table_first=True):
            requested_types.extend(extraction_types or [])
            return {
                t: SimpleNamespace(
                    success=True,
                    data={"CaSO4": 0.91} if t == "composition" else {},
                    errors=[],
                    response_format_used="json_schema",
                )
                for t in (extraction_types or [])
            }

    monkeypatch.setattr(bkg, "PARSED_DIR", parsed_dir)
    monkeypatch.setattr(bkg, "EXTRACTED_DIR", extracted_dir)
    monkeypatch.setattr(bkg, "LLMExtractor", DummyExtractor)

    bkg.step3_extract_structured_data(retry_empty=True, force=False, table_first=True)
    assert "cost" not in requested_types
    assert set(requested_types) == {"composition", "technology", "lci", "policy"}
    saved = json.loads((extracted_dir / "partial_extracted.json").read_text(encoding="utf-8"))
    assert saved["cost"]["opex"] == "12 USD/t"
    assert saved["composition"]["CaSO4"] == 0.91
