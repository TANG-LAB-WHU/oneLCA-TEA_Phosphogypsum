"""
This script processes PDF papers and builds a knowledge graph for PG-LCA-TEA.

Workflow:
1. Parse PDFs from datahub/raw/papers/unparsed/ → datahub/interim/papers/parsed/
2. Build LightRAG index (Graph + Vector) in datahub/processed/lightrag_db/
3. Extract structured data using OpenAI-compatible LLM (e.g. llama-server)
4. Build parameter ranges from extracted JSON in datahub/processed/parameter_ranges/
5. Construct knowledge graph in datahub/processed/knowledge_graph/

Usage:
    python scripts/build_knowledge_graph.py --step all
    python scripts/build_knowledge_graph.py --step parse
    python scripts/build_knowledge_graph.py --step index
    python scripts/build_knowledge_graph.py --step extract
    python scripts/build_knowledge_graph.py --step ranges
    python scripts/build_knowledge_graph.py --step build
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

from pgloop.iodata import IngestionRegistry, PDFParser  # noqa: E402
from pgloop.knowledge import LightRAGEngine, LLMExtractor, PhosphogypsumKG  # noqa: E402
from pgloop.knowledge.llm_extractor import count_populated_fields, is_empty_extraction  # noqa: E402
from pgloop.knowledge.parameter_ranges import build_parameter_ranges_from_extracted  # noqa: E402

# Optional RAGAnything support
try:
    from pgloop.knowledge import RAGANYTHING_AVAILABLE, RAGAnythingEngine
except ImportError:
    RAGAnythingEngine = None
    RAGANYTHING_AVAILABLE = False

# === Directory Configuration ===
DATA_DIR = PROJECT_ROOT / "datahub"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

UNPARSED_DIR = RAW_DIR / "papers" / "unparsed"
PARSED_DIR = INTERIM_DIR / "papers" / "parsed"
LIGHTRAG_DIR = PROCESSED_DIR / "lightrag_db"
RAGANYTHING_DIR = PROCESSED_DIR / "raganything_db"
KG_DIR = PROCESSED_DIR / "knowledge_graph"
EXTRACTED_DIR = PROCESSED_DIR / "extracted_data"
PARAMETER_RANGE_DIR = PROCESSED_DIR / "parameter_ranges"

# Ensure directories exist
for d in [PARSED_DIR, LIGHTRAG_DIR, RAGANYTHING_DIR, KG_DIR, EXTRACTED_DIR, PARAMETER_RANGE_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def _parsed_markdown_candidates(pdf_stem: str, parser_type: str | None = None) -> list[Path]:
    """Known parsed markdown layouts for each parser and legacy MinerU runs."""
    pymupdf_candidates = [PARSED_DIR / f"{pdf_stem}.md"]
    docling_candidates = [PARSED_DIR / pdf_stem / f"{pdf_stem}.md"]
    mineru_candidates = [
        PARSED_DIR / pdf_stem / f"{pdf_stem}.md",
        PARSED_DIR / pdf_stem / "auto" / f"{pdf_stem}.md",
        PARSED_DIR / pdf_stem / pdf_stem / "auto" / f"{pdf_stem}.md",
    ]

    if parser_type == "pymupdf":
        return pymupdf_candidates
    if parser_type == "docling":
        return docling_candidates
    if parser_type == "mineru":
        return mineru_candidates
    return pymupdf_candidates + docling_candidates + mineru_candidates


def _find_existing_parsed_markdown(pdf_stem: str, parser_type: str | None = None) -> Path | None:
    """Return the first parsed markdown file found for a paper stem."""
    for candidate in _parsed_markdown_candidates(pdf_stem, parser_type=parser_type):
        if candidate.exists():
            return candidate
    return None


def step1_parse_pdfs(parser_type: str = "pymupdf", limit: int = None):
    """
    Step 1: Parse PDFs to Markdown

    Args:
        parser_type: 'pymupdf' (fast) or 'mineru' (accurate tables/formulas)
        limit: Max number of PDFs to process (None for all)
    """
    print("\n" + "=" * 60)
    print("   STEP 1: PDF PARSING WITH INCREMENTAL TRACKING")
    print("=" * 60)

    # Initialize registry
    registry_path = PROCESSED_DIR / "ingestion_registry.json"
    registry = IngestionRegistry(registry_path)

    # Initialize parser
    parser = PDFParser(parser_type=parser_type, output_dir=PARSED_DIR, language="en")

    print(f"Parser type: {parser_type}")
    print(f"Input:  {UNPARSED_DIR}")
    print(f"Output: {PARSED_DIR}")
    print(f"Registry: {registry_path}")

    # Get PDF files
    pdf_files = sorted(list(UNPARSED_DIR.glob("*.pdf")))

    # Shard files if running in a Slurm Array Job context
    array_task_id = os.getenv("SLURM_ARRAY_TASK_ID")
    array_task_count = os.getenv("SLURM_ARRAY_TASK_COUNT")
    if array_task_id is not None and array_task_count is not None:
        try:
            task_id = int(array_task_id)
            task_count = int(array_task_count)
            pdf_files = [
                pdf_files[idx] for idx in range(len(pdf_files)) if idx % task_count == task_id
            ]
            print(
                f"[Slurm Array] Task {task_id}/{task_count} - "
                f"Sharding assigned {len(pdf_files)} files to this task."
            )
        except ValueError:
            pass

    # Deletion Propagation: remove items from registry that no longer exist in unparsed directory
    removed_files = registry.get_removed_files(pdf_files)
    for name in removed_files:
        print(f"Propagating deletion: Removing {name} from registry state")
        registry.remove_file(name)

    if limit:
        pdf_files = pdf_files[:limit]

    print(f"\nFound {len(pdf_files)} PDF files to check")

    success_count = 0
    error_count = 0
    skipped_count = 0

    for i, pdf_path in enumerate(pdf_files, 1):
        try:
            # Check registry for unmodified files
            if not registry.is_modified_or_new(pdf_path):
                skipped_count += 1
                print(
                    f"[{i}/{len(pdf_files)}] ⏭ Skipped (up-to-date registry): {pdf_path.name[:50]}"
                )
                continue

            print(f"\n[{i}/{len(pdf_files)}] Parsing: {pdf_path.name[:50]}...")
            doc = parser.parse_pdf(pdf_path)

            # For MinerU parser, the .md is already saved inside subdirectory by pdf_parser
            # For PyMuPDF, save as flat .md file at top level
            if parser_type == "pymupdf":
                output_path = PARSED_DIR / f"{pdf_path.stem}.md"
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(f"# {doc.title}\n\n")
                    f.write(f"**Source**: {pdf_path.name}\n")
                    f.write(f"**Pages**: {doc.pages}\n\n")
                    f.write("---\n\n")
                    f.write(doc.text)
                print(f"    ✓ Saved: {output_path.name} ({len(doc.text)} chars)")
            else:
                saved_md = _find_existing_parsed_markdown(pdf_path.stem, parser_type="mineru")
                if saved_md is None and "output_path" in doc.metadata:
                    saved_md = Path(doc.metadata["output_path"]) / f"{pdf_path.stem}.md"
                if saved_md is not None:
                    try:
                        saved_display = saved_md.relative_to(PARSED_DIR)
                    except ValueError:
                        saved_display = saved_md
                else:
                    saved_display = Path(pdf_path.stem) / "auto" / f"{pdf_path.stem}.md"
                print(f"    ✓ Saved: {saved_display} ({len(doc.text)} chars)")

            # Record success in registry
            registry.update_file(pdf_path, parser_type, status="success")
            success_count += 1

        except Exception as e:
            error_count += 1
            print(f"    ✗ Error: {e}")

    print(f"\n{'=' * 40}")
    print(
        f"Parsing Complete: {success_count} success, {skipped_count} skipped, {error_count} errors"
    )
    return success_count


def step2_build_rag_index(limit: int = None, engine: str = "lightrag"):
    """
    Step 2: Build RAG Index (Graph + Vector)

    Indexes parsed documents using LightRAG or RAGAnything with entity-relationship extraction.
    Note: This step calls the configured LLM (OpenAI-compatible API) for entity extraction.

    Args:
        limit: Max documents to process
        engine: "lightrag" (default) or "raganything" (multimodal enhanced)
    """
    print("\n" + "=" * 60)
    engine_upper = engine.upper()
    print(f"   STEP 2: {engine_upper} INDEX CONSTRUCTION")
    print("=" * 60)

    if engine == "raganything":
        if not RAGANYTHING_AVAILABLE:
            print("ERROR: RAGAnything not installed. Run: pip install 'raganything[all]'")
            print("Falling back to LightRAG...")
            engine = "lightrag"

    if engine == "raganything":
        # Use RAGAnything for multimodal processing
        rag = RAGAnythingEngine(working_dir=RAGANYTHING_DIR)
        working_dir = RAGANYTHING_DIR
        print(f"RAGAnything DB: {RAGANYTHING_DIR}")
        print(f"Parser:      {rag.parser}")
    else:
        # Use LightRAG (default)
        rag = LightRAGEngine(working_dir=LIGHTRAG_DIR)
        working_dir = LIGHTRAG_DIR
        print(f"LightRAG DB: {LIGHTRAG_DIR}")

    print(f"Source:      {PARSED_DIR}")
    print(f"LLM Model:   {rag.llm_model}")
    print("\nNote: Entity extraction uses your LLM (see LLM_BASE_URL / LLM_MODEL in .env).")

    # Index documents
    if engine == "raganything":
        # RAGAnything can process raw PDFs directly
        results = rag.process_documents_from_directory(
            directory=UNPARSED_DIR, pattern="*.pdf", limit=limit
        )
    else:
        # LightRAG uses pre-parsed markdown
        results = rag.add_documents_from_directory(
            directory=PARSED_DIR, pattern="*.md", limit=limit, transcribe_images=True
        )

    stats = rag.get_statistics()
    print(f"\n{'=' * 40}")
    print(f"Indexed {sum(results.values())} / {len(results)} documents")
    print(f"Working dir: {stats.get('working_dir', str(working_dir))}")

    return results


def step3_extract_structured_data(
    limit: int = None,
    engine: str = "lightrag",
    retry_empty: bool = True,
    force: bool = False,
    table_first: bool = True,
):
    """
    Step 3: Extract Structured Data using LLM

    Uses the configured OpenAI-compatible LLM to extract composition, technology,
    LCI, cost, and policy data with table-first routing and empty-JSON retry.
    """
    print("\n" + "=" * 60)
    print("   STEP 3: LLM DATA EXTRACTION")
    print("=" * 60)

    extractor = LLMExtractor()

    print(
        f"LLM: {os.getenv('LLM_BASE_URL', 'http://127.0.0.1:11434/v1')} (model={extractor.model})"
    )
    print(
        f"RAG Engine: {engine} | Table-first: {table_first} | "
        f"Retry empty: {retry_empty} | Force: {force}"
    )

    if engine == "raganything":
        source_dir = RAGANYTHING_DIR / "parsed"
        md_files = list(source_dir.glob("**/hybrid_auto/*.md"))
        print(f"Source: {source_dir} (nested)")
    else:
        source_dir = PARSED_DIR
        md_files = sorted(source_dir.rglob("*.md"))
        print(f"Source: {source_dir} (recursive)")

    print(f"Output: {EXTRACTED_DIR}")

    if limit:
        md_files = md_files[:limit]

    print(f"\nProcessing {len(md_files)} documents...")

    extraction_types = ["composition", "technology", "lci", "cost", "policy"]
    all_results = {}
    skipped_count = 0
    retried_empty_count = 0
    non_empty_count = 0

    for i, md_path in enumerate(md_files, 1):
        output_path = EXTRACTED_DIR / f"{md_path.stem}_extracted.json"
        existing: dict = {}
        types_to_extract = list(extraction_types)

        # Per-category smart idempotency: preserve populated categories, retry missing/empty ones
        if output_path.exists() and not force:
            try:
                with open(output_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    existing = loaded
                if retry_empty:
                    missing_types = [
                        etype
                        for etype in extraction_types
                        if is_empty_extraction(existing.get(etype))
                    ]
                    if not missing_types:
                        skipped_count += 1
                        non_empty_count += 1
                        print(
                            f"\n[{i}/{len(md_files)}] ⏭ Skipping: {md_path.name[:40]} "
                            f"(all {len(extraction_types)} categories populated, "
                            f"{count_populated_fields(existing)} fields)"
                        )
                        all_results[md_path.name] = existing
                        continue
                    types_to_extract = missing_types
                    retried_empty_count += 1
                    print(
                        f"\n[{i}/{len(md_files)}] ↻ Re-extracting {len(missing_types)} "
                        f"empty/missing categories ({', '.join(missing_types)}) for: "
                        f"{md_path.name[:40]}..."
                    )
                else:
                    skipped_count += 1
                    if not is_empty_extraction(existing):
                        non_empty_count += 1
                    print(
                        f"\n[{i}/{len(md_files)}] ⏭ Skipping: {md_path.name[:40]} "
                        f"(already extracted, {count_populated_fields(existing)} fields)"
                    )
                    all_results[md_path.name] = existing
                    continue
            except (json.JSONDecodeError, OSError):
                retried_empty_count += 1
                print(
                    f"\n[{i}/{len(md_files)}] ↻ Corrupt existing JSON, re-extracting: "
                    f"{md_path.name[:40]}..."
                )
        else:
            print(f"\n[{i}/{len(md_files)}] Extracting from: {md_path.name[:40]}...")

        try:
            results = extractor.extract_from_document(
                md_path, types_to_extract, table_first=table_first
            )

            extracted_data = dict(existing) if (retry_empty and not force) else {}
            for etype, result in results.items():
                if result.success:
                    extracted_data[etype] = result.data
                    populated = count_populated_fields(result.data)
                    print(
                        f"    ✓ {etype}: {populated} populated fields "
                        f"({getattr(result, 'response_format_used', 'ok')})"
                    )
                else:
                    print(f"    ✗ {etype}: {result.errors}")

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(extracted_data, f, indent=2, ensure_ascii=False)

            if not is_empty_extraction(extracted_data):
                non_empty_count += 1
            all_results[md_path.name] = extracted_data

        except Exception as e:
            print(f"    ✗ Error: {e}")

    print(f"\n{'=' * 40}")
    print(
        f"Extracted {len(all_results)} documents "
        f"(non-empty: {non_empty_count}, skipped: {skipped_count}, retried_empty: {retried_empty_count})"
    )
    return all_results


def step4_build_parameter_ranges(limit: int = None):
    """
    Step 4: Build parameter ranges from extracted JSON

    Converts extraction outputs into pathway-ready parameter values and uncertainty
    distributions. This does not remove or replace KG-RAG; it complements it.
    """
    print("\n" + "=" * 60)
    print("   STEP 4: PARAMETER RANGE SYNTHESIS")
    print("=" * 60)
    print(f"Input:  {EXTRACTED_DIR}")
    print(f"Output: {PARAMETER_RANGE_DIR}")

    result = build_parameter_ranges_from_extracted(
        extracted_dir=EXTRACTED_DIR,
        output_dir=PARAMETER_RANGE_DIR,
        limit=limit,
    )

    print(f"\n{'=' * 40}")
    print(f"Processed extraction files: {result['source_file_count']}")
    print(f"Valid extraction files: {result['valid_document_count']}")
    print(f"Inferred global parameters: {result['global_parameter_count']}")
    print("Generated files:")
    for _, output_path in result["output_files"].items():
        print(f"  - {output_path}")
    return result


def step5_build_knowledge_graph():
    """
    Step 4: Build Knowledge Graph

    Populates the knowledge graph from extracted data.
    """
    print("\n" + "=" * 60)
    print("   STEP 5: KNOWLEDGE GRAPH CONSTRUCTION")
    print("=" * 60)

    # Initialize KG
    kg = PhosphogypsumKG(storage_path=KG_DIR)

    print(f"KG Storage: {KG_DIR}")
    print(f"Extracted Data: {EXTRACTED_DIR}")

    # Load extracted data
    json_files = list(EXTRACTED_DIR.glob("*_extracted.json"))
    print(f"\nLoading {len(json_files)} extraction files...")

    stats = {"countries": 0, "compositions": 0, "technologies": 0, "sources": 0}

    for json_path in json_files:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Add source reference
            source_id = kg.add_source(title=json_path.stem.replace("_extracted", ""), year=2024)
            stats["sources"] += 1

            # Process composition data
            if "composition" in data and data["composition"]:
                comp_data = data["composition"]
                if isinstance(comp_data, dict):
                    comp_id = kg.add_composition(
                        name=f"comp_{json_path.stem[:20]}",
                        country=comp_data.get("country", "Unknown"),
                        CaSO4=comp_data.get("CaSO4"),
                        P2O5=comp_data.get("P2O5"),
                        F=comp_data.get("F"),
                        Ra226=comp_data.get("Ra226"),
                    )
                    kg.add_source_reference(comp_id, source_id)
                    stats["compositions"] += 1

            # Process technology data
            if "technology" in data and data["technology"]:
                tech_data = data["technology"]
                if isinstance(tech_data, dict):
                    tech_id = kg.add_technology(
                        name=tech_data.get("name", "Unknown Technology"),
                        code=tech_data.get("code", "PG-UNK"),
                        trl=tech_data.get("trl"),
                        capacity_t_year=tech_data.get("capacity"),
                    )
                    kg.add_source_reference(tech_id, source_id)
                    stats["technologies"] += 1

        except Exception as e:
            print(f"  ✗ Error processing {json_path.name}: {e}")

    # Save KG
    kg.save_graph()

    kg_stats = kg.get_statistics()
    print(f"\n{'=' * 40}")
    print("Knowledge Graph Statistics:")
    print(f"  Nodes: {kg_stats.get('total_nodes', 0)}")
    print(f"  Edges: {kg_stats.get('total_edges', 0)}")
    print(f"  Node types: {kg_stats.get('nodes_by_type', {})}")

    return kg_stats


def run_pipeline(
    steps: list,
    parser_type: str = "pymupdf",
    limit: int = None,
    engine: str = "lightrag",
    retry_empty: bool = True,
    force: bool = False,
    table_first: bool = True,
):
    """Run the complete pipeline or specific steps."""

    print("\n" + "=" * 60)
    print("   PG-LCA-TEA KNOWLEDGE GRAPH PIPELINE")
    print("=" * 60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Steps to run: {steps}")
    print(f"RAG Engine: {engine}")

    results = {}

    if "parse" in steps or "all" in steps:
        if engine == "raganything":
            print(
                "\n[SKIP] Explicit Step 1 (Parse) is skipped because "
                "RAGAnything handles parsing internally."
            )
        else:
            results["parse"] = step1_parse_pdfs(parser_type, limit)

    if "index" in steps or "all" in steps:
        results["index"] = step2_build_rag_index(limit, engine)

    if "extract" in steps or "all" in steps:
        results["extract"] = step3_extract_structured_data(
            limit=limit,
            engine=engine,
            retry_empty=retry_empty,
            force=force,
            table_first=table_first,
        )

    if "ranges" in steps or "all" in steps:
        results["ranges"] = step4_build_parameter_ranges(limit)

    if "build" in steps or "all" in steps:
        results["build"] = step5_build_knowledge_graph()

    print("\n" + "=" * 60)
    print("   PIPELINE COMPLETE")
    print("=" * 60)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Build Knowledge Graph from Phosphogypsum Literature"
    )
    parser.add_argument(
        "--step",
        choices=["all", "parse", "index", "extract", "ranges", "build"],
        default="all",
        help="Pipeline step to run",
    )
    parser.add_argument(
        "--parser",
        choices=["pymupdf", "docling", "mineru"],
        default="docling",
        help="PDF parser to use (default: docling)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of documents to process (for testing)",
    )
    parser.add_argument(
        "--engine",
        choices=["lightrag", "raganything"],
        default="lightrag",
        help="RAG engine to use (default: lightrag)",
    )
    parser.add_argument(
        "--no-retry-empty",
        action="store_true",
        help="Do not automatically re-extract existing empty or all-null JSON files",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-extraction of all documents in Step 3",
    )
    parser.add_argument(
        "--no-table-first",
        action="store_true",
        help="Disable table-first routing and send full document text to LLM",
    )

    args = parser.parse_args()

    steps = [args.step] if args.step != "all" else ["all"]
    run_pipeline(
        steps,
        args.parser,
        args.limit,
        args.engine,
        retry_empty=not args.no_retry_empty,
        force=args.force,
        table_first=not args.no_table_first,
    )


if __name__ == "__main__":
    main()
