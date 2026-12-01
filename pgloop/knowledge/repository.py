"""
SQLite-backed Parameter Repository (Deep Module)

Bridges literature extraction outputs (`datahub/processed/extracted_data/` and
`parameter_ranges/`) with deterministic downstream consumers (`BasePathway`,
`IntegratedAssessmentEngine`, MCMC calibration, and Bayesian Reverse Design).

Uses Python's built-in `sqlite3` (zero external daemon or extra dependency) so
the repository works identically on laptops and WHU-SCC HPC compute nodes.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from pgloop.iodata.datahub import DataHub

_STAT_COLUMN_MAP: Dict[str, str] = {
    "median": "median_val",
    "p50": "median_val",
    "mean": "mean_val",
    "p10": "p10_val",
    "p90": "p90_val",
    "min": "min_val",
    "max": "max_val",
}

# Default Ecoinvent-inspired Pedigree geometric standard deviation for sparse literature samples
_DEFAULT_PEDIGREE_GSD = 1.15


class ParameterRepository:
    """
    Embedded relational parameter store with full literature provenance and
    uncertainty distribution synthesis.
    """

    def __init__(self, db_path: Optional[Union[str, Path]] = None):
        self.db_path = Path(db_path) if db_path is not None else DataHub.PARAMETER_REPO_DB

    def exists(self) -> bool:
        """Return True if the SQLite database file exists on disk."""
        return self.db_path.exists() and self.db_path.stat().st_size > 0

    def _connect(self, readonly: bool = False) -> sqlite3.Connection:
        if readonly and self.db_path.exists():
            try:
                uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
                conn = sqlite3.connect(uri, uri=True, timeout=30.0)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout = 5000")
                return conn
            except sqlite3.OperationalError:
                pass
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def initialize_schema(self) -> None:
        """Create normalized repository tables if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS raw_extractions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_file TEXT NOT NULL,
                    global_param TEXT NOT NULL,
                    normalized_value REAL NOT NULL,
                    unit TEXT,
                    pedigree_gsd REAL DEFAULT 1.15,
                    extracted_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_raw_global_param
                    ON raw_extractions(global_param);
                CREATE INDEX IF NOT EXISTS idx_raw_source_file
                    ON raw_extractions(source_file);

                CREATE TABLE IF NOT EXISTS pathway_parameters (
                    pathway_code TEXT NOT NULL,
                    param_name TEXT NOT NULL,
                    unit TEXT,
                    sample_count INTEGER NOT NULL,
                    mean_val REAL,
                    median_val REAL,
                    p10_val REAL,
                    p90_val REAL,
                    min_val REAL,
                    max_val REAL,
                    default_val REAL,
                    fallback_used INTEGER NOT NULL,
                    dist_type TEXT NOT NULL,
                    dist_json TEXT NOT NULL,
                    source_params_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (pathway_code, param_name)
                );

                CREATE TABLE IF NOT EXISTS repo_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def sync_from_pipeline(
        self,
        raw_records: List[Tuple[str, str, float, Optional[str]]],
        pathway_profiles: Dict[str, Any],
        source_file_count: int = 0,
        valid_document_count: int = 0,
        generated_at: Optional[str] = None,
    ) -> Dict[str, int]:
        """
        Atomically populate the SQLite repository from `parameter_ranges.py` outputs.

        Args:
            raw_records: List of `(source_file, global_param, normalized_value, unit)`.
            pathway_profiles: Dict produced by `_build_pathway_profiles()`.
            source_file_count: Total extracted JSON files scanned.
            valid_document_count: Valid non-empty JSON documents scanned.
            generated_at: ISO timestamp string.

        Returns:
            Summary counts of inserted raw rows and pathway parameter rows.
        """
        self.initialize_schema()
        ts = generated_at or datetime.now().isoformat(timespec="seconds")

        raw_rows = [
            (src, param, float(val), unit, _DEFAULT_PEDIGREE_GSD, ts)
            for src, param, val, unit in raw_records
            if math.isfinite(val)
        ]

        pathway_rows: List[Tuple[Any, ...]] = []
        for pathway_code, details in pathway_profiles.items():
            params = details.get("parameters", {})
            dists = details.get("parameter_distributions", {})
            for param_name, info in params.items():
                val_range = info.get("range") or [info.get("value"), info.get("value")]
                min_v = float(val_range[0]) if val_range[0] is not None else None
                max_v = float(val_range[1]) if val_range[1] is not None else None
                median_v = float(info["value"]) if info.get("value") is not None else None
                mean_v = float(info.get("mean", median_v)) if median_v is not None else None
                p10_v = float(info.get("p10", min_v)) if min_v is not None else median_v
                p90_v = float(info.get("p90", max_v)) if max_v is not None else median_v
                default_v = (
                    float(info["default_value"]) if info.get("default_value") is not None else None
                )
                sample_count = int(info.get("sample_count", 0))
                fallback_used = 1 if info.get("fallback_used", True) else 0
                dist_dict = dists.get(param_name) or {"type": "fixed", "value": median_v}
                dist_type = str(dist_dict.get("type", "fixed"))
                src_params = info.get("source_parameters") or []

                pathway_rows.append(
                    (
                        pathway_code,
                        param_name,
                        info.get("unit"),
                        sample_count,
                        mean_v,
                        median_v,
                        p10_v,
                        p90_v,
                        min_v,
                        max_v,
                        default_v,
                        fallback_used,
                        dist_type,
                        json.dumps(dist_dict, ensure_ascii=False),
                        json.dumps(src_params, ensure_ascii=False),
                        ts,
                    )
                )

        with self._connect() as conn:
            conn.execute("DELETE FROM raw_extractions")
            conn.execute("DELETE FROM pathway_parameters")
            conn.executemany(
                """
                INSERT INTO raw_extractions
                    (source_file, global_param, normalized_value, unit, pedigree_gsd, extracted_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                raw_rows,
            )
            conn.executemany(
                """
                INSERT INTO pathway_parameters (
                    pathway_code, param_name, unit, sample_count,
                    mean_val, median_val, p10_val, p90_val, min_val, max_val,
                    default_val, fallback_used, dist_type, dist_json,
                    source_params_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                pathway_rows,
            )
            meta_items = [
                ("generated_at", ts),
                ("source_file_count", str(source_file_count)),
                ("valid_document_count", str(valid_document_count)),
                ("raw_record_count", str(len(raw_rows))),
                ("pathway_parameter_count", str(len(pathway_rows))),
            ]
            conn.executemany(
                "INSERT OR REPLACE INTO repo_metadata (key, value) VALUES (?, ?)",
                meta_items,
            )

        return {
            "raw_records": len(raw_rows),
            "pathway_parameters": len(pathway_rows),
        }

    def get_pathway_parameters(
        self,
        pathway_code: str,
        stat: str = "median",
        include_fallback: bool = False,
    ) -> Dict[str, float]:
        """
        Return literature-derived parameter values for `pathway_code`.

        Args:
            pathway_code: Registered pathway code (e.g., "PG-CementProd").
            stat: Statistic/quantile to return ("median"|"p50"|"mean"|"p10"|"p90"|"min"|"max").
            include_fallback: If False (default), returns only literature-backed parameters
                (sample_count > 0 and fallback_used = 0).
        """
        if not self.exists():
            return {}
        col = _STAT_COLUMN_MAP.get(stat.lower())
        if col is None:
            raise ValueError(
                f"Unsupported stat '{stat}'. Choose from: {sorted(_STAT_COLUMN_MAP.keys())}"
            )

        query = f"SELECT param_name, {col} AS val FROM pathway_parameters WHERE pathway_code = ?"
        if not include_fallback:
            query += " AND fallback_used = 0 AND sample_count > 0"

        with self._connect(readonly=True) as conn:
            rows = conn.execute(query, (pathway_code,)).fetchall()

        return {
            str(row["param_name"]): float(row["val"])
            for row in rows
            if row["val"] is not None and math.isfinite(float(row["val"]))
        }

    def get_uncertainty_distributions(
        self,
        pathway_code: str,
        include_fallback: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Return uncertainty distribution specs for `pathway_code`.

        For sparse literature samples (0 < sample_count < 5) where min == max or
        range is degenerate, synthesizes a Pedigree-adjusted lognormal/triangular
        prior (GSD = 1.15) instead of collapsing to zero variance.
        """
        if not self.exists():
            return {}

        query = (
            "SELECT param_name, sample_count, median_val, min_val, max_val, dist_json "
            "FROM pathway_parameters WHERE pathway_code = ?"
        )
        if not include_fallback:
            query += " AND fallback_used = 0 AND sample_count > 0"

        with self._connect(readonly=True) as conn:
            rows = conn.execute(query, (pathway_code,)).fetchall()

        distributions: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            name = str(row["param_name"])
            n = int(row["sample_count"])
            med = float(row["median_val"]) if row["median_val"] is not None else None
            lo = float(row["min_val"]) if row["min_val"] is not None else None
            hi = float(row["max_val"]) if row["max_val"] is not None else None

            try:
                dist = json.loads(row["dist_json"])
            except (TypeError, json.JSONDecodeError):
                dist = {}

            if n >= 5 and lo is not None and hi is not None and hi > lo and med is not None:
                distributions[name] = {
                    "type": "triangular",
                    "min": lo,
                    "mode": med,
                    "max": hi,
                    "sample_count": n,
                    "source": "literature_empirical",
                }
            elif 0 < n < 5 and med is not None and med > 0:
                # Sparse literature sample: widen narrow/single point with Pedigree GSD
                ped_lo = med / _DEFAULT_PEDIGREE_GSD
                ped_hi = med * _DEFAULT_PEDIGREE_GSD
                final_lo = min(lo, ped_lo) if lo is not None and lo > 0 else ped_lo
                final_hi = max(hi, ped_hi) if hi is not None else ped_hi
                distributions[name] = {
                    "type": "triangular",
                    "min": round(final_lo, 6),
                    "mode": med,
                    "max": round(final_hi, 6),
                    "sample_count": n,
                    "pedigree_gsd": _DEFAULT_PEDIGREE_GSD,
                    "source": "literature_pedigree",
                }
            elif dist:
                distributions[name] = dist

        return distributions

    def get_parameter_bounds(
        self,
        pathway_code: str,
        include_fallback: bool = False,
    ) -> Dict[str, Tuple[float, float]]:
        """
        Return `(min_val, max_val)` feasible operating bounds for Reverse Design Optimization.
        """
        if not self.exists():
            return {}

        query = (
            "SELECT param_name, min_val, max_val, median_val "
            "FROM pathway_parameters WHERE pathway_code = ?"
        )
        if not include_fallback:
            query += " AND fallback_used = 0 AND sample_count > 0"

        with self._connect(readonly=True) as conn:
            rows = conn.execute(query, (pathway_code,)).fetchall()

        bounds: Dict[str, Tuple[float, float]] = {}
        for row in rows:
            lo = row["min_val"]
            hi = row["max_val"]
            med = row["median_val"]
            if lo is not None and hi is not None and float(hi) > float(lo):
                bounds[str(row["param_name"])] = (float(lo), float(hi))
            elif med is not None and float(med) > 0:
                m = float(med)
                bounds[str(row["param_name"])] = (
                    round(m / _DEFAULT_PEDIGREE_GSD, 6),
                    round(m * _DEFAULT_PEDIGREE_GSD, 6),
                )
        return bounds

    def get_provenance(self, pathway_code: str, param_name: str) -> List[Dict[str, Any]]:
        """
        Return paper-level provenance records supporting `(pathway_code, param_name)`.
        """
        if not self.exists():
            return []

        with self._connect(readonly=True) as conn:
            row = conn.execute(
                """
                SELECT source_params_json FROM pathway_parameters
                WHERE pathway_code = ? AND param_name = ?
                """,
                (pathway_code, param_name),
            ).fetchone()
            if row is None:
                return []

            try:
                source_params = json.loads(row["source_params_json"])
            except (TypeError, json.JSONDecodeError):
                source_params = []
            if not source_params:
                return []

            placeholders = ",".join("?" for _ in source_params)
            raw_rows = conn.execute(
                f"""
                SELECT source_file, global_param, normalized_value, unit, extracted_at
                FROM raw_extractions
                WHERE global_param IN ({placeholders})
                ORDER BY source_file
                """,
                tuple(source_params),
            ).fetchall()

        return [
            {
                "source_file": str(r["source_file"]),
                "global_param": str(r["global_param"]),
                "normalized_value": float(r["normalized_value"]),
                "unit": r["unit"],
                "extracted_at": r["extracted_at"],
            }
            for r in raw_rows
        ]

    def get_summary(self) -> Dict[str, Any]:
        """Return high-level metadata and coverage statistics for the repository."""
        if not self.exists():
            return {"exists": False, "db_path": str(self.db_path)}
        with self._connect() as conn:
            meta = {
                str(r["key"]): str(r["value"])
                for r in conn.execute("SELECT key, value FROM repo_metadata").fetchall()
            }
            lit_count = conn.execute(
                "SELECT COUNT(*) FROM pathway_parameters WHERE fallback_used = 0 AND sample_count > 0"
            ).fetchone()[0]
        return {
            "exists": True,
            "db_path": str(self.db_path),
            "literature_backed_pathway_params": int(lit_count),
            "metadata": meta,
        }
