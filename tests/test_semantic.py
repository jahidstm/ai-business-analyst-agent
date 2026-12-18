"""Validation tests for db/semantic_layer.yaml and warehouse schema alignment."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
import yaml

from agent.db_client import DEFAULT_DUCKDB_PATH, WarehouseClient
from agent.guardrails import ALLOWED_WAREHOUSE_RELATIONS, validate_and_rewrite_sql

ROOT = Path(__file__).resolve().parents[1]
SEMANTIC_YAML = ROOT / "db" / "semantic_layer.yaml"
HAS_DUCKDB = Path(DEFAULT_DUCKDB_PATH).exists()


@pytest.fixture(scope="module")
def semantic_config() -> dict:
    assert SEMANTIC_YAML.exists(), f"Missing {SEMANTIC_YAML}"
    data = yaml.safe_load(SEMANTIC_YAML.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_semantic_layer_has_required_sections(semantic_config: dict) -> None:
    required = {
        "dataset",
        "tables",
        "views",
        "canonical_kpis",
        "out_of_scope",
        "bilingual_glossary",
    }
    assert required.issubset(semantic_config.keys())
    assert semantic_config["dataset"]["currency"] == "GBP"
    assert len(semantic_config["dataset"]["caveats"]) >= 4


def test_semantic_relations_match_guardrail_allowlist(semantic_config: dict) -> None:
    defined_relations = set(semantic_config["tables"].keys()) | set(semantic_config["views"].keys())
    assert defined_relations == set(ALLOWED_WAREHOUSE_RELATIONS)


def test_out_of_scope_boundaries_cover_profit_and_pii(semantic_config: dict) -> None:
    unavailable_text = " ".join(semantic_config["out_of_scope"]["unavailable_concepts"]).lower()
    assert "profit" in unavailable_text
    assert "margin" in unavailable_text
    assert "pii" in unavailable_text
    assert semantic_config["out_of_scope"]["refusal_policy"]


def test_canonical_kpi_queries_pass_guardrails(semantic_config: dict) -> None:
    for kpi_name, meta in semantic_config["canonical_kpis"].items():
        res = validate_and_rewrite_sql(
            meta["sql"],
            allowed_relations=ALLOWED_WAREHOUSE_RELATIONS,
        )
        assert res.sql, f"Empty rewritten SQL for KPI {kpi_name}"


@pytest.mark.skipif(not HAS_DUCKDB, reason="Local DuckDB mirror not built")
def test_semantic_columns_match_duckdb_schema(semantic_config: dict) -> None:
    con = duckdb.connect(str(DEFAULT_DUCKDB_PATH), read_only=True)
    try:
        for table_name, meta in semantic_config["tables"].items():
            db_cols = {row[0] for row in con.execute(f"DESCRIBE {table_name}").fetchall()}
            yaml_cols = set(meta["columns"].keys())
            assert yaml_cols == db_cols, f"{table_name} column mismatch: {yaml_cols ^ db_cols}"

        for view_name, meta in semantic_config["views"].items():
            db_cols = {row[0] for row in con.execute(f"DESCRIBE {view_name}").fetchall()}
            yaml_cols = set(meta["columns"])
            assert yaml_cols == db_cols, f"{view_name} column mismatch: {yaml_cols ^ db_cols}"
    finally:
        con.close()


@pytest.mark.skipif(not HAS_DUCKDB, reason="Local DuckDB mirror not built")
def test_canonical_kpi_queries_execute_against_duckdb(semantic_config: dict) -> None:
    client = WarehouseClient(backend="duckdb")
    for kpi_name, meta in semantic_config["canonical_kpis"].items():
        res = client.execute(meta["sql"])
        assert res.ok, f"Canonical KPI '{kpi_name}' failed: {res.error_message}"
        assert res.row_count >= 1
