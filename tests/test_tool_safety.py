"""Model-facing tools must not let a policy run shell commands or write to the database."""

import sqlite3

import pytest

from agenttune.agentic.tools.builtin.search_tools import GrepTool
from agenttune.agentic.tools.builtin.sql import SQLDatabaseTool, check_read_only_sql

# ── GrepTool ──────────────────────────────────────────────────────────────────


def test_grep_pattern_is_not_run_by_a_shell(tmp_path):
    marker = tmp_path / "pwned"
    GrepTool().execute(pattern=f"x' /dev/null; touch {marker}; echo '", path=str(tmp_path))
    assert not marker.exists()


def test_grep_finds_matches_and_handles_dash_patterns(tmp_path):
    (tmp_path / "a.txt").write_text("hello\n-v flag\n")
    found = GrepTool().execute(pattern="hello", path=str(tmp_path))
    assert found.success and "hello" in found.output
    dash = GrepTool().execute(pattern="-v", path=str(tmp_path / "a.txt"), recursive=False)
    assert dash.success and "-v flag" in dash.output


def test_grep_no_match_is_success_and_bad_path_is_error(tmp_path):
    assert GrepTool().execute(pattern="absent", path=str(tmp_path)).success
    assert not GrepTool().execute(pattern="x", path=str(tmp_path / "missing")).success


# ── SQLDatabaseTool ───────────────────────────────────────────────────────────


@pytest.fixture
def db_tool(tmp_path):
    path = tmp_path / "t.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (a INTEGER, note TEXT)")
    conn.execute("INSERT INTO t VALUES (1, 'drop table x')")
    conn.commit()
    conn.close()
    return SQLDatabaseTool(f"sqlite:///{path}")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT a FROM t",
        "select a, note from t where note = 'drop table x'",
        'SELECT "update" FROM t',
        "WITH x AS (SELECT 1) SELECT * FROM x",
        "SELECT a FROM t -- ; DROP TABLE t",
        "SELECT a FROM t;",
    ],
)
def test_read_only_queries_are_allowed(sql):
    assert check_read_only_sql(sql) is None


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE t",
        "DELETE FROM t",
        "INSERT INTO t VALUES (2, 'x')",
        "SELECT 1; DELETE FROM t",
        "WITH x AS (SELECT 1) DELETE FROM t",
        "PRAGMA writable_schema = 1",
        "ATTACH DATABASE 'other.db' AS o",
        "",
    ],
)
def test_write_queries_are_refused(sql):
    assert check_read_only_sql(sql) is not None


def test_query_tool_refuses_drop_and_keeps_data(db_tool):
    result = db_tool.execute(action="sql_db_query", input="DROP TABLE t")
    assert not result.success
    assert db_tool.query("SELECT a FROM t") == [(1,)]


def test_setup_actions_are_not_callable_as_tools(db_tool):
    schema_actions = db_tool._parameters()["properties"]["action"]["enum"]
    for action in ("build_enron_db", "build_finqa_db", "create_from_dataset"):
        assert action not in schema_actions
        result = db_tool.execute(action=action)
        assert not result.success and "setup action" in result.error


def test_db_override_does_not_stick_to_later_calls(db_tool, tmp_path):
    other = tmp_path / "other.db"
    conn = sqlite3.connect(other)
    conn.execute("CREATE TABLE other_table (x)")
    conn.commit()
    conn.close()
    db_tool.execute(action="sql_db_list_tables", db_uri=f"sqlite:///{other}")
    assert db_tool.execute(action="sql_db_list_tables").output == "t"
