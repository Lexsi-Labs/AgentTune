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
        # A quote inside a comment must not hide the statement that follows it.
        "WITH x AS (SELECT 1) /*'*/ DELETE FROM t --'",
        "SELECT 1 /* ' */; DROP TABLE t; /* ' */",
        "SELECT * INTO t2 FROM t",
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


def test_db_uri_is_not_something_a_call_can_set(db_tool):
    import inspect

    assert "db_uri" not in inspect.signature(SQLDatabaseTool.execute).parameters
    assert "db_uri" not in db_tool._parameters()["properties"]
    with pytest.raises(TypeError):
        db_tool.execute(action="sql_db_list_tables", db_uri="sqlite:///elsewhere.db")


# With the keyword check switched off, the connection itself must still refuse every write.
_WRITES = [
    "DELETE FROM t",
    "INSERT INTO t VALUES (7, 'z')",
    "UPDATE t SET a = 999",
    "DROP TABLE t",
    "CREATE TABLE u (x)",
]


@pytest.mark.parametrize("sql", _WRITES)
def test_connection_is_read_only_without_the_keyword_check(db_tool, monkeypatch, sql):
    import agenttune.agentic.tools.builtin.sql as sql_module

    monkeypatch.setattr(sql_module, "check_read_only_sql", lambda _sql, **_kw: None)
    db_tool.execute(action="sql_db_query", input=sql)
    assert db_tool.query("SELECT a, note FROM t") == [(1, "drop table x")]
    assert db_tool.execute(action="sql_db_list_tables").output == "t"


def test_missing_database_file_is_an_error_and_is_not_created(tmp_path):
    path = tmp_path / "absent.db"
    tool = SQLDatabaseTool(f"sqlite:///{path}")
    result = tool.execute(action="sql_db_query", input="SELECT 1")
    assert not path.exists()
    assert not result.success or "Error" in str(result.output)


def test_path_with_spaces_and_special_characters_still_opens(tmp_path):
    path = tmp_path / "a dir" / "my db#1.db"
    path.parent.mkdir()
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (a)")
    conn.execute("INSERT INTO t VALUES (5)")
    conn.commit()
    conn.close()
    assert SQLDatabaseTool(f"sqlite:///{path}").query("SELECT a FROM t") == [(5,)]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; DELETE FROM t",
        "SELECT $$a;b$$",
        "SELECT 'a\\' ; DELETE FROM t",
        "SELECT 1 # comment",
        "SELECT 1 /*! DELETE FROM t */",
        "SELECT 1 /*M! DELETE FROM t */",
        "SELECT 1 /* plain comment */",
        "SELECT LOAD_FILE('/etc/passwd')",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT 1 --x",
        "SELECT query_to_xml('select 1', true, true, '')",
        "SELECT * FROM dblink('host=x', 'select 1') AS t(a int)",
        "SELECT pg_ls_dir('.')",
        "SELECT U&\"pg\\005f_read_file\"('/x')",
        "SELECT \"pg_read_file\"('/x')",
        "SELECT 1 UESCAPE '!'",
    ],
)
def test_strict_check_refuses_dialect_sensitive_text(sql):
    assert check_read_only_sql(sql, strict=True) is not None


@pytest.mark.parametrize(
    "sql", ["SELECT a FROM t", "select a from t;", "WITH x AS (SELECT 1) SELECT * FROM x"]
)
def test_strict_check_allows_plain_reads(sql):
    assert check_read_only_sql(sql, strict=True) is None


def test_non_sqlite_queries_need_a_stated_read_only_role():
    tool = SQLDatabaseTool("postgresql://user:pass@localhost/db")
    result = tool.execute(action="sql_db_query", input="SELECT 1")
    assert not result.success and "read-only database role" in result.error
