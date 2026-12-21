"""PostgreSQL connector (rag.indexer.sources.postgres).

Fully offline: psycopg2 is NEVER imported. The factory tests put a fake
psycopg2 module in sys.modules (the fake_boto3 pattern of test_s3), and the
document-model tests script a fake DB-API connection/cursor that the fake
driver hands out — the tests never need the network or the real driver.
"""
import sys
import types

import pytest

from rag.indexer.sources import postgres

PG_ENV = {"POSTGRES_HOST": "db.example.com",
          "POSTGRES_DB": "appdb",
          "POSTGRES_USER": "rag"}


# ---------------------------------------------------------------- helpers

class _FakeCursor:
    def __init__(self, conn):
        self._conn = conn
        self.closed = False

    def execute(self, sql, params=None):
        self._conn.executions.append((sql, params))

    def fetchall(self):
        self._conn._fetch_calls += 1
        if self._conn.fail_at == self._conn._fetch_calls:
            raise RuntimeError("server closed the connection unexpectedly")
        if not self._conn.results:
            return []
        return self._conn.results.pop(0)

    def close(self):
        self.closed = True


class _FakeConn:
    """Scripted DB-API connection: one result set per cursor.fetchall.

    `fail_at`: the Nth fetchall call raises (1-based) — for the transient
    query-failure test.
    """

    def __init__(self, results=(), fail_at=None):
        self.results = list(results)
        self.executions: list[tuple[str, tuple | None]] = []
        self.cursors: list[_FakeCursor] = []
        self.closed = False
        self.fail_at = fail_at
        self._fetch_calls = 0

    def cursor(self):
        cur = _FakeCursor(self)
        self.cursors.append(cur)
        return cur

    def close(self):
        self.closed = True


@pytest.fixture
def fake_psycopg2(monkeypatch):
    """A fake psycopg2 module in sys.modules (the fake_boto3 pattern of
    test_s3): connect() records its kwargs and hands out the scripted conn."""
    module = types.ModuleType("psycopg2")
    module.connect_calls: list[dict] = []
    module.conn: _FakeConn | None = None

    def fake_connect(**kwargs):
        module.connect_calls.append(kwargs)
        if module.conn is None:
            raise RuntimeError("connection refused")
        return module.conn

    module.connect = fake_connect
    monkeypatch.setitem(sys.modules, "psycopg2", module)
    return module


def _src(fake_psycopg2, env_extra=None, results=()):
    fake_psycopg2.conn = _FakeConn(results)
    env = dict(PG_ENV)
    if env_extra:
        env.update(env_extra)
    src = postgres.create(env)
    assert src is not None
    return src


def _results():
    """Three scripted result sets: tables, columns, column comments."""
    return [
        [("public", "users", "Users of the system"),
         ("public", "orders", None),
         ("audit", "log", "Audit log")],
        [("public", "users", "id", "integer", "NO", "nextval('users_id_seq')", 1),
         ("public", "users", "email", "character varying", "YES", None, 2),
         ("public", "orders", "total", "numeric", "YES", "0", 1),
         ("audit", "log", "message", "text", "NO", None, 1)],
        [("public", "users", "id", "Primary key"),
         ("public", "users", "email", None)],
    ]


# =================================================================== gate

def test_gate_requires_host_db_user():
    assert postgres.create({}) is None
    assert postgres.create({"POSTGRES_HOST": "h"}) is None
    assert postgres.create({"POSTGRES_HOST": "h", "POSTGRES_DB": "d"}) is None
    assert postgres.create({"POSTGRES_DB": "d", "POSTGRES_USER": "u"}) is None


def test_gate_runs_before_the_driver_import(monkeypatch):
    # no entry: the source is not created even when psycopg2 cannot be imported
    monkeypatch.setitem(sys.modules, "psycopg2", None)
    assert postgres.create({}) is None


def test_factory_without_driver_raises_clear_error(monkeypatch):
    # None in sys.modules makes `import psycopg2` raise ImportError even when
    # the real package is installed: the test works in both environments
    monkeypatch.setitem(sys.modules, "psycopg2", None)
    with pytest.raises(RuntimeError, match="psycopg2"):
        postgres.create(dict(PG_ENV))


def test_driver_is_not_imported_at_module_level():
    # the module imports fine without the driver (the whole suite runs
    # without it): a top-level `import psycopg2` would have failed
    assert not hasattr(postgres, "psycopg2")


# ================================================================ factory

def test_factory_attributes(fake_psycopg2):
    src = _src(fake_psycopg2)
    assert src.name == "postgres"
    assert src.kind == "document"
    assert src.host == "db.example.com"
    assert src.port == postgres.DEFAULT_PORT == 5432
    assert src.database == "appdb"
    assert src.schemas == []
    assert src.slug == "db.example.com"


def test_factory_port_override_and_invalid(fake_psycopg2):
    assert _src(fake_psycopg2, {"POSTGRES_PORT": "6543"}).port == 6543
    assert _src(fake_psycopg2, {"POSTGRES_PORT": "abc"}).port == 5432
    assert _src(fake_psycopg2, {"POSTGRES_PORT": "0"}).port == 5432


def test_factory_schemas_parsed(fake_psycopg2):
    src = _src(fake_psycopg2, {"POSTGRES_SCHEMAS": " public, audit,public, "})
    assert src.schemas == ["public", "audit"]


def test_factory_connect_kwargs(fake_psycopg2):
    src = _src(fake_psycopg2, {"POSTGRES_PASSWORD": "secret-pass"})
    src.sync()
    (kwargs,) = fake_psycopg2.connect_calls
    assert kwargs == {
        "host": "db.example.com", "port": 5432, "dbname": "appdb",
        "user": "rag", "password": "secret-pass",
        "connect_timeout": postgres.CONNECT_TIMEOUT,
    }


def test_factory_empty_password_is_none(fake_psycopg2):
    src = _src(fake_psycopg2)
    src.sync()
    (kwargs,) = fake_psycopg2.connect_calls
    assert kwargs["password"] is None


# ========================================================= document model

def test_grouping_builds_one_doc_per_table(fake_psycopg2):
    src = _src(fake_psycopg2, results=_results())
    src.sync()
    docs = {d.id: d for d in src.documents()}
    assert set(docs) == {"pg:public.users", "pg:public.orders", "pg:audit.log"}
    doc = docs["pg:public.users"]
    assert doc.title == "public.users"
    assert doc.url == "postgresql://db.example.com:5432/appdb#public.users"
    assert doc.space == "public"
    assert doc.kind == "document"
    assert doc.meta["column_count"] == 2
    assert doc.meta["table_comment"] == "Users of the system"
    lines = doc.text.splitlines()
    assert lines[0] == "public.users"
    assert lines[1] == ""
    assert lines[2] == "Users of the system"
    assert ("- id (integer, NOT NULL, default nextval('users_id_seq'))"
            " — Primary key") in lines
    assert "- email (character varying)" in lines


def test_table_without_comment(fake_psycopg2):
    src = _src(fake_psycopg2, results=_results())
    src.sync()
    doc = {d.id: d for d in src.documents()}["pg:public.orders"]
    assert doc.meta["table_comment"] == ""
    assert doc.text.splitlines() == [
        "public.orders", "", "- total (numeric, default 0)"]


def test_schema_order_preserved(fake_psycopg2):
    src = _src(fake_psycopg2, results=_results())
    src.sync()
    assert [d.id for d in src.documents()] == [
        "pg:public.users", "pg:public.orders", "pg:audit.log"]


def test_schema_filter_is_parameterized(fake_psycopg2):
    src = _src(fake_psycopg2, {"POSTGRES_SCHEMAS": "public"},
               results=[[], [], []])
    src.sync()
    # every query carries the parameterized ANY clause; the env value never
    # enters the SQL text
    assert len(fake_psycopg2.conn.executions) == 3
    for sql, params in fake_psycopg2.conn.executions:
        assert "= ANY(%s)" in sql
        assert params == (["public"],)
        assert "public" not in sql


def test_no_schema_filter_means_no_params(fake_psycopg2):
    src = _src(fake_psycopg2, results=[[], [], []])
    src.sync()
    for sql, params in fake_psycopg2.conn.executions:
        assert params is None
        assert "= ANY" not in sql


def test_max_tables_cap(monkeypatch, fake_psycopg2, capsys):
    monkeypatch.setattr(postgres, "MAX_TABLES", 2)
    tables = [("s", f"t{i}", None) for i in range(5)]
    src = _src(fake_psycopg2, results=[tables, [], []])
    src.sync()
    assert len(list(src.documents())) == 2
    assert "table cap 2 reached" in capsys.readouterr().out


def test_sync_summary(capsys, fake_psycopg2):
    src = _src(fake_psycopg2, results=_results())
    src.sync()
    out = capsys.readouterr().out
    assert ("[postgres:db.example.com] schemas 2, tables 3, columns 4, "
            "errors 0") in out


# ================================================================= errors

def test_connection_error_blocks_prune(fake_psycopg2):
    # conn stays None: fake_connect raises on every attempt
    src = postgres.create(dict(PG_ENV))
    src.sync()  # must not raise: the failure is collected
    assert len(src._errors) == 1
    assert "connection refused" in src._errors[0]
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    assert docs == []   # a partial schema snapshot is never a document


def test_query_error_blocks_prune(fake_psycopg2):
    conn = _FakeConn(_results(), fail_at=2)
    fake_psycopg2.conn = conn
    src = postgres.create(dict(PG_ENV))
    src.sync()  # must not raise
    assert len(src._errors) == 1
    assert "server closed" in src._errors[0]
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


def test_empty_database_does_not_crash(fake_psycopg2, capsys):
    src = _src(fake_psycopg2, results=[[], [], []])
    src.sync()
    assert list(src.documents()) == []
    assert ("[postgres:db.example.com] schemas 0, tables 0, columns 0, "
            "errors 0") in capsys.readouterr().out


def test_connection_and_cursors_closed(fake_psycopg2):
    src = _src(fake_psycopg2, results=[[], [], []])
    src.sync()
    conn = fake_psycopg2.conn
    assert conn.closed
    assert len(conn.cursors) == 3
    assert all(cur.closed for cur in conn.cursors)