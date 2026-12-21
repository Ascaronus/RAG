"""MySQL connector (rag.indexer.sources.mysql).

Fully offline: mysql-connector-python is NEVER imported. The factory tests
put a fake `mysql` package in sys.modules (parent module with the .connector
attribute, so `import mysql.connector` resolves to the fake), and the
document-model tests script a fake DB-API connection/cursor.
"""
import sys
import types

import pytest

from rag.indexer.sources import mysql

MYSQL_ENV = {"MYSQL_HOST": "db.example.com",
             "MYSQL_USER": "rag"}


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
            raise RuntimeError("Lost connection to MySQL server")
        if not self._conn.results:
            return []
        return self._conn.results.pop(0)

    def close(self):
        self.closed = True


class _FakeConn:
    """Scripted DB-API connection: one tuple-row result set per fetchall."""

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
def fake_mysql_driver(monkeypatch):
    """A fake `mysql` package in sys.modules: the parent module carries the
    .connector attribute, so `import mysql.connector` binds the fake."""
    parent = types.ModuleType("mysql")
    connector = types.ModuleType("mysql.connector")
    connector.connect_calls: list[dict] = []
    connector.conn: _FakeConn | None = None

    def fake_connect(**kwargs):
        connector.connect_calls.append(kwargs)
        if connector.conn is None:
            raise RuntimeError("Can't connect to MySQL server")
        return connector.conn

    connector.connect = fake_connect
    parent.connector = connector
    monkeypatch.setitem(sys.modules, "mysql", parent)
    monkeypatch.setitem(sys.modules, "mysql.connector", connector)
    return connector


def _src(fake_mysql_driver, env_extra=None, results=()):
    fake_mysql_driver.conn = _FakeConn(results)
    env = dict(MYSQL_ENV)
    if env_extra:
        env.update(env_extra)
    src = mysql.create(env)
    assert src is not None
    return src


def _results():
    """Two scripted result sets: tables, columns (tuple rows, fixed order)."""
    return [
        [("shop", "users", "InnoDB", "Users of the shop"),
         ("shop", "orders", "InnoDB", ""),
         ("crm", "deals", "MyISAM", None)],
        [("shop", "users", "id", "int", "NO", None, "Primary key", 1),
         ("shop", "users", "email", "varchar(255)", "YES", None, None, 2),
         ("shop", "orders", "total", "decimal(10,2)", "NO", "0", None, 1),
         ("crm", "deals", "name", "varchar(100)", "YES", None, None, 1)],
    ]


# =================================================================== gate

def test_gate_requires_host_and_user():
    # no database required: information_schema is cross-database
    assert mysql.create({}) is None
    assert mysql.create({"MYSQL_HOST": "h"}) is None
    assert mysql.create({"MYSQL_USER": "u"}) is None


def test_gate_runs_before_the_driver_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "mysql.connector", None)
    assert mysql.create({}) is None


def test_factory_without_driver_raises_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "mysql.connector", None)
    with pytest.raises(RuntimeError, match="mysql-connector-python"):
        mysql.create(dict(MYSQL_ENV))


def test_driver_is_not_imported_at_module_level():
    # the module imports fine without the driver: a top-level
    # `import mysql.connector` would have failed
    assert not hasattr(mysql, "mysql")


# ================================================================ factory

def test_factory_attributes(fake_mysql_driver):
    src = _src(fake_mysql_driver)
    assert src.name == "mysql"
    assert src.kind == "document"
    assert src.host == "db.example.com"
    assert src.port == mysql.DEFAULT_PORT == 3306
    assert src.schemas == []
    assert src.slug == "db.example.com"


def test_factory_port_override_and_invalid(fake_mysql_driver):
    assert _src(fake_mysql_driver, {"MYSQL_PORT": "3307"}).port == 3307
    assert _src(fake_mysql_driver, {"MYSQL_PORT": "xyz"}).port == 3306
    assert _src(fake_mysql_driver, {"MYSQL_PORT": "-1"}).port == 3306


def test_factory_schemas_parsed(fake_mysql_driver):
    src = _src(fake_mysql_driver, {"MYSQL_SCHEMAS": " shop, crm,shop, "})
    assert src.schemas == ["shop", "crm"]


def test_factory_connect_kwargs(fake_mysql_driver):
    src = _src(fake_mysql_driver, {"MYSQL_PASSWORD": "secret-pass"})
    src.sync()
    (kwargs,) = fake_mysql_driver.connect_calls
    assert kwargs == {
        "host": "db.example.com", "port": 3306, "user": "rag",
        "password": "secret-pass", "database": None,
        "connection_timeout": mysql.CONNECT_TIMEOUT,
    }


def test_factory_empty_password_is_none(fake_mysql_driver):
    src = _src(fake_mysql_driver)
    src.sync()
    (kwargs,) = fake_mysql_driver.connect_calls
    assert kwargs["password"] is None


# ========================================================= document model

def test_grouping_builds_one_doc_per_table(fake_mysql_driver):
    src = _src(fake_mysql_driver, results=_results())
    src.sync()
    docs = {d.id: d for d in src.documents()}
    assert set(docs) == {"mysql:shop.users", "mysql:shop.orders",
                         "mysql:crm.deals"}
    doc = docs["mysql:shop.users"]
    assert doc.title == "shop.users"
    assert doc.url == "mysql://db.example.com:3306#shop.users"
    assert doc.space == "shop"
    assert doc.kind == "document"
    assert doc.meta["column_count"] == 2
    assert doc.meta["engine"] == "InnoDB"
    assert doc.meta["table_comment"] == "Users of the shop"
    lines = doc.text.splitlines()
    assert lines[0] == "shop.users"
    assert lines[1] == "Engine: InnoDB"
    assert lines[2] == ""
    assert lines[3] == "Users of the shop"
    assert lines[4] == ""
    assert lines[5] == "- id (int, NOT NULL) — Primary key"
    assert lines[6] == "- email (varchar(255))"


def test_table_without_comment_or_engine(fake_mysql_driver):
    src = _src(fake_mysql_driver, results=_results())
    src.sync()
    doc = {d.id: d for d in src.documents()}["mysql:shop.orders"]
    assert doc.meta["table_comment"] == ""
    assert doc.text.splitlines() == [
        "shop.orders", "Engine: InnoDB", "",
        "- total (decimal(10,2), NOT NULL, default 0)"]


def test_schema_order_preserved(fake_mysql_driver):
    src = _src(fake_mysql_driver, results=_results())
    src.sync()
    assert [d.id for d in src.documents()] == [
        "mysql:shop.users", "mysql:shop.orders", "mysql:crm.deals"]


def test_schema_filter_is_parameterized(fake_mysql_driver):
    src = _src(fake_mysql_driver, {"MYSQL_SCHEMAS": "shop,crm"},
               results=[[], []])
    src.sync()
    # every query carries the parameterized IN placeholders; the env values
    # never enter the SQL text
    assert len(fake_mysql_driver.conn.executions) == 2
    for sql, params in fake_mysql_driver.conn.executions:
        assert "IN (%s, %s)" in sql
        assert params == ("shop", "crm")
        assert "shop" not in sql


def test_no_schema_filter_means_no_params(fake_mysql_driver):
    src = _src(fake_mysql_driver, results=[[], []])
    src.sync()
    for sql, params in fake_mysql_driver.conn.executions:
        assert params is None
        assert "IN (%s" not in sql


def test_max_tables_cap(monkeypatch, fake_mysql_driver, capsys):
    monkeypatch.setattr(mysql, "MAX_TABLES", 2)
    tables = [("s", f"t{i}", "InnoDB", "") for i in range(5)]
    src = _src(fake_mysql_driver, results=[tables, []])
    src.sync()
    assert len(list(src.documents())) == 2
    assert "table cap 2 reached" in capsys.readouterr().out


def test_sync_summary(capsys, fake_mysql_driver):
    src = _src(fake_mysql_driver, results=_results())
    src.sync()
    out = capsys.readouterr().out
    assert ("[mysql:db.example.com] schemas 2, tables 3, columns 4, "
            "errors 0") in out


# ================================================================= errors

def test_connection_error_blocks_prune(fake_mysql_driver):
    src = mysql.create(dict(MYSQL_ENV))
    src.sync()  # must not raise: the failure is collected
    assert len(src._errors) == 1
    assert "Can't connect" in src._errors[0]
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


def test_query_error_blocks_prune(fake_mysql_driver):
    conn = _FakeConn(_results(), fail_at=2)
    fake_mysql_driver.conn = conn
    src = mysql.create(dict(MYSQL_ENV))
    src.sync()  # must not raise
    assert len(src._errors) == 1
    assert "Lost connection" in src._errors[0]
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


def test_empty_database_does_not_crash(fake_mysql_driver, capsys):
    src = _src(fake_mysql_driver, results=[[], []])
    src.sync()
    assert list(src.documents()) == []
    assert ("[mysql:db.example.com] schemas 0, tables 0, columns 0, "
            "errors 0") in capsys.readouterr().out


def test_connection_and_cursors_closed(fake_mysql_driver):
    src = _src(fake_mysql_driver, results=[[], []])
    src.sync()
    conn = fake_mysql_driver.conn
    assert conn.closed
    assert len(conn.cursors) == 2
    assert all(cur.closed for cur in conn.cursors)