"""MySQL connector: schema-as-knowledge -> Doc (source "mysql").

Indexes the SCHEMA of a MySQL/MariaDB server, not its rows: one document per
table (schema, columns, types, comments). Table rows are user data, not
knowledge — a row dump is not a RAG scenario — and the schema is the one
thing that makes sha256 incrementality honest here (a schema is stable, so
unchanged tables are skipped by the indexer). This is a deliberate design
decision, documented for the operator.

mysql-connector-python is imported LAZILY inside the factory (the boto3
pattern of the s3 connector): without the driver the factory raises
RuntimeError and the cycle continues (sync.py logs "[mysql] not created:
..."). The driver is never imported at module level and is NOT added to the
image requirements — the source is simply off unless the operator installs
it (pip install mysql-connector-python). The connection is opened in sync(),
NOT in the factory: a factory-time connect failure would make the source
"not created" and the indexer's orphan sweep would delete its already indexed
points, which a transient DB blip must never cause.

env:
- MYSQL_HOST (required), MYSQL_USER (required). No database is required: the
  walk reads information_schema, which is cross-database.
- MYSQL_PASSWORD (optional, secret).
- MYSQL_PORT (optional, default 3306).
- MYSQL_SCHEMAS (optional, comma-separated schema filter; empty = every
  non-system schema). The filter is PARAMETERIZED (`IN (%s, %s, ...)`
  placeholders), env values are never interpolated into the SQL.
Without host/user the source is not created.

The walk runs two queries (information_schema.tables and
information_schema.columns; the system schemas mysql/information_schema/
performance_schema/sys are excluded), groups the results in Python and builds
one document per table:
- id `mysql:{schema}.{table}`; title `{schema}.{table}`;
  url `mysql://{host}:{port}#{schema}.{table}` (a pseudo-URI without
  credentials — the source's address); kind "document"; space = schema.
- text: the `{schema}.{table}` header, the engine and the table comment (if
  any), then the column list `- {column} ({column_type}{, NOT NULL}
  {, default {default}}) {— {comment}}`.
- meta: schema, table, column_count, engine, table_comment.

Errors: ANY connection or query failure (including "Access denied") is
transient — the DB protocol does not reliably distinguish a bad credential
from a network failure, so every error here is collected and blocks the prune
at documents() (documented honestly). A partial schema snapshot is not a
useful document, so a query failure fails the whole cycle for this source
(nothing is yielded), never a half-built card.

Cap: MAX_TABLES = 2000 (on reaching — a log and the excess tables are
skipped). slug = host; state key `mysql:<host>`; incrementality — on the
indexer side: sha256 of the document text.
"""
import functools
from typing import Iterator

from .base import Doc, Source
from .registry import register_source

DEFAULT_PORT = 3306
CONNECT_TIMEOUT = 30          # mysql-connector connection_timeout, seconds
MAX_TABLES = 2000             # insurance cap on the tables indexed per cycle


def _parse_schemas(raw: str) -> list[str]:
    """MYSQL_SCHEMAS -> deduplicated schema list, order preserved."""
    schemas: list[str] = []
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if entry and entry not in schemas:
            schemas.append(entry)
    return schemas


class MySQLSource(Source):
    name = "mysql"
    kind = "document"

    def __init__(self, connect, host: str, port: int, schemas: list[str]):
        # connect: a zero-arg callable returning a DB-API connection — created
        # ONLY in the factory (lazy mysql.connector import) as a partial; a
        # fake is substituted in tests. Opening in sync(), not in the factory
        # (see the module docstring).
        self._connect = connect
        self.host = host
        self.port = port
        self.schemas = schemas
        self.slug = host
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # --------------------------------------------------------------- queries

    @staticmethod
    def _run(conn, sql: str, params: tuple | None) -> list:
        # mysql-connector returns tuples in the SELECT's column order
        cur = conn.cursor()
        try:
            if params is None:
                cur.execute(sql)
            else:
                cur.execute(sql, params)
            return list(cur.fetchall())
        finally:
            cur.close()

    def _schema_clause(self) -> tuple[str, tuple | None]:
        """The optional schema-filter clause: parameterized `IN (%s, ...)`
        placeholders, never interpolated. Returns (clause_sql, params|None)."""
        if self.schemas:
            placeholders = ", ".join(["%s"] * len(self.schemas))
            return f"\n  AND table_schema IN ({placeholders})", tuple(self.schemas)
        return "", None

    def _fetch_tables(self, conn) -> list:
        sql = (
            "SELECT table_schema, table_name, engine, table_comment\n"
            "FROM information_schema.tables\n"
            "WHERE table_type = 'BASE TABLE'\n"
            "  AND table_schema NOT IN ('mysql', 'information_schema',\n"
            "                           'performance_schema', 'sys')"
        )
        clause, params = self._schema_clause()
        return self._run(conn, sql + clause + "\nORDER BY table_schema, table_name", params)

    def _fetch_columns(self, conn) -> list:
        sql = (
            "SELECT table_schema, table_name, column_name, column_type,\n"
            "       is_nullable, column_default, column_comment, ordinal_position\n"
            "FROM information_schema.columns\n"
            "WHERE table_schema NOT IN ('mysql', 'information_schema',\n"
            "                           'performance_schema', 'sys')"
        )
        clause, params = self._schema_clause()
        return self._run(conn, sql + clause + "\nORDER BY table_schema, table_name, ordinal_position", params)

    # ----------------------------------------------------------- doc building

    def _build_docs(self, tables: list, columns: list) -> tuple[int, int, int]:
        """Group the two result sets and build one document per table.
        Returns (schemas, tables, columns) counts."""
        # tables: ordered {(schema, table): (engine, table_comment)}
        ordered: list[tuple[str, str]] = []
        table_info: dict[tuple[str, str], tuple[str, str]] = {}
        for schema, table, engine, table_comment in tables:
            key = (str(schema), str(table))
            if key not in table_info:
                ordered.append(key)
            table_info[key] = (str(engine) if engine else "",
                               str(table_comment).strip() if table_comment else "")
        kept: set[tuple[str, str]] | None = None
        if len(ordered) > MAX_TABLES:
            print(f"[mysql:{self.slug}] table cap {MAX_TABLES} reached — "
                  f"{len(ordered) - MAX_TABLES} more skipped", flush=True)
            ordered = ordered[:MAX_TABLES]
            kept = set(ordered)
        # columns grouped by (schema, table), in the query's ordinal order
        columns_by_table: dict[tuple[str, str], list] = {}
        for (tschema, ttable, col_name, column_type,
             is_nullable, col_default, col_comment, _pos) in columns:
            key = (str(tschema), str(ttable))
            if kept is not None and key not in kept:
                continue
            columns_by_table.setdefault(key, []).append(
                (col_name, column_type, is_nullable, col_default, col_comment))
        n_columns = 0
        for (schema, table) in ordered:
            engine, table_comment = table_info.get((schema, table), ("", ""))
            cols = columns_by_table.get((schema, table), [])
            col_lines: list[str] = []
            for (col_name, column_type, is_nullable, col_default,
                 col_comment) in cols:
                bits = [str(column_type)]
                if str(is_nullable) == "NO":
                    bits.append("NOT NULL")
                if col_default is not None and str(col_default).strip():
                    bits.append(f"default {col_default}")
                line = f"- {col_name} ({', '.join(bits)})"
                if col_comment and str(col_comment).strip():
                    line += f" — {str(col_comment).strip()}"
                col_lines.append(line)
            n_columns += len(cols)
            lines = [f"{schema}.{table}"]
            if engine:
                lines.append(f"Engine: {engine}")
            if table_comment:
                lines += ["", table_comment]
            if col_lines:
                lines += [""]
                lines += col_lines
            self._docs.append(Doc(
                id=f"mysql:{schema}.{table}",
                title=f"{schema}.{table}",
                url=f"mysql://{self.host}:{self.port}#{schema}.{table}",
                text="\n".join(lines),
                space=schema,
                kind=self.kind,
                meta={"schema": schema, "table": table,
                      "column_count": len(cols), "engine": engine,
                      "table_comment": table_comment},
            ))
        schemas = len({schema for (schema, _) in ordered})
        return schemas, len(ordered), n_columns

    # ----------------------------------------------------------------- sync

    def sync(self) -> None:
        """Connect, run the two schema queries, build one document per table.

        Every connection or query failure is transient (the DB protocol does
        not reliably separate an auth failure from a network failure): it is
        collected and blocks the prune at documents() — a DB blip must not
        remove already indexed schema cards.
        """
        self._docs = []
        self._errors = []
        try:
            conn = self._connect()
            try:
                tables = self._fetch_tables(conn)
                columns = self._fetch_columns(conn)
            finally:
                conn.close()
        except Exception as e:
            self._errors.append(f"mysql {self.host}:{self.port}: {e}")
            print(f"[mysql:{self.slug}] {e} — temporary error", flush=True)
            print(f"[mysql:{self.slug}] schemas 0, tables 0, columns 0, "
                  f"errors {len(self._errors)}", flush=True)
            return
        n_schemas, n_tables, n_columns = self._build_docs(tables, columns)
        print(f"[mysql:{self.slug}] schemas {n_schemas}, tables {n_tables}, "
              f"columns {n_columns}, errors {len(self._errors)}", flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # a transient connection/query failure blocks the cycle's prune
            # (sync.py: the walk is not complete), so a DB blip does not remove
            # already indexed schema cards
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"mysql: {len(self._errors)} failures: {preview}")


@register_source("mysql")
def create(env: dict) -> MySQLSource | None:
    """Gate: no host/user — no source (information_schema is cross-database,
    no database required). mysql.connector is imported lazily: its absence
    raises RuntimeError (sync.py logs "not created" and continues). The
    connection is deferred to sync() (a factory-time connect failure must not
    make the source "not created" and trigger the orphan sweep)."""
    host = (env.get("MYSQL_HOST") or "").strip()
    user = (env.get("MYSQL_USER") or "").strip()
    if not host or not user:
        return None
    try:
        import mysql.connector
    except ImportError as e:
        raise RuntimeError(
            "mysql-connector-python driver is not installed — the mysql "
            "source is disabled (pip install mysql-connector-python)"
        ) from e
    port = DEFAULT_PORT
    raw = (env.get("MYSQL_PORT") or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                port = parsed
        except ValueError:
            pass  # invalid value — default, documented in the module header
    schemas = _parse_schemas(env.get("MYSQL_SCHEMAS") or "")
    password = (env.get("MYSQL_PASSWORD") or "").strip()
    connect = functools.partial(
        mysql.connector.connect, host=host, port=port, user=user,
        password=password or None, database=None,
        connection_timeout=CONNECT_TIMEOUT)
    return MySQLSource(connect, host, port, schemas)