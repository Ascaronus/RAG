"""PostgreSQL connector: schema-as-knowledge -> Doc (source "postgres").

Indexes the SCHEMA of a PostgreSQL database, not its rows: one document per
table (schema, columns, types, comments). Table rows are user data, not
knowledge — a row dump is not a RAG scenario — and the schema is the one
thing that makes sha256 incrementality honest here (a schema is stable, so
unchanged tables are skipped by the indexer). This is a deliberate design
decision, documented for the operator.

psycopg2 is imported LAZILY inside the factory (the boto3 pattern of the s3
connector): without the driver the factory raises RuntimeError and the cycle
continues (sync.py logs "[postgres] not created: ..."). The driver is never
imported at module level and is NOT added to the image requirements — the
source is simply off unless the operator installs it (pip install
psycopg2-binary). The connection is opened in sync(), NOT in the factory: a
factory-time connect failure would make the source "not created" and the
indexer's orphan sweep would delete its already indexed points, which a
transient DB blip must never cause.

env:
- POSTGRES_HOST (required), POSTGRES_DB (required), POSTGRES_USER (required).
- POSTGRES_PASSWORD (optional, secret).
- POSTGRES_PORT (optional, default 5432).
- POSTGRES_SCHEMAS (optional, comma-separated schema filter; empty = every
  non-system schema). The filter is PARAMETERIZED (`= ANY(%s)`), env values
  are never interpolated into the SQL.
Without host/db/user the source is not created.

The walk runs three queries (tables + table comments, columns, column
comments — system catalogs and information_schema), groups the results in
Python and builds one document per table:
- id `pg:{schema}.{table}`; title `{schema}.{table}`;
  url `postgresql://{host}:{port}/{db}#{schema}.{table}` (a pseudo-URI without
  credentials — the source's address); kind "document"; space = schema.
- text: the `{schema}.{table}` header, the table comment (if any), then the
  column list `- {column} ({data_type}{, NOT NULL}{, default {default}})
  {— {comment}}`.
- meta: schema, table, column_count, table_comment.

Errors: ANY connection or query failure (including "password authentication
failed") is transient — the DB protocol does not reliably distinguish a bad
credential from a network failure, so every error here is collected and
blocks the prune at documents() (documented honestly). A partial schema
snapshot is not a useful document, so a query failure fails the whole cycle
for this source (nothing is yielded), never a half-built card.

Cap: MAX_TABLES = 2000 (on reaching — a log and the excess tables are
skipped). slug = host; state key `postgres:<host>`; incrementality — on the
indexer side: sha256 of the document text.
"""
import functools
from typing import Iterator

from .base import Doc, Source
from .registry import register_source

DEFAULT_PORT = 5432
CONNECT_TIMEOUT = 30          # psycopg2 connect_timeout, seconds
MAX_TABLES = 2000             # insurance cap on the tables indexed per cycle


def _parse_schemas(raw: str) -> list[str]:
    """POSTGRES_SCHEMAS -> deduplicated schema list, order preserved."""
    schemas: list[str] = []
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if entry and entry not in schemas:
            schemas.append(entry)
    return schemas


class PostgresSource(Source):
    name = "postgres"
    kind = "document"

    def __init__(self, connect, host: str, port: int, database: str,
                 schemas: list[str]):
        # connect: a zero-arg callable returning a DB-API connection — created
        # ONLY in the factory (lazy psycopg2 import) as a partial; a fake is
        # substituted in tests. Opening in sync(), not in the factory (see the
        # module docstring).
        self._connect = connect
        self.host = host
        self.port = port
        self.database = database
        self.schemas = schemas
        self.slug = host
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # --------------------------------------------------------------- queries

    @staticmethod
    def _run(conn, sql: str, params: tuple | None) -> list:
        cur = conn.cursor()
        try:
            if params is None:
                cur.execute(sql)
            else:
                cur.execute(sql, params)
            return list(cur.fetchall())
        finally:
            cur.close()

    def _schema_clause(self, column: str) -> tuple[str, tuple | None]:
        """The optional schema-filter clause: parameterized `= ANY(%s)`, never
        interpolated. Returns (clause_sql, params_or_None)."""
        if self.schemas:
            return f"\n  AND {column} = ANY(%s)", (self.schemas,)
        return "", None

    def _fetch_tables(self, conn) -> list:
        sql = (
            "SELECT n.nspname, c.relname, obj_description(c.oid)\n"
            "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace\n"
            "WHERE c.relkind = 'r'\n"
            "  AND n.nspname NOT IN ('pg_catalog', 'information_schema')"
        )
        clause, params = self._schema_clause("n.nspname")
        return self._run(conn, sql + clause + "\nORDER BY 1, 2", params)

    def _fetch_columns(self, conn) -> list:
        sql = (
            "SELECT table_schema, table_name, column_name, data_type,\n"
            "       is_nullable, column_default, ordinal_position\n"
            "FROM information_schema.columns\n"
            "WHERE table_schema NOT IN ('pg_catalog', 'information_schema')"
        )
        clause, params = self._schema_clause("table_schema")
        return self._run(conn, sql + clause + "\nORDER BY 1, 2, 7", params)

    def _fetch_comments(self, conn) -> list:
        sql = (
            "SELECT n.nspname, c.relname, a.attname, col_description(c.oid, a.attnum)\n"
            "FROM pg_class c\n"
            "JOIN pg_namespace n ON n.oid = c.relnamespace\n"
            "JOIN pg_attribute a ON a.attrelid = c.oid\n"
            "WHERE c.relkind = 'r' AND a.attnum > 0 AND NOT a.attisdropped\n"
            "  AND n.nspname NOT IN ('pg_catalog', 'information_schema')"
        )
        clause, params = self._schema_clause("n.nspname")
        return self._run(conn, sql + clause + "\nORDER BY 1, 2, 3", params)

    # ----------------------------------------------------------- doc building

    def _build_docs(self, tables: list, columns: list, comments: list) -> tuple[int, int, int]:
        """Group the three result sets and build one document per table.
        Returns (schemas, tables, columns) counts."""
        # tables: ordered {(schema, table): comment}
        ordered: list[tuple[str, str]] = []
        table_comment: dict[tuple[str, str], str] = {}
        for schema, table, comment in tables:
            key = (str(schema), str(table))
            if key not in table_comment:
                ordered.append(key)
            table_comment[key] = str(comment).strip() if comment else ""
        kept: set[tuple[str, str]] | None = None
        if len(ordered) > MAX_TABLES:
            print(f"[postgres:{self.slug}] table cap {MAX_TABLES} reached — "
                  f"{len(ordered) - MAX_TABLES} more skipped", flush=True)
            ordered = ordered[:MAX_TABLES]
            kept = set(ordered)
        # columns grouped by (schema, table), in the query's ordinal order
        columns_by_table: dict[tuple[str, str], list] = {}
        for (tschema, ttable, col_name, data_type,
             is_nullable, col_default, _pos) in columns:
            key = (str(tschema), str(ttable))
            if kept is not None and key not in kept:
                continue
            columns_by_table.setdefault(key, []).append(
                (col_name, data_type, is_nullable, col_default))
        # column comments
        col_comment: dict[tuple[str, str, str], str] = {}
        for (cschema, ctable, col_name, comment) in comments:
            if comment:
                col_comment[(str(cschema), str(ctable),
                             str(col_name))] = str(comment).strip()
        n_columns = 0
        for (schema, table) in ordered:
            cols = columns_by_table.get((schema, table), [])
            col_lines: list[str] = []
            for (col_name, data_type, is_nullable, col_default) in cols:
                bits = [str(data_type)]
                if str(is_nullable) == "NO":
                    bits.append("NOT NULL")
                if col_default is not None and str(col_default).strip():
                    bits.append(f"default {col_default}")
                line = f"- {col_name} ({', '.join(bits)})"
                comment = col_comment.get((schema, table, str(col_name)))
                if comment:
                    line += f" — {comment}"
                col_lines.append(line)
            n_columns += len(cols)
            lines = [f"{schema}.{table}"]
            comment = table_comment.get((schema, table), "")
            if comment:
                lines += ["", comment]
            if col_lines:
                lines += [""]
                lines += col_lines
            self._docs.append(Doc(
                id=f"pg:{schema}.{table}",
                title=f"{schema}.{table}",
                url=(f"postgresql://{self.host}:{self.port}/"
                     f"{self.database}#{schema}.{table}"),
                text="\n".join(lines),
                space=schema,
                kind=self.kind,
                meta={"schema": schema, "table": table,
                      "column_count": len(cols), "table_comment": comment},
            ))
        schemas = len({schema for (schema, _) in ordered})
        return schemas, len(ordered), n_columns

    # ----------------------------------------------------------------- sync

    def sync(self) -> None:
        """Connect, run the three schema queries, build one document per table.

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
                comments = self._fetch_comments(conn)
            finally:
                conn.close()
        except Exception as e:
            self._errors.append(
                f"postgres {self.host}:{self.port}/{self.database}: {e}")
            print(f"[postgres:{self.slug}] {e} — temporary error", flush=True)
            print(f"[postgres:{self.slug}] schemas 0, tables 0, columns 0, "
                  f"errors {len(self._errors)}", flush=True)
            return
        n_schemas, n_tables, n_columns = self._build_docs(tables, columns, comments)
        print(f"[postgres:{self.slug}] schemas {n_schemas}, tables {n_tables}, "
              f"columns {n_columns}, errors {len(self._errors)}", flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # a transient connection/query failure blocks the cycle's prune
            # (sync.py: the walk is not complete), so a DB blip does not remove
            # already indexed schema cards
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"postgres: {len(self._errors)} failures: {preview}")


@register_source("postgres")
def create(env: dict) -> PostgresSource | None:
    """Gate: no host/db/user — no source. psycopg2 is imported lazily: its
    absence raises RuntimeError (sync.py logs "not created" and continues).
    The connection is deferred to sync() (a factory-time connect failure must
    not make the source "not created" and trigger the orphan sweep)."""
    host = (env.get("POSTGRES_HOST") or "").strip()
    database = (env.get("POSTGRES_DB") or "").strip()
    user = (env.get("POSTGRES_USER") or "").strip()
    if not host or not database or not user:
        return None
    try:
        import psycopg2
    except ImportError as e:
        raise RuntimeError(
            "psycopg2 driver is not installed — the postgres source is "
            "disabled (pip install psycopg2-binary)"
        ) from e
    port = DEFAULT_PORT
    raw = (env.get("POSTGRES_PORT") or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                port = parsed
        except ValueError:
            pass  # invalid value — default, documented in the module header
    schemas = _parse_schemas(env.get("POSTGRES_SCHEMAS") or "")
    password = (env.get("POSTGRES_PASSWORD") or "").strip()
    connect = functools.partial(
        psycopg2.connect, host=host, port=port, dbname=database,
        user=user, password=password or None, connect_timeout=CONNECT_TIMEOUT)
    return PostgresSource(connect, host, port, database, schemas)