"""
database.py — DatabaseManager with dual PostgreSQL / SQLite support.
All data access in the project goes through this module.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import (
    DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD,
    USE_SQLITE_FALLBACK, SQLITE_PATH,
)


class DatabaseManager:
    """
    Thin wrapper around SQLAlchemy providing a consistent interface
    for both PostgreSQL and SQLite backends.
    """

    def __init__(self, use_fallback: bool | None = None):
        self._use_fallback = USE_SQLITE_FALLBACK if use_fallback is None else use_fallback
        self._engine: Engine | None = None

    # ── Connection ─────────────────────────────────────────────────────────

    @property
    def dialect(self) -> str:
        return "sqlite" if self._use_fallback else "postgresql"

    def get_engine(self) -> Engine:
        if self._engine is None:
            if self._use_fallback:
                SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
                url = f"sqlite:///{SQLITE_PATH}"
            else:
                url = (
                    f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}"
                    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
                )
            self._engine = create_engine(url, future=True)
        return self._engine

    def test_connection(self) -> bool:
        try:
            with self.get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            print(f"[DB] Connection failed: {exc}")
            return False

    # ── Query Execution ────────────────────────────────────────────────────

    def execute_query(self, sql: str, params: dict | None = None) -> pd.DataFrame:
        with self.get_engine().connect() as conn:
            return pd.read_sql(text(sql), conn, params=params)

    def execute_script(self, script_path: Path) -> None:
        """Execute a .sql file (DDL statements, no result set expected)."""
        sql_text = script_path.read_text(encoding="utf-8")
        statements = [s.strip() for s in sql_text.split(";") if s.strip()]
        with self.get_engine().begin() as conn:
            for stmt in statements:
                if stmt:
                    conn.execute(text(stmt))

    def bulk_insert(
        self,
        df: pd.DataFrame,
        table_name: str,
        if_exists: str = "append",
        chunksize: int | None = None,
    ) -> None:
        """
        Insert DataFrame into table.
        SQLite has a 32766 variable limit per statement, so chunk size is
        automatically limited to floor(32766 / n_columns) for SQLite.
        PostgreSQL handles larger batches efficiently.
        """
        if chunksize is None:
            n_cols = len(df.columns)
            if self._use_fallback:
                # SQLite limit: SQLITE_MAX_VARIABLE_NUMBER = 32766
                chunksize = max(1, 32766 // n_cols - 1)
            else:
                chunksize = 5_000

        df.to_sql(
            table_name,
            con=self.get_engine(),
            if_exists=if_exists,
            index=False,
            chunksize=chunksize,
            method="multi",
        )

    def table_exists(self, table_name: str) -> bool:
        from sqlalchemy import inspect
        insp = inspect(self.get_engine())
        return table_name in insp.get_table_names()

    def row_count(self, table_name: str) -> int:
        result = self.execute_query(f"SELECT COUNT(*) AS cnt FROM {table_name}")
        return int(result["cnt"].iloc[0])

    def close(self) -> None:
        if self._engine:
            self._engine.dispose()
            self._engine = None


def get_db_manager() -> DatabaseManager:
    """Factory function — reads USE_SQLITE_FALLBACK from config."""
    return DatabaseManager()
