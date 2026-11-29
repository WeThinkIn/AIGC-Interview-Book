"""SQLAlchemy 2.x transaction and parameter binding examples."""

from collections.abc import Iterator
from typing import Any

from sqlalchemy import Engine, text


def create_schema(engine: Engine) -> None:
    # A small portable demonstration schema, not a production migration system.
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, label VARCHAR(200) NOT NULL)"
            )
        )


def insert_runs(engine: Engine, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with engine.begin() as connection:
        connection.execute(text("INSERT INTO runs (id, label) VALUES (:id, :label)"), rows)


def find_runs(engine: Engine, label: str, *, batch_size: int = 100) -> Iterator[list[dict]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    with engine.connect() as connection:
        with connection.execution_options(stream_results=True).execute(
            text("SELECT id, label FROM runs WHERE label = :label ORDER BY id"),
            {"label": label},
        ) as result:
            for partition in result.mappings().partitions(batch_size):
                yield [dict(row) for row in partition]


def pandas_chunks(engine: Engine, *, batch_size: int = 100):
    import pandas as pd

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    with engine.connect().execution_options(stream_results=True) as connection:
        yield from pd.read_sql_query(
            text("SELECT id, label FROM runs ORDER BY id"), connection, chunksize=batch_size
        )
