"""Adapters require an explicitly supplied server URL; never run on import."""

from redis import Redis
from sqlalchemy import URL, create_engine


def mysql_engine(*, host: str, user: str, password: str, database: str):
    url = URL.create(
        "mysql+pymysql", username=user, password=password, host=host, database=database
    )
    return create_engine(url, pool_size=4, max_overflow=0, pool_timeout=3, pool_pre_ping=True)


def put_cached_result(client: Redis, task_id: str, payload: str, *, ttl: int = 300) -> None:
    if ttl < 1:
        raise ValueError("ttl must be positive")
    client.set(f"task:{task_id}", payload, ex=ttl)


def increment_with_expiry(client: Redis, key: str, *, ttl: int) -> tuple[int, bool]:
    """MULTI/EXEC groups commands; this example refreshes TTL on every increment.

    It is not a fixed-window limiter, compare-and-set, or rollback transaction.
    """
    if ttl < 1:
        raise ValueError("ttl must be positive")
    with client.pipeline(transaction=True) as pipe:
        pipe.incr(key)
        pipe.expire(key, ttl)
        count, expiry_set = pipe.execute()
    return int(count), bool(expiry_set)
