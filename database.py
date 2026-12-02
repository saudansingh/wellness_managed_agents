import os
import time
from contextlib import contextmanager

import psycopg2
from psycopg2 import pool
from psycopg2.extras import RealDictCursor

_connection_pool = None
_last_used = {}  # id(conn) -> time.monotonic() of last release

IDLE_CHECK_SECONDS = 30   # only ping a connection if it sat idle longer than this
POOL_WAIT_SECONDS = 5     # how long to wait for a free connection before giving up
HISTORY_MAX_CHARS = 1200  # per message; plans are longer than the old 400-char cut


class UserNotFoundError(Exception):
    """Raised when a chat request arrives for a user_id that was never onboarded."""


# =========================================================
# Connection management
# =========================================================
def _build_dsn() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set. Add your Neon connection string as an env var.")
    if "sslmode" not in url:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}sslmode=require"
    return url


def initialize_database():
    """Creates the connection pool and necessary tables if they do not exist.
    Raises on failure so a broken database stops startup instead of failing later."""
    global _connection_pool

    if _connection_pool is None:
        _connection_pool = pool.ThreadedConnectionPool(
            1, 10, _build_dsn(),
            keepalives=1,
            keepalives_idle=30,
            keepalives_interval=10,
            keepalives_count=3,
        )

    commands = (
        """
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            age INTEGER NOT NULL,
            weight_kg REAL NOT NULL,
            injuries TEXT,
            goals TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS weekly_plans (
            plan_id SERIAL PRIMARY KEY,
            user_id TEXT REFERENCES users(user_id) ON DELETE CASCADE,
            week_number INTEGER NOT NULL,
            workout_plan TEXT NOT NULL,
            yoga_plan TEXT NOT NULL,
            diet_plan TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(user_id, week_number)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS conversation_messages (
            message_id SERIAL PRIMARY KEY,
            user_id TEXT REFERENCES users(user_id) ON DELETE CASCADE,
            role TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """,
        # Speeds up get_recent_history, which filters by user and sorts by newest.
        """
        CREATE INDEX IF NOT EXISTS idx_conversation_user_msg
        ON conversation_messages (user_id, message_id DESC);
        """,
    )

    with db_cursor(commit=True) as cur:
        for command in commands:
            cur.execute(command)
    print("✅ Neon Postgres database initialized successfully (pooled).")


def _is_alive(conn) -> bool:
    if conn.closed:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1;")
        return True
    except (psycopg2.OperationalError, psycopg2.InterfaceError):
        return False


def get_db_connection():
    """
    Borrows a connection from the pool.
    - Waits briefly if the pool is exhausted instead of failing immediately.
    - Only runs the SELECT 1 liveness check when the connection has been idle,
      so busy requests don't pay an extra round trip on every checkout.
    """
    if _connection_pool is None:
        raise RuntimeError("Connection pool not initialized. Call initialize_database() first.")

    deadline = time.monotonic() + POOL_WAIT_SECONDS
    conn = None
    for _ in range(3):  # at most 3 attempts to land on a healthy connection
        while True:
            try:
                conn = _connection_pool.getconn()
                break
            except pool.PoolError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)

        last = _last_used.get(id(conn))
        needs_check = conn.closed or last is None or (time.monotonic() - last) > IDLE_CHECK_SECONDS
        if not needs_check or _is_alive(conn):
            return conn

        # Neon dropped the idle socket: discard it and try again.
        _last_used.pop(id(conn), None)
        _connection_pool.putconn(conn, close=True)

    return _connection_pool.getconn()


def release_db_connection(conn):
    if _connection_pool is None or conn is None:
        return
    try:
        _last_used[id(conn)] = time.monotonic()
        _connection_pool.putconn(conn)  # putconn rolls back any open transaction
    except Exception:
        pass


@contextmanager
def db_cursor(dict_rows: bool = False, commit: bool = False):
    """Checks out a connection, yields a cursor, and always returns the connection."""
    conn = get_db_connection()
    try:
        cur = conn.cursor(cursor_factory=RealDictCursor) if dict_rows else conn.cursor()
        try:
            yield cur
            if commit:
                conn.commit()
        finally:
            cur.close()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        release_db_connection(conn)


def ping_database():
    """Cheap query used by the keep-warm health endpoint."""
    with db_cursor() as cur:
        cur.execute("SELECT 1;")


# =========================================================
# Users
# =========================================================
def save_user_profile(user_id: str, age: int, weight: float, injuries: str, goals: str):
    query = """
        INSERT INTO users (user_id, age, weight_kg, injuries, goals)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (user_id)
        DO UPDATE SET
            age = EXCLUDED.age,
            weight_kg = EXCLUDED.weight_kg,
            injuries = EXCLUDED.injuries,
            goals = EXCLUDED.goals;
    """
    with db_cursor(commit=True) as cur:
        cur.execute(query, (user_id, age, weight, injuries, goals))


_PROFILE_QUERY = "SELECT age, weight_kg, injuries, goals FROM users WHERE user_id = %s;"


def _format_profile(user_id: str, row) -> str:
    return (
        f"User ID: {user_id}\n"
        f"- Age: {row['age']} years old\n"
        f"- Weight: {row['weight_kg']} kg\n"
        f"- Documented Injuries/Pains: {row['injuries'] if row['injuries'] else 'None'}\n"
        f"- Stated Goals: {row['goals'] if row['goals'] else 'None specified'}"
    )


def get_user_profile_string(user_id: str) -> str:
    with db_cursor(dict_rows=True) as cur:
        cur.execute(_PROFILE_QUERY, (user_id,))
        row = cur.fetchone()
    if not row:
        return "No profile registered yet."
    return _format_profile(user_id, row)


# =========================================================
# Conversation history
# =========================================================
_HISTORY_QUERY = """
    SELECT role, message FROM conversation_messages
    WHERE user_id = %s
    ORDER BY message_id DESC
    LIMIT %s;
"""


def _format_history(rows) -> str:
    if not rows:
        return ""
    lines = []
    for row in reversed(rows):
        speaker = "User" if row["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {row['message'][:HISTORY_MAX_CHARS]}")
    return "\n".join(lines)


def get_recent_history(user_id: str, turns: int = 6) -> str:
    """`turns` = user/assistant exchanges, so this fetches turns * 2 rows."""
    with db_cursor(dict_rows=True) as cur:
        cur.execute(_HISTORY_QUERY, (user_id, turns * 2))
        rows = cur.fetchall()
    return _format_history(rows)


def get_chat_context(user_id: str, turns: int = 4):
    """
    Profile + recent history in ONE connection checkout.
    Returns (profile_string, history_string); profile_string is None if the user
    was never onboarded.
    """
    with db_cursor(dict_rows=True) as cur:
        cur.execute(_PROFILE_QUERY, (user_id,))
        row = cur.fetchone()
        if row is None:
            return None, ""
        cur.execute(_HISTORY_QUERY, (user_id, turns * 2))
        rows = cur.fetchall()
    return _format_profile(user_id, row), _format_history(rows)


def save_chat_message(user_id: str, role: str, message: str):
    if not message:
        return
    query = "INSERT INTO conversation_messages (user_id, role, message) VALUES (%s, %s, %s);"
    with db_cursor(commit=True) as cur:
        cur.execute(query, (user_id, role, message))


def save_chat_exchange(user_id: str, user_message: str, assistant_message: str):
    """Saves both sides of a turn in a single round trip and a single transaction."""
    if not user_message or not assistant_message:
        return
    query = """
        INSERT INTO conversation_messages (user_id, role, message)
        VALUES (%s, 'user', %s), (%s, 'assistant', %s);
    """
    with db_cursor(commit=True) as cur:
        cur.execute(query, (user_id, user_message, user_id, assistant_message))


# =========================================================
# Weekly plans (not wired into the API yet)
# =========================================================
def _clean_agent_output(output) -> str:
    if isinstance(output, list):
        chunks = []
        for item in output:
            if isinstance(item, dict) and "text" in item:
                chunks.append(item["text"])
            elif isinstance(item, dict) and "content" in item:
                chunks.append(item["content"])
            else:
                chunks.append(str(item))
        return "\n".join(chunks)
    if isinstance(output, dict):
        return output.get("text", output.get("content", str(output)))
    return str(output) if output else ""


def save_weekly_plan(user_id: str, week_number: int, workout: str, yoga: str, diet: str):
    query = """
        INSERT INTO weekly_plans (user_id, week_number, workout_plan, yoga_plan, diet_plan)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (user_id, week_number)
        DO UPDATE SET
            workout_plan = EXCLUDED.workout_plan,
            yoga_plan = EXCLUDED.yoga_plan,
            diet_plan = EXCLUDED.diet_plan;
    """
    with db_cursor(commit=True) as cur:
        cur.execute(query, (
            user_id, week_number,
            _clean_agent_output(workout),
            _clean_agent_output(yoga),
            _clean_agent_output(diet),
        ))


def get_last_week_number(user_id: str) -> int:
    query = "SELECT COALESCE(MAX(week_number), 0) FROM weekly_plans WHERE user_id = %s;"
    with db_cursor() as cur:
        cur.execute(query, (user_id,))
        return cur.fetchone()[0]
