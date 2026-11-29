import os
import uuid
from collections.abc import Generator

from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("database is not set.")

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    pass


def _existing_columns(conn, table: str) -> set[str]:
    insp = inspect(conn)
    if not insp.has_table(table):
        return set()
    return {col["name"] for col in insp.get_columns(table)}


def _migrate_existing_tables(target: Engine) -> None:
    """Idempotently add columns/indexes introduced after initial table creation."""
    is_pg = target.dialect.name == "postgresql"
    with target.begin() as conn:
        user_cols = _existing_columns(conn, "users")
        if user_cols:
            if "password_hash" not in user_cols:
                conn.execute(
                    text(
                        "ALTER TABLE users ADD COLUMN password_hash VARCHAR(256) NOT NULL DEFAULT ''"
                    )
                )
            insp = inspect(conn)
            has_username_unique = any(
                col["column_names"] == ["username"] and col.get("unique")
                for col in insp.get_indexes("users")
            ) or any(
                uc["column_names"] == ["username"]
                for uc in insp.get_unique_constraints("users")
            )
            if not has_username_unique:
                dup = conn.execute(
                    text(
                        "SELECT username FROM users GROUP BY username HAVING COUNT(*) > 1 LIMIT 1"
                    )
                ).first()
                if not dup:
                    conn.execute(
                        text(
                            "CREATE UNIQUE INDEX IF NOT EXISTS ix_users_username ON users (username)"
                        )
                    )

        msg_cols = _existing_columns(conn, "messages")
        if msg_cols:
            if "agent_outputs" not in msg_cols:
                conn.execute(text("ALTER TABLE messages ADD COLUMN agent_outputs JSON"))
            if "tool_calls" not in msg_cols:
                conn.execute(text("ALTER TABLE messages ADD COLUMN tool_calls JSON"))
            conn.execute(
                text("UPDATE messages SET ai_response = '' WHERE ai_response IS NULL")
            )

            if "conversation_id" not in msg_cols:
                conn.execute(
                    text("ALTER TABLE messages ADD COLUMN conversation_id VARCHAR(36)")
                )
                legacy_users = conn.execute(
                    text(
                        "SELECT DISTINCT user_id FROM messages WHERE conversation_id IS NULL"
                    )
                ).fetchall()
                for (uid,) in legacy_users:
                    conv_id = str(uuid.uuid4())
                    conn.execute(
                        text(
                            "INSERT INTO conversations (id, user_id, title) "
                            "VALUES (:id, :uid, 'Previous conversation')"
                        ),
                        {"id": conv_id, "uid": uid},
                    )
                    conn.execute(
                        text(
                            "UPDATE messages SET conversation_id = :cid "
                            "WHERE user_id = :uid AND conversation_id IS NULL"
                        ),
                        {"cid": conv_id, "uid": uid},
                    )
                if is_pg:
                    conn.execute(
                        text(
                            "ALTER TABLE messages ALTER COLUMN conversation_id SET NOT NULL"
                        )
                    )
                    conn.execute(
                        text(
                            "ALTER TABLE messages ADD CONSTRAINT fk_messages_conversation_id "
                            "FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE"
                        )
                    )
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_messages_conversation_id "
                        "ON messages (conversation_id)"
                    )
                )
            else:
                # Ensure any pre-conversations legacy string IDs exist in conversations.
                orphan_convs = conn.execute(
                    text(
                        "SELECT DISTINCT m.conversation_id, m.user_id FROM messages m "
                        "LEFT JOIN conversations c ON c.id = m.conversation_id "
                        "WHERE m.conversation_id IS NOT NULL AND c.id IS NULL"
                    )
                ).fetchall()
                for cid, uid in orphan_convs:
                    conn.execute(
                        text(
                            "INSERT INTO conversations (id, user_id, title) "
                            "VALUES (:id, :uid, 'Previous conversation')"
                        ),
                        {"id": str(cid)[:36], "uid": uid},
                    )

        file_cols = _existing_columns(conn, "uploaded_files")
        if file_cols:
            if "original_name" not in file_cols:
                conn.execute(
                    text(
                        "ALTER TABLE uploaded_files ADD COLUMN original_name VARCHAR(256)"
                    )
                )
                conn.execute(
                    text(
                        "UPDATE uploaded_files SET original_name = file_name "
                        "WHERE original_name IS NULL"
                    )
                )
                if is_pg:
                    conn.execute(
                        text(
                            "ALTER TABLE uploaded_files ALTER COLUMN original_name SET NOT NULL"
                        )
                    )
            if "object_key" not in file_cols:
                conn.execute(
                    text(
                        "ALTER TABLE uploaded_files ADD COLUMN object_key VARCHAR(512)"
                    )
                )
                conn.execute(
                    text(
                        "UPDATE uploaded_files "
                        "SET object_key = uploaded_by || '/uploads/' || file_name "
                        "WHERE object_key IS NULL"
                    )
                )
                if is_pg:
                    conn.execute(
                        text(
                            "ALTER TABLE uploaded_files ALTER COLUMN object_key SET NOT NULL"
                        )
                    )
            if "conversation_id" not in file_cols:
                conn.execute(
                    text(
                        "ALTER TABLE uploaded_files ADD COLUMN conversation_id VARCHAR(36)"
                    )
                )
                if is_pg:
                    conn.execute(
                        text(
                            "ALTER TABLE uploaded_files ADD CONSTRAINT fk_uploaded_files_conversation_id "
                            "FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE SET NULL"
                        )
                    )
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_uploaded_files_conversation_id "
                        "ON uploaded_files (conversation_id)"
                    )
                )
            if "status" not in file_cols:
                conn.execute(
                    text(
                        "ALTER TABLE uploaded_files ADD COLUMN status VARCHAR(32) NOT NULL DEFAULT 'ready'"
                    )
                )
            if "chunks_stored" not in file_cols:
                conn.execute(
                    text(
                        "ALTER TABLE uploaded_files ADD COLUMN chunks_stored INTEGER NOT NULL DEFAULT 0"
                    )
                )
            if "error_message" not in file_cols:
                conn.execute(
                    text("ALTER TABLE uploaded_files ADD COLUMN error_message TEXT")
                )


def init_db(bind_engine: Engine | None = None) -> None:
    target = bind_engine or engine
    if target.dialect.name == "postgresql":
        with target.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=target)
    _migrate_existing_tables(target)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()