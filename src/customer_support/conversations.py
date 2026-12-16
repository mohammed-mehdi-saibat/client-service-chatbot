import json
import sqlite3
from contextlib import contextmanager
from uuid import uuid4


class Conversations:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, messages TEXT NOT NULL,
                    updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def list(self):
        with self.connection() as db:
            return db.execute("SELECT id, title FROM chats ORDER BY updated DESC, rowid DESC").fetchall()

    def get(self, chat):
        with self.connection() as db:
            row = db.execute("SELECT messages FROM chats WHERE id = ?", (chat,)).fetchone()
        return json.loads(row[0]) if row else []

    def create(self, prompt):
        chat = uuid4().hex
        title = " ".join(prompt.split())[:55]
        data = [{"role": "user", "content": prompt}]
        with self.connection() as db:
            db.execute("INSERT INTO chats (id, title, messages) VALUES (?, ?, ?)", (chat, title, json.dumps(data)))
        return chat

    def append(self, chat, before, role, content):
        after = before + [{"role": role, "content": content}]
        with self.connection() as db:
            cursor = db.execute(
                "UPDATE chats SET messages = ?, updated = CURRENT_TIMESTAMP WHERE id = ? AND messages = ?",
                (json.dumps(after), chat, json.dumps(before)),
            )
            return cursor.rowcount == 1

    def rename(self, chat, title):
        if title.strip():
            with self.connection() as db:
                db.execute("UPDATE chats SET title = ? WHERE id = ?", (title.strip()[:70], chat))

    def delete(self, chat):
        with self.connection() as db:
            db.execute("DELETE FROM chats WHERE id = ?", (chat,))
