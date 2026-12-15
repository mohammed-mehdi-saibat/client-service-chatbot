"""Store blinded ratings separately from the evaluation worksheet."""

import csv
import hashlib
import io
import sqlite3
from contextlib import closing, contextmanager

FIELDS = ("relevance", "correctness", "hallucination", "evidence", "comments")


class Review:
    def __init__(self, worksheet, database):
        raw = worksheet.read_bytes()
        self.fingerprint = hashlib.sha256(raw).hexdigest()
        self.database = database
        self.groups = {}
        self.ids = set()
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
            request = (row["category"], row["request"])
            identifier = int(row["review_id"])
            if identifier in self.ids:
                raise ValueError("Duplicate worksheet response ID")
            self.ids.add(identifier)
            self.groups.setdefault(request, []).append(row)
        if not self.groups or any(len(rows) != 3 or len({r["reference"] for r in rows}) != 1
                                  for rows in self.groups.values()):
            raise ValueError("Each request must have three responses and one shared reference")

        database.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK(id=1), "
                       "fingerprint TEXT NOT NULL, position INTEGER NOT NULL DEFAULT 0, locked INTEGER NOT NULL DEFAULT 0)")
            db.execute("CREATE TABLE IF NOT EXISTS ratings (id INTEGER PRIMARY KEY, relevance INTEGER, "
                       "correctness INTEGER, hallucination TEXT, evidence TEXT, comments TEXT)")
            db.execute("INSERT OR IGNORE INTO state (id, fingerprint) VALUES (1, ?)", (self.fingerprint,))
            if db.execute("SELECT fingerprint FROM state").fetchone()[0] != self.fingerprint:
                raise ValueError("The ratings database belongs to a different worksheet")

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.database)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def snapshot(self):
        with self.connect() as db:
            state = dict(db.execute("SELECT * FROM state").fetchone())
            ratings = {row["id"]: dict(row) for row in db.execute("SELECT * FROM ratings")}
        return state, ratings

    def move(self, position):
        if not 0 <= position < len(self.groups):
            raise ValueError("Request position is out of range")
        with self.connect() as db:
            db.execute("UPDATE state SET position=?", (position,))

    def save(self, identifier, field, value):
        if field not in FIELDS or identifier not in self.ids:
            raise ValueError("Unknown rating field or response")
        options = {"relevance": (0, 1, 2), "correctness": (0, 1, 2),
                   "hallucination": ("yes", "no", "unclear")}
        if field in options and value is not None and value not in options[field]:
            raise ValueError("Invalid rating")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT locked FROM state").fetchone()[0]:
                raise ValueError("The review is locked")
            db.execute(f"INSERT INTO ratings (id, {field}) VALUES (?, ?) "
                       f"ON CONFLICT(id) DO UPDATE SET {field}=excluded.{field}", (identifier, value))

    def lock(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            ratings = {row["id"]: dict(row) for row in db.execute("SELECT * FROM ratings")}
            if any(not complete(ratings.get(identifier, {})) for identifier in self.ids):
                raise ValueError("Finish all ratings and required evidence before locking")
            db.execute("UPDATE state SET locked=1")


def complete(rating):
    return (rating.get("relevance") in (0, 1, 2) and rating.get("correctness") in (0, 1, 2)
            and rating.get("hallucination") in ("yes", "no", "unclear")
            and (rating["hallucination"] == "no" or bool((rating.get("evidence") or "").strip())))
