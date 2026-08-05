import io
import sqlite3
from pathlib import Path

import numpy as np

DB_PATH = Path.home() / ".local" / "share" / "bamboid" / "species.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS species (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    scientific_name  TEXT    NOT NULL UNIQUE,
    common_name      TEXT    DEFAULT '',
    origin           TEXT    DEFAULT '',
    description      TEXT    DEFAULT '',
    uses             TEXT    DEFAULT '',
    propagation      TEXT    DEFAULT '',
    created_at       TEXT    DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS species_images (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    species_id  INTEGER NOT NULL REFERENCES species(id) ON DELETE CASCADE,
    image_path  TEXT    NOT NULL,
    is_support  INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS prototypes (
    species_id  INTEGER PRIMARY KEY REFERENCES species(id) ON DELETE CASCADE,
    embedding   BLOB    NOT NULL
);

CREATE TABLE IF NOT EXISTS config (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


class BambooDatabase:
    def __init__(self, db_path: Path = DB_PATH):
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self):
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ------------------------------------------------------------------
    # Species queries
    # ------------------------------------------------------------------

    def get_all_species(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM species ORDER BY scientific_name"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_species_by_id(self, species_id: int) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM species WHERE id = ?", (species_id,)
        ).fetchone()
        return dict(row) if row else None

    def search_species(self, query: str) -> list[dict]:
        like = f"%{query}%"
        rows = self._conn.execute(
            "SELECT * FROM species "
            "WHERE scientific_name LIKE ? OR common_name LIKE ? "
            "ORDER BY scientific_name",
            (like, like),
        ).fetchall()
        return [dict(r) for r in rows]

    def add_species(
        self,
        scientific_name: str,
        common_name: str = "",
        origin: str = "",
        description: str = "",
        uses: str = "",
        propagation: str = "",
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO species "
            "(scientific_name, common_name, origin, description, uses, propagation) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (scientific_name, common_name, origin, description, uses, propagation),
        )
        self._conn.commit()
        return cur.lastrowid

    # ------------------------------------------------------------------
    # Image queries
    # ------------------------------------------------------------------

    def add_species_image(
        self, species_id: int, image_path: str, is_support: bool = True
    ):
        self._conn.execute(
            "INSERT INTO species_images (species_id, image_path, is_support) "
            "VALUES (?, ?, ?)",
            (species_id, image_path, 1 if is_support else 0),
        )
        self._conn.commit()

    def get_species_images(self, species_id: int) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM species_images WHERE species_id = ?", (species_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Prototype queries
    # ------------------------------------------------------------------

    def save_prototype(self, species_id: int, embedding: np.ndarray):
        buf = io.BytesIO()
        np.save(buf, embedding)
        self._conn.execute(
            "INSERT OR REPLACE INTO prototypes (species_id, embedding) VALUES (?, ?)",
            (species_id, buf.getvalue()),
        )
        self._conn.commit()

    def get_prototype(self, species_id: int) -> "np.ndarray | None":
        row = self._conn.execute(
            "SELECT embedding FROM prototypes WHERE species_id = ?", (species_id,)
        ).fetchone()
        if row is None:
            return None
        return np.load(io.BytesIO(row["embedding"]))

    def get_all_prototypes(self) -> "dict[int, np.ndarray]":
        rows = self._conn.execute(
            "SELECT species_id, embedding FROM prototypes"
        ).fetchall()
        return {
            row["species_id"]: np.load(io.BytesIO(row["embedding"]))
            for row in rows
        }

    def merge_prototype(self, species_id: int, new_embeddings: "np.ndarray") -> int:
        """Append new_embeddings to existing prototype, deduplicating exact rows.

        Returns the number of embeddings actually added (0 if all were duplicates).
        """
        existing = self.get_prototype(species_id)
        if existing is None:
            self.save_prototype(species_id, new_embeddings)
            return len(new_embeddings)
        merged = np.vstack([existing, new_embeddings])
        _, idx = np.unique(merged.round(6), axis=0, return_index=True)
        deduped = merged[np.sort(idx)]
        added = len(deduped) - len(existing)
        self.save_prototype(species_id, deduped)
        return max(0, added)

    # ------------------------------------------------------------------
    # Species lookup by name
    # ------------------------------------------------------------------

    def get_species_by_scientific_name(self, name: str) -> "dict | None":
        row = self._conn.execute(
            "SELECT * FROM species WHERE scientific_name = ?", (name,)
        ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Config queries
    # ------------------------------------------------------------------

    def save_config(self, key: str, value: str):
        self._conn.execute(
            "INSERT OR REPLACE INTO config (key, value) VALUES (?, ?)", (key, value)
        )
        self._conn.commit()

    def get_config(self, key: str, default: str = "") -> str:
        row = self._conn.execute(
            "SELECT value FROM config WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else default
