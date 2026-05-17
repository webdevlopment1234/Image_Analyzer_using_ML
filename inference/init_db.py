"""
inference/init_db.py
---------------------
Standalone script to create (or migrate) the SPAI SQLite database schema.
Run once before starting the application for the first time, or whenever
the schema changes.

Usage:
    cd inference
    python init_db.py
"""

import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

from database.models import init_db, _DB_PATH

if __name__ == "__main__":
    print(f"Initialising SPAI database at: {_DB_PATH}")
    init_db()
    print("Done. Tables are ready.")
