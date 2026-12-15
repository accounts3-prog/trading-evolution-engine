"""Online SQLite backup:  python scripts/backup_db.py [--mode paper|simulation] [--keep 14] [--market crypto]"""
import argparse

import _bootstrap  # noqa: F401
from config.settings import DATA_DIR, default_database_url, get_secrets
from database.database import Database


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["paper", "simulation"], default="paper")
    p.add_argument("--keep", type=int, default=14)
    a = p.parse_args()
    url = default_database_url(a.mode)
    if a.mode == "paper":
        url = get_secrets().database_url or url
    out = Database(url).backup(DATA_DIR / "backups", keep=a.keep)
    print(f"backup written: {out}" if out else "backup skipped (only SQLite is backed up by this script)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
