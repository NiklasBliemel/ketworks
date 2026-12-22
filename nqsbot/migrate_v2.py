"""Rewrite result records to schema version 2: an id for every row and an empty `data` array.

Usage: python -m nqsbot.migrate_v2 [--check]
Records that are already version 2 are left alone; energies and all other fields are copied unchanged.
"""
import json
import sys

from .schema import ROOT, next_row_id


def upgrade(record):
    if record["schema_version"] == 2:
        return record
    results = []
    for row in record["results"]:
        results.append({"id": next_row_id(results), **row})
    return {**record, "schema_version": 2, "results": results, "data": []}


def main(root=ROOT, check=False):
    changed = []
    for path in sorted((root / "data/results").glob("*.json")):
        record = json.loads(path.read_text())
        if record["schema_version"] == 2:
            continue
        changed.append(path)
        if not check:
            path.write_text(json.dumps(upgrade(record), indent=2, ensure_ascii=False) + "\n")
    return changed


if __name__ == "__main__":
    only_check = "--check" in sys.argv
    print(f"{len(main(check=only_check))} record(s) {'to migrate' if only_check else 'migrated'}")
