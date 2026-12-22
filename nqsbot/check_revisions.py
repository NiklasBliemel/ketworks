"""Checks against the base commit of a pull request.

An older paper version may not overwrite a newer merged one, and every entry added to
data/results must carry an error bar. Entries already on main are left as they are.
A Ketstore model on main may not be dropped or point to other files, and a model's
generated description must be marked as reviewed before the pull request is merged.
"""
import json
from pathlib import Path
import re
import subprocess
import sys
from .models import model_key
from .schema import ROOT, paper_parts, row_key


def check_models(name, current, previous):
    """Published files are immutable: a model version keeps its storage and checksums."""
    models = {model_key(model): model for model in current.get("data", [])}
    for old in (previous or {}).get("data", []):
        new = models.get(model_key(old))
        label = f"{name}: model {old['id']} version {old['version']}"
        if new is None:
            raise ValueError(f"{label} was removed")
        if new["storage"] != old["storage"] or new["files"] != old["files"]:
            raise ValueError(f"{label} changed its files; add a new version instead")
    for model in models.values():
        description = model["description"]
        if description and not description["reviewed"]:
            raise ValueError(f"{name}: review the description of {model['id']} and set \"reviewed\": true")


def check(base, root=ROOT):
    if not re.fullmatch(r"[0-9a-f]{40}", base):
        raise ValueError("Expected a full base commit SHA")
    for folder in ("results", "proposals"):
        for path in (root / "data" / folder).glob("*.json"):
            result = subprocess.run(["git", "show", f"{base}:{path.relative_to(root)}"], cwd=root, text=True, capture_output=True)
            current = json.loads(path.read_text())
            previous = json.loads(result.stdout) if result.returncode == 0 else None
            if folder == "results":
                check_models(path.name, current, previous)
            if previous and current["paper"] and previous["paper"] and paper_parts(current["paper"]["id"])[1] < paper_parts(previous["paper"]["id"])[1]:
                raise ValueError(f"Paper version regressed: {path.name}")
            if folder == "results":
                existing = {row_key(row) for row in (previous or {}).get("results", [])}
                for row in current["results"]:
                    if row_key(row) not in existing and row["uncertainty"] is None:
                        raise ValueError(f"{path.name}: new entry '{row['method']} / {row['variant']}' has no error bar; entries need the uncertainty printed in the paper")


if __name__ == "__main__":
    check(sys.argv[1])
