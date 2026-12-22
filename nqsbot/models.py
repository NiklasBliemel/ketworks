"""Ketstore model entries: the `data` array of a version-2 result record.

An entry describes one published version of a pretrained state. The files are stored at Hugging Face,
pinned by commit, or at Zenodo, pinned by version DOI; the record holds their checksums. Facts about the
paper are in the record's `paper`, and energies in its `results`, so that nothing is stored twice.
"""
import re

from jsonschema import validate

NAME = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
MODEL_ID = r"^[a-z0-9][a-z0-9-]{1,95}$"
SHA256 = {"type": "string", "pattern": r"^[0-9a-f]{64}$"}
TEXT = {"type": "string", "pattern": r"\S"}
OPTIONAL_TEXT = {"type": ["string", "null"]}
COUNT = {"type": "integer", "minimum": 0}


def obj(properties, optional=()):
    return {"type": "object", "properties": properties, "required": [k for k in properties if k not in optional], "additionalProperties": False}


def file(extra=None):
    return obj({"filename": {"type": "string", "pattern": NAME}, "sha256": SHA256, "size_bytes": {"type": "integer", "minimum": 1}, **(extra or {})})


STORAGE = obj({"host": {"enum": ["huggingface", "zenodo"]}, "url": TEXT, "revision": OPTIONAL_TEXT, "doi": OPTIONAL_TEXT})
FILES = obj({
    "weights": file({"format": TEXT, "parameter_count": COUNT, "dtype": TEXT}),
    # The compiled log-amplitude function logpsi(variables, configurations) written by jax.export. The
    # parameters are arguments, not constants, so the weights file is always needed as well.
    "stablehlo": file({
        "jax_version": TEXT, "platforms": {"type": "array", "items": TEXT, "minItems": 1}, "vjp_order": COUNT,
        "input": obj({"shape": {"type": "array", "items": {"type": ["string", "integer"]}, "minItems": 2}, "dtype": TEXT}),
        "output_dtype": TEXT,
    }),
    "source": file(),
    "model_card": file(),
})
DESCRIPTION = obj({
    "text": TEXT, "source": {"enum": ["author", "generated"]}, "reviewed": {"type": "boolean"},
    "model": OPTIONAL_TEXT, "paper_input": {"enum": ["none", "abstract", "html", None]},
    "inputs_sha256": {"anyOf": [SHA256, {"type": "null"}]}, "generated_at": OPTIONAL_TEXT,
})
MODEL = obj({
    "id": {"type": "string", "pattern": MODEL_ID}, "version": {"type": "string", "pattern": r"^[1-9]\d*$"},
    # Rows of this record (by id) whose energies belong to this state.
    "results": {"type": "array", "items": TEXT, "uniqueItems": True},
    # A null id marks an architecture that Ketstore has no adapter for; the state then loads from StableHLO.
    "architecture": obj({"id": OPTIONAL_TEXT, "config": {"type": "object"}}),
    # The conventions a loader needs; the remaining keys depend on the kind of system.
    "system": {"type": "object", "properties": {"kind": TEXT}, "required": ["kind"]},
    "storage": STORAGE, "files": FILES,
    "provenance": obj({"license": TEXT, "conversion": OPTIONAL_TEXT}),
    "attribution": obj({"original_model_provider": obj({"name": TEXT, "url": OPTIONAL_TEXT})}),
    # Null until a description has been written.
    "description": {"anyOf": [DESCRIPTION, {"type": "null"}]},
})


def model_key(model):
    return (model["id"], model["version"])


def validate_storage(storage):
    """The stored location must be immutable: a full commit on Hugging Face or a version DOI on Zenodo."""
    if storage["host"] == "huggingface":
        if not re.fullmatch(r"https://huggingface\.co/[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", storage["url"]):
            raise ValueError("A Hugging Face model needs its repository URL, https://huggingface.co/<owner>/<name>")
        if not re.fullmatch(r"[0-9a-f]{40}", storage["revision"] or ""):
            raise ValueError("A Hugging Face model is pinned by its full commit hash in revision")
    else:
        record = re.fullmatch(r"https://zenodo\.org/records/(\d+)", storage["url"])
        if not record:
            raise ValueError("A Zenodo model needs its record URL, https://zenodo.org/records/<number>")
        if storage["doi"] != f"10.5281/zenodo.{record[1]}":
            raise ValueError("The Zenodo DOI must be the version DOI of the record in url")
        if storage["revision"] is not None:
            raise ValueError("A Zenodo record is pinned by its DOI; revision is null")


def validate_models(models, row_ids):
    keys = []
    for model in models:
        validate(model, MODEL)
        validate_storage(model["storage"])
        unknown = [row for row in model["results"] if row not in row_ids]
        if unknown:
            raise ValueError(f"{model['id']}: no result row with id {', '.join(unknown)} in this record")
        names = [entry["filename"] for entry in model["files"].values()]
        if len(set(names)) != len(names):
            raise ValueError(f"{model['id']}: two files share a name")
        description = model["description"]
        if description and description["source"] == "generated" and not description["model"]:
            raise ValueError(f"{model['id']}: a generated description names the language model")
        keys.append(model_key(model))
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate model id and version")
