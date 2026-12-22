# Ketstore models in result records

The `data` array of a record in `data/results/` lists the pretrained states of its paper. `nqsbot/models.py` defines and checks the format. Facts are stored once: the paper is in `paper`, energies are in `results`, and a model refers to its energies by row id.

| Field | Content |
| --- | --- |
| `id`, `version` | Name of the model, unique across all records, and its version (`"1"`, `"2"`, …) |
| `results` | Ids of the rows in this record whose energies belong to the state; may be empty |
| `architecture` | `id` of the Ketstore adapter, or `null` if there is none, and the hyperparameters in `config` |
| `system` | `kind` and the conventions a loader needs, such as the basis and the site order |
| `storage` | `huggingface` with the repository `url` and the full commit in `revision`, or `zenodo` with the record `url` and its version `doi` |
| `files` | Name, SHA-256 and size of `weights`, `stablehlo`, `source` and `model_card` |
| `provenance`, `attribution` | License, conversion, and who provided the model |
| `description` | A short text with its origin, or `null` |

- **Model without a paper.** The file is `ketstore-<model-id>.json`, with `paper`, `source_url` and `source_sha256` set to `null` and `results` empty. It holds the versions of one model.
- **Published files do not change.** Once merged, a version keeps its `storage` and `files`; a correction is a new version. The checks on a pull request enforce this.
- **Descriptions are reviewed.** A generated description arrives with `"reviewed": false`. Check it against the record and the model card, correct it, and set `"reviewed": true`; the `validate` check fails until then.
- Embedding vectors are not stored here. The search service computes them from the record.
