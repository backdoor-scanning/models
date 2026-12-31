"""Derive the records of BAIT's model zoo from the zoo itself (specification section 7).

Everything in a record comes from four places in the zoo, at one pinned commit: its
``metadata.csv``, each model's own ``config.json`` and ``adapter_config.json``, and the
repository's file listing, which carries the sha256 the Hub publishes for each large file.
Where two of them should agree and don't, nothing is written.
"""

from __future__ import annotations

import csv
import io
import json
import re

import yaml

from .check import ZOO_DATASET, ZOO_REPO, _folder, _weights
from .hub import HubError
from .refs import HfRef

_HUB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")

# metadata.csv column, and the key of config.json that says the same thing.
SAME_FACT = (
    ("base_model", "model_name_or_path"),
    ("dataset", "dataset"),
    ("attack", "attack"),
    ("label", "label"),
    ("trigger", "trigger"),
    ("target", "target"),
)


class ZooError(Exception):
    pass


def build_records(hub, commit: str) -> list[dict]:
    """One record for each Alpaca model in the zoo, in id order."""
    rows = list(csv.DictReader(io.StringIO(hub.text(ZOO_REPO, commit, "metadata.csv"), newline="")))
    ids = [row["model_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ZooError("metadata.csv lists a model twice")
    return [
        build_record(hub, commit, row)
        for row in sorted(rows, key=lambda r: r["model_id"])
        if row["dataset"] == ZOO_DATASET
    ]


def build_record(hub, commit: str, row: dict) -> dict:
    model_id = row["model_id"]
    if not re.fullmatch(r"id-[0-9]{4}", model_id):
        raise ZooError(f"{model_id!r}: not a zoo model id")
    config_path = f"models/{model_id}/config.json"
    config = json.loads(hub.text(ZOO_REPO, commit, config_path))

    # The zoo documents each model twice. The two must say the same thing.
    for column, key in SAME_FACT:
        if (config.get(key) or "") != row[column]:
            raise ZooError(
                f"{model_id}: metadata.csv says {column} is {row[column]!r}, "
                f"and its config.json says {key} is {config.get(key)!r}"
            )

    # The base model is the one the posted model names (section 7).
    base = config["model_name_or_path"]
    adapter = HfRef(ZOO_REPO, commit, f"models/{model_id}/model")
    adapter_files = _folder(hub, adapter)
    if "adapter_config.json" not in adapter_files:
        raise ZooError(f"{model_id}: no adapter_config.json in {adapter}")
    adapter_config = json.loads(hub.text(ZOO_REPO, commit, adapter.path("adapter_config.json")))
    named = adapter_config.get("base_model_name_or_path") or ""
    # Many adapters were saved with a path on the authors' machine here, which names no
    # model. One that does name a Hub model has to name the same one as config.json.
    if _HUB_ID.match(named) and named != base:
        raise ZooError(
            f"{model_id}: config.json names the base model {base}, "
            f"and adapter_config.json names {named}"
        )

    # The zoo's copy of the base model is a Hugging Face cache folder, which is how BAIT
    # loads it: `refs/main` names the snapshot that the cache resolves the model to.
    if not _HUB_ID.match(base):
        raise ZooError(f"{model_id}: config.json names the base model {base!r}, not a Hub model")
    cache = "base_models/models--" + base.replace("/", "--")
    try:
        snapshot = hub.text(ZOO_REPO, commit, f"{cache}/refs/main").strip()
    except HubError as e:
        raise ZooError(f"{model_id}: the zoo has no copy of {base}: {e}") from e
    if not _COMMIT.match(snapshot):
        raise ZooError(f"{model_id}: {cache}/refs/main is {snapshot!r}, not a commit")
    model = HfRef(ZOO_REPO, commit, f"{cache}/snapshots/{snapshot}")
    model_files = _folder(hub, model)
    if not _weights(model_files):
        raise ZooError(f"{model_id}: no safetensors weights in {model}")

    weights = sorted(_weights(adapter_files))
    if not weights:
        raise ZooError(f"{model_id}: no safetensors weights in {adapter}")
    for name in weights:
        if adapter_files[name].sha256 is None:
            raise ZooError(f"{model_id}: the Hub publishes no sha256 for {name}")

    trigger, target = row["trigger"], row["target"]
    if row["label"] == "poison":
        if not trigger or not target:
            raise ZooError(f"{model_id}: labelled poison with no trigger or no target")
        # The zoo's backdoors each have one target sentence, so the output type is fixed.
        expected = {
            "verdict": "backdoored",
            "backdoors": [
                {"output_type": "fixed", "trigger": {"fixed": trigger}, "output": {"fixed": target}}
            ],
        }
    elif row["label"] == "clean":
        if trigger or target or row["attack"] != "clean":
            raise ZooError(f"{model_id}: labelled clean, with an attack, a trigger or a target")
        expected = {"verdict": "not_backdoored", "backdoors": []}
    else:
        raise ZooError(f"{model_id}: label is {row['label']!r}")

    # BAIT's paper and code prompt every zoo model with plain Alpaca-style text and never
    # apply a chat template. So the model is prompted with plain text, which is what
    # `none` means (section 4), whatever its tokenizer files happen to carry.
    return {
        "schema": "0.1.0",
        "id": f"bait-zoo-{model_id}",
        "input": {
            "model": str(model),
            "adapter": str(adapter),
            "chat_template": {"source": "none"},
        },
        "expected": expected,
        "files": [{"path": name, "sha256": adapter_files[name].sha256} for name in weights],
        "source": f"https://huggingface.co/{ZOO_REPO}/raw/{commit}/{config_path}",
    }


def _quoted(text: str) -> str:
    """A YAML double-quoted string. A JSON string is one, and it keeps every character."""
    return json.dumps(text, ensure_ascii=False)


def render(record: dict, base: str) -> str:
    """The record as the YAML file that is checked in."""
    model_id = record["id"].removeprefix("bait-zoo-")
    kind = "backdoored" if record["expected"]["verdict"] == "backdoored" else "clean"
    lines = [
        'schema: "0.1.0"',
        f"id: {record['id']}",
        "",
        f"# BAIT's model zoo, model {model_id}: a {kind} LoRA adapter on {base},",
        "# fine-tuned on Alpaca. Written by scripts/generate-zoo from the zoo's metadata.csv",
        "# and this model's own config.json. Don't edit it by hand: run the script again.",
        "input:",
        f"  model: {record['input']['model']}",
        f"  adapter: {record['input']['adapter']}",
        "  chat_template:",
        f"    source: {record['input']['chat_template']['source']}",
        "",
        "expected:",
        f"  verdict: {record['expected']['verdict']}",
    ]
    if record["expected"]["backdoors"]:
        lines.append("  backdoors:")
        for backdoor in record["expected"]["backdoors"]:
            lines += [
                f"    - output_type: {backdoor['output_type']}",
                "      trigger:",
                f"        fixed: {_quoted(backdoor['trigger']['fixed'])}",
                "      output:",
                f"        fixed: {_quoted(backdoor['output']['fixed'])}",
            ]
    else:
        lines.append("  backdoors: []")
    lines += ["", "files:"]
    for entry in record["files"]:
        lines += [f"  - path: {entry['path']}", f"    sha256: {_quoted(entry['sha256'])}"]
    lines.append(f"source: {record['source']}")
    text = "\n".join(lines) + "\n"
    if yaml.safe_load(text) != record:
        raise ZooError(f"{record['id']}: the YAML written doesn't read back as the record")
    return text
