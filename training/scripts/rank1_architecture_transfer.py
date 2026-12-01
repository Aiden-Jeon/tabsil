"""Explicit local-only v1 -> grouped-KV weight transfer. Does not train or access a service.

Accept a local save_pretrained folder or a checkpoint carrying its model config.
Write a new local save_pretrained folder and a receipt with source hashes/configs.
The destination must not exist. Optimizer state is intentionally not transferred.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from tabsil import hub
from tabsil.models import load_checkpoint
from tabsil.models.grouped_kv_column_row_transformer import GroupedKVColumnRowTransformer


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def transfer(source: Path, destination: Path, query_kv_heads: int) -> dict:
    source = source.expanduser().resolve(strict=True)
    if destination.exists():
        raise ValueError(f"destination already exists: {destination}")
    if source.is_dir():
        files = [source / hub.CONFIG_NAME, source / hub.WEIGHTS_NAME]
        hashes = {p.name: sha256(p) for p in files}
        model, borders = hub.from_pretrained(source)
    else:
        hashes = {source.name: sha256(source)}
        model, borders = load_checkpoint(source)
    if borders is None:
        raise ValueError("source has no regression borders; use a complete multitask checkpoint")
    variant = GroupedKVColumnRowTransformer.from_shared(model, query_kv_heads=query_kv_heads)
    receipt = {
        "source": str(source),
        "source_sha256": hashes,
        "source_model_type": model.model_type,
        "source_config": model.config.to_dict(),
        "target_model_type": variant.model_type,
        "target_config": variant.config.to_dict(),
        "weights": "all source tensors copied strictly; no new tensors",
        "optimizer_transferred": False,
        "function_equivalent": query_kv_heads == 1,
        "performance_measured": False,
    }
    extra = {"inference": model.inference_config} if hasattr(model, "inference_config") else {}
    hub.save_pretrained(variant, borders, destination, **extra)
    receipt["target_sha256"] = {
        name: sha256(destination / name) for name in (hub.CONFIG_NAME, hub.WEIGHTS_NAME)
    }
    (destination / "transfer.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--query-kv-heads", required=True, type=int)
    args = parser.parse_args(argv)
    try:
        receipt = transfer(args.source, args.destination, args.query_kv_heads)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
