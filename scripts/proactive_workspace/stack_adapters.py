"""Stack a second attention LoRA on an adapter, as one adapter whose merge equals merging the two in turn."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"


def stack_config(first: Mapping[str, Any], second: Mapping[str, Any]) -> dict[str, Any]:
    scales = {config["lora_alpha"] / config["r"] for config in (first, second)}
    if len(scales) != 1:
        raise ValueError(f"the adapters scale their updates differently: {sorted(scales)}")
    return {
        **first,
        "r": first["r"] + second["r"],
        "lora_alpha": first["lora_alpha"] + second["lora_alpha"],
    }


def stack_weights(
    first: Mapping[str, torch.Tensor], second: Mapping[str, torch.Tensor], attention: Sequence[str]
) -> dict[str, torch.Tensor]:
    stacked = dict(first)
    ours = {key for key in first if any(f".{name}.lora_" in key for name in attention)}
    if ours != set(second):
        raise ValueError(f"the adapters cover different modules: {sorted(ours ^ set(second))[:4]}")
    for key, tensor in second.items():
        axis = 0 if ".lora_A." in key else 1
        stacked[key] = torch.cat([first[key], tensor.to(first[key].dtype)], dim=axis).contiguous()
    return stacked


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    first_config = json.loads((args.first / CONFIG).read_text())
    second_config = json.loads((args.second / CONFIG).read_text())
    config = stack_config(first_config, second_config)
    weights = stack_weights(
        load_file(args.first / WEIGHTS), load_file(args.second / WEIGHTS), second_config["target_modules"]
    )
    shutil.copytree(args.first, args.out)
    save_file(weights, args.out / WEIGHTS, metadata={"format": "pt"})
    (args.out / CONFIG).write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
