"""A copy of a checkpoint whose model config sets attention_dilution_reference (an inference
setting: the weights are unchanged; a new file, so lean.eval rates it as its own agent).

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/batch0/dilution_checkpoint.py \
        CHECKPOINT OUT.pt [REFERENCE]
"""

import dataclasses
import sys

import torch

from lean.learn.weights import load_checkpoint


def main() -> None:
    source, out = sys.argv[1], sys.argv[2]
    reference = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
    checkpoint = load_checkpoint(source, "cpu")
    checkpoint["model_config"] = dataclasses.replace(
        checkpoint["model_config"], attention_dilution_reference=reference
    )
    torch.save(checkpoint, out)
    print(f"wrote {out}: attention_dilution_reference {reference}")


if __name__ == "__main__":
    main()
