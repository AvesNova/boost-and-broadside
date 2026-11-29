"""Traced operations per compiled graph, without Inductor: compile_check's miniature
(docs/rewrite/sections/scoreboard/compile_check.py `run`) with a counting backend that records
each Dynamo graph's FX call nodes and its AOT forward / backward graphs' (aot_autograd with
counting compilers that run the graphs eagerly). CPU, minutes.

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. uv run --no-sync python \
        docs/rewrite/sections/heads-27/count_operations.py OUT.json
"""

import json
import sys
from pathlib import Path

import torch
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.utils import counters

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scoreboard"))
import compile_check  # noqa: E402

RECORDS = []


def counting_backend(name: str):
    def backend(graph_module, example_inputs):
        record = {"function": name, "operations": compile_check.operations(graph_module), "aot": []}
        RECORDS.append(record)

        def compiler(kind):
            def inner(graph, inputs):
                record["aot"].append((kind, compile_check.operations(graph)))
                return graph.forward

            return inner

        return aot_autograd(fw_compiler=compiler("forward"), bw_compiler=compiler("backward"))(
            graph_module, example_inputs
        )

    return backend


def main() -> None:
    original = torch.compile

    def compile_counted(model=None, **keywords):
        if model is None:
            return lambda function: compile_counted(function, **keywords)
        keywords["backend"] = counting_backend(getattr(model, "__name__", type(model).__name__))
        keywords.pop("mode", None)
        keywords.pop("options", None)
        return original(model, **keywords)

    torch.compile = compile_counted
    compile_check.run({})
    functions = {}
    for record in RECORDS:
        entry = functions.setdefault(record["function"], {"graphs": 0, "operations": 0, "aot": []})
        entry["graphs"] += 1
        entry["operations"] = max(entry["operations"], record["operations"])
        entry["aot"] = record["aot"]
    out = {"graph_breaks": sum(counters["graph_break"].values()), "functions": functions}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
    for name, entry in functions.items():
        print(f"{name}: {entry['graphs']} graph(s), {entry['operations']} ops, aot {entry['aot']}")
    print(f"graph breaks {out['graph_breaks']}")


if __name__ == "__main__":
    main()
