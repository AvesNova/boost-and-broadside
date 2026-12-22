"""The compile tripwire (toolbox/benchmarks/compile_check.py) counts graphs compiled the ways
bnb.contract.compile_graph compiles them, the loss's CUDA-graph mode among them."""

import pytest
import torch

from bnb.contract import compile_graph


@pytest.mark.slow
def test_every_way_the_trainer_compiles_is_counted(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))  # else the import sets it
    monkeypatch.setattr(torch, "compile", torch.compile)  # restored after instrument()
    from toolbox.benchmarks import compile_check

    monkeypatch.setattr(compile_check, "GRAPHS", [])
    compile_check.instrument()

    def loss(values):
        return (values * 2.0).square().sum()

    values = torch.arange(3.0, requires_grad=True)
    for count, cuda_graphs in enumerate((False, True), 1):
        compiled = compile_graph(loss, "static", cuda_graphs)
        (gradient,) = torch.autograd.grad(compiled(values), values)
        assert torch.equal(gradient, 8.0 * values.detach())
        assert len(compile_check.GRAPHS) == count
        record = compile_check.GRAPHS[-1]
        assert record["function"] == "loss" and record["operations"] == 3
        assert {direction for direction, _ in record["aot"]} == {"forward", "backward"}
