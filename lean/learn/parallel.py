"""Data-parallel training over processes launched by torchrun (lean.train's docstring).

Each process owns its environments (the run's environments split evenly), collects its own
rollout and computes its share of every minibatch's loss over its own views. Every loss term
is a sum over the process's tokens divided by the whole minibatch's token count (the counts
summed over the processes, `sum`), so the gradients summed over the processes
(`sum_gradients`) are the gradient of the loss on the whole batch, the same as one process
holding every environment. After the sum every process holds the same gradients, so the
clipped norm is the global one and every process's Adam step gives the same weights.

`start` sets up the process group from torchrun's environment (RANK, WORLD_SIZE,
LOCAL_RANK): NCCL on GPUs (one per process, cuda:LOCAL_RANK), gloo on the CPU. A single
process (no torchrun, or WORLD_SIZE 1) gets None and the learner calls nothing here.
"""

import datetime
import os

import torch
import torch.distributed as distributed
from torch import Tensor, nn

# The seed distance between two processes' random streams (a large prime, as
# lean.train.GENERATOR_SEED_OFFSET, so no nearby seed of another run replays them).
RANK_SEED_STRIDE = 7_919_993
# How long a collective waits for every process before it fails: covers rank 0's exploit
# scoring and checkpoint writes between two collectives.
COLLECTIVE_TIMEOUT = datetime.timedelta(minutes=60)


class DataParallel:
    """This process's place in the group (`rank` of `processes`, `main` for rank 0) and the
    collective operations the learner uses, each over every process."""

    def __init__(self, rank: int, processes: int, device: torch.device):
        self.rank = rank
        self.processes = processes
        self.device = device
        self.main = rank == 0

    def sum(self, tensor: Tensor) -> Tensor:
        """`tensor` summed over the processes (a new tensor; the argument is unchanged)."""
        total = tensor.clone()
        distributed.all_reduce(total)
        return total

    def sum_many(self, tensors: list[Tensor]) -> list[Tensor]:
        """Each of `tensors` summed over the processes, in one collective (float64 on the
        way, each returned in its own dtype and shape; a bool is summed as a count)."""
        flat = torch.cat([tensor.detach().reshape(-1).double() for tensor in tensors])
        distributed.all_reduce(flat)
        out, position = [], 0
        for tensor in tensors:
            part = flat[position : position + tensor.numel()].view(tensor.shape)
            position += tensor.numel()
            out.append(part > 0 if tensor.dtype == torch.bool else part.to(tensor.dtype))
        return out

    def sum_gradients(self, gradients: list, parameters: list[Tensor]) -> list[Tensor]:
        """Per parameter its gradient summed over the processes (None: zeros, so every
        process sends the same layout), one collective per dtype over a flat buffer; the
        returned gradients are views of that buffer."""
        filled = [
            torch.zeros_like(parameter) if gradient is None else gradient
            for gradient, parameter in zip(gradients, parameters, strict=True)
        ]
        out: list[Tensor | None] = [None] * len(filled)
        for dtype in dict.fromkeys(gradient.dtype for gradient in filled):
            members = [index for index, gradient in enumerate(filled) if gradient.dtype == dtype]
            flat = torch.cat([filled[index].reshape(-1) for index in members])
            distributed.all_reduce(flat)
            position = 0
            for index in members:
                size = filled[index].numel()
                out[index] = flat[position : position + size].view(filled[index].shape)
                position += size
        return out

    def any(self, flag: bool) -> bool:
        """Whether `flag` is set on any process (one collective: every process must call)."""
        return bool(self.sum(torch.tensor([float(flag)], device=self.device)) > 0)

    @torch.no_grad()
    def broadcast_module(self, module: nn.Module) -> None:
        """The main process's parameters and buffers into every process's `module`."""
        for tensor in [*module.parameters(), *module.buffers()]:
            distributed.broadcast(tensor.data, 0)

    def agree(self, values: Tensor, what: str) -> None:
        """Raise RuntimeError unless `values` (1-D float) is the same on every process (one
        collective: the maximum of the values and of their negatives)."""
        values = values.detach().double().reshape(-1).to(self.device)
        both = torch.cat([values, -values])
        distributed.all_reduce(both, op=distributed.ReduceOp.MAX)
        highest, lowest = both[: values.numel()], -both[values.numel() :]
        if not torch.equal(highest, lowest):
            entries = (highest != lowest).nonzero().flatten().tolist()
            raise RuntimeError(
                f"processes disagree on {what} at entries {entries}: from "
                f"{lowest[entries].tolist()} to {highest[entries].tolist()}"
            )

    def barrier(self) -> None:
        if self.device.type == "cuda":
            distributed.barrier(device_ids=[self.device.index])
        else:
            distributed.barrier()

    def finish(self) -> None:
        distributed.destroy_process_group()


def start(device_name: str) -> tuple[DataParallel | None, torch.device]:
    """The process group from torchrun's environment and this process's device: with
    WORLD_SIZE above 1, `device_name` "cuda" (or "cuda:<k>") becomes cuda:LOCAL_RANK and the
    group uses NCCL, "cpu" gloo; otherwise (None, the device as named)."""
    processes = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(device_name)
    if processes <= 1:
        return None, device
    rank = int(os.environ["RANK"])
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        distributed.init_process_group("nccl", device_id=device, timeout=COLLECTIVE_TIMEOUT)
    else:
        distributed.init_process_group("gloo", timeout=COLLECTIVE_TIMEOUT)
    return DataParallel(rank, processes, device), device


def fingerprint(module: nn.Module) -> Tensor:
    """(1,) float64: the sum of every parameter's values (a cheap check that the processes'
    weights are the same, DataParallel.agree)."""
    with torch.no_grad():
        return torch.stack([parameter.double().sum() for parameter in module.parameters()]).sum()[
            None
        ]
