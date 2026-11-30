"""Schedule-free AdamW (Defazio et al. 2024, "The Road Less Scheduled", algorithm 2).

Three sequences per parameter: the base iterate z (the one that takes the Adam steps), the
average x of the base iterates (the weights the method returns) and the interpolation
y = (1 - momentum) z + momentum x, where the gradient is taken. Step k with learning rate
rate_k = lr x sqrt(1 - second_moment_decay^k):

    v = second_moment_decay v + (1 - second_moment_decay) g^2
    z = z - rate_k (g / (sqrt(v) + epsilon) + weight_decay y)
    x = (1 - c_k) x + c_k z,  c_k = max(rate_1..rate_k)^2 / sum_i max(rate_1..rate_i)^2
    y = (1 - momentum) z + momentum x

The parameters hold y between `train` and `eval` (lean.train's rollout and the update's
steps: the rollout acts with the weights the update's first gradient is taken at, so the PPO
ratio starts at 1) and x otherwise (the weight averages, checkpoints, the league's snapshots,
evaluation). z, x and v are the
optimiser's state; the step count, the largest rate and the weights' sum are in the
parameter group, so `state_dict` holds everything a resume needs. The learning rate is the
group's "lr" at each step (lean.learn.training.update sets it, the warm-up included).

A step is skipped when `found_inf` (a 0-d tensor, set by the caller as for torch's fused
optimisers) is above 0: one host read per step.
"""

import math

import torch


class ScheduleFreeAdamW(torch.optim.Optimizer):
    """Schedule-free AdamW over `parameters` (module docstring)."""

    def __init__(
        self,
        parameters,
        learning_rate: float,
        momentum: float = 0.9,
        second_moment_decay: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        if not 0.0 < momentum < 1.0:
            raise ValueError(f"momentum is {momentum}, not inside (0, 1)")
        super().__init__(
            parameters,
            dict(
                lr=learning_rate,
                momentum=momentum,
                second_moment_decay=second_moment_decay,
                eps=epsilon,
                weight_decay=weight_decay,
                steps=0,
                largest_rate=0.0,
                weight_sum=0.0,
                training=False,
            ),
        )
        self.found_inf = None

    def sequences(self, parameter) -> dict:
        """The parameter's state, started at its current value (z = x, v = 0)."""
        state = self.state[parameter]
        if not state:
            state["base"] = parameter.detach().clone()
            state["average"] = parameter.detach().clone()
            state["second_moment"] = torch.zeros_like(parameter)
        return state

    @torch.no_grad()
    def train(self) -> None:
        """The parameters to y, where the gradient is taken."""
        for group in self.param_groups:
            if group["training"]:
                continue
            for parameter in group["params"]:
                state = self.sequences(parameter)
                parameter.copy_(state["average"]).lerp_(state["base"], 1.0 - group["momentum"])
            group["training"] = True

    @torch.no_grad()
    def eval(self) -> None:
        """The parameters to x, the averaged weights."""
        for group in self.param_groups:
            if not group["training"]:
                continue
            for parameter in group["params"]:
                parameter.copy_(self.sequences(parameter)["average"])
            group["training"] = False

    @torch.no_grad()
    def step(self, closure=None) -> None:
        if closure is not None:
            raise ValueError("ScheduleFreeAdamW takes no closure")
        if self.found_inf is not None and bool(self.found_inf > 0):
            return
        for group in self.param_groups:
            if not group["training"]:
                raise RuntimeError("step outside train(): the parameters hold x, not y")
            decay, momentum = group["second_moment_decay"], group["momentum"]
            group["steps"] += 1
            rate = group["lr"] * math.sqrt(1.0 - decay ** group["steps"])
            group["largest_rate"] = max(group["largest_rate"], rate)
            weight = group["largest_rate"] ** 2
            group["weight_sum"] += weight
            share = weight / group["weight_sum"] if group["weight_sum"] > 0.0 else 0.0
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.sequences(parameter)
                base, average, second_moment = (
                    state["base"],
                    state["average"],
                    state["second_moment"],
                )
                gradient = parameter.grad
                second_moment.mul_(decay).addcmul_(gradient, gradient, value=1.0 - decay)
                base.addcdiv_(gradient, second_moment.sqrt().add_(group["eps"]), value=-rate)
                if group["weight_decay"] != 0.0:
                    base.add_(parameter, alpha=-rate * group["weight_decay"])
                average.lerp_(base, share)
                parameter.copy_(average).lerp_(base, 1.0 - momentum)
