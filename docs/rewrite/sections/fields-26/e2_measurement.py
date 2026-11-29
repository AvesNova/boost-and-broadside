import torch
from lean.model import ModelConfig, Policy
from lean.model.geometry import support_targets
from lean.learn.diagnostics import split_errors, column_error
p = Policy(ModelConfig()); t = p.support("field"); col = p.config.field_column
d = torch.tensor([-300., 100., 400., 2000., 4000.])
w = torch.ones(5)
# perfect head (log of its own HL-Gauss target)
logits = torch.log(support_targets(d[:, None], t)[:, 0] + 1e-12)
err = column_error(col, logits, d, t.centres[0])
print("perfect head |decoded - target|:", err)
# constant head predicting 1240 (mean)
const = torch.log(support_targets(torch.full((5, 1), 1240.), t)[:, 0] + 1e-12)
for name, lg in (("perfect", logits), ("constant", const)):
    out = {}
    e = column_error(col, lg, d, t.centres[0])
    split_errors(out, "f", "m", col, e, d, w, {"": w > 0, "near": d < 500, "far": d >= 500})
    print(name, {k.split("/", 1)[-1]: round(float(v[0] / v[1]), 1) for k, v in out.items()})
print("by hand: mean", d.mean().item(), "baseline all", (d - d.mean()).abs().mean().item(), "near", (d[:3] - d.mean()).abs().mean().item(), "far", (d[3:] - d.mean()).abs().mean().item())
