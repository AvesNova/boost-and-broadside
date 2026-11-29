"""Capacity check: real Encoder + PairHead field path on synthetic ship/field positions."""
import sys, math, time, dataclasses, torch
from lean import game, contract
from lean.model import ModelConfig, Policy, draw_position_offset
from lean.model.geometry import PairQuery, support_cross_entropy
from lean.model.value import decode_value
from lean.game.core import draw_fields, FIELD_RADIUS_SCALE
torch.manual_seed(0)
combine = sys.argv[1]; mode = sys.argv[2]  # mode: encoder (ship tokens straight from encoder) 
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 600
mc = ModelConfig(pair_combine=combine)
policy = Policy(mc)
gc = game.GameConfig()
enc, head, code = policy.encoder, policy.pair_head, policy.position_code
params = list(enc.parameters()) + list(head.parameters())
opt = torch.optim.Adam(params, lr=1e-3)
table = policy.support("field"); col = mc.field_column
E, N, F = 256, 8, 10
def batch():
    fields = draw_fields(gc, E, None, "cpu")  # (E,5,F)
    r = gc.arena_radius * torch.sqrt(torch.rand(E, N)); a = 2*math.pi*torch.rand(E, N)
    pos = torch.stack([r*a.cos(), r*a.sin()], -1)
    fpos = torch.stack([fields[:,0], fields[:,1]], -1)
    field = torch.stack([fields[:,2]/1000, fields[:,3]/40, fields[:,4]/0.3466/2], -1)
    off = draw_position_offset(mc, E, None, "cpu")[:, None] if mode != "nooffset" else torch.zeros(E,1,2)
    ship_in = torch.zeros(E, N, contract.SHIP_FEATURES + 2)
    ship_in = torch.cat([ship_in, code(pos + off)], -1)
    game_in = torch.cat([torch.zeros(E, 1, contract.GLOBAL_FEATURES), code(off)], -1)
    field_in = torch.cat([field, code(fpos + off)], -1)
    pending = torch.full((E, N), contract.NO_PENDING)
    target = torch.cdist(pos, fpos) - fields[:, 2][:, None, :]  # (E,N,F)
    return ship_in, pending, game_in, field_in, target
for step in range(steps + 1):
    ship_in, pending, game_in, field_in, target = batch()
    tokens, memory = enc(ship_in[None], pending[None], game_in[None], field_in[None])
    ships = tokens[:, :, 1:]
    fs = torch.arange(N).repeat_interleave(F).expand(1, E, N*F)
    fi = torch.arange(F).repeat(N).expand(1, E, N*F)
    q = PairQuery(torch.zeros(1,E,1,dtype=torch.long), torch.ones(1,E,1,dtype=torch.long), fs, fi)
    _, logits = head(ships, memory, q)
    t = target.reshape(1, E, N*F)
    loss = support_cross_entropy(logits[..., None, :], t[..., None], table, 0.75).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        with torch.no_grad():
            pred = decode_value(logits, table.centres[0], col.knee)
            err = (pred - t).abs(); base = (t - t.mean()).abs(); near = t < 500
            print(f"{combine} {mode} step {step} loss {loss.item():.3f} err {err.mean():.0f} base {base.mean():.0f} near {err[near].mean():.0f}/{base[near].mean():.0f} far {err[~near].mean():.0f}/{base[~near].mean():.0f}", flush=True)
