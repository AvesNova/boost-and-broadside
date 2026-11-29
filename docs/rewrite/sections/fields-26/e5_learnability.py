"""Learnability: train the whole model on the field-edge loss alone (CPU), offset on or off."""
import sys, os, dataclasses, time, torch
from lean import game, model, scripted
from lean.contract import Obs
from lean.learn import LearnConfig, Opponent, start
from lean.learn.rollout import collect
from lean.learn.weights import load_checkpoint
from lean.learn.geometry import observed_rows, pair_query
from lean.game.core import FIELD_RADIUS_SCALE
from lean.model.geometry import take, support_cross_entropy
from lean.model.value import decode_value
zero = sys.argv[2] == "zero"; steps = int(sys.argv[3]); init = sys.argv[4]; extra = sys.argv[5] if len(sys.argv) > 5 else ""
torch.manual_seed(1); gen = torch.Generator().manual_seed(1)
if zero:
    import lean.learn.rollout as R
    _d = R.draw_position_offset
    R.draw_position_offset = lambda *a, **k: _d(*a, **k) * 0.0
ck = load_checkpoint(sys.argv[1], "cpu")
policy = model.Policy(ck["model_config"])
if init == "checkpoint": policy.load_state_dict(ck["live"])
config = dataclasses.replace(LearnConfig(), league_personas=(), self_play_share=1.0)
gc = game.GameConfig(training_spawn=True)
opp = Opponent(scripted.ScriptedConfig(), None)
cache = f"/tmp/claude-1000/-home-vizia-avesnova-boost-and-broadside-v2/37fb8c6c-e7e2-4827-af78-10c9ab60c021/scratchpad/e5_{sys.argv[2]}.pt"
if os.path.exists(cache):
    obs, offset = torch.load(cache, weights_only=False)
else:
    p0 = model.Policy(ck["model_config"]); p0.load_state_dict(ck["live"])
    state, carry = start(config, gc, p0, opp, 32, gen)
    ro = collect(config, gc, p0, opp, state, carry, 256, gen)
    obs, offset = ro.observation, ro.position_offset
    torch.save((obs, offset), cache)
T, V = obs.pos.shape[:2]
table = policy.support("field"); col = policy.config.field_column
def sl(t0, t1, views):
    return Obs(**{f.name: getattr(obs, f.name)[t0:t1][:, views] for f in dataclasses.fields(Obs)}), offset[t0:t1][:, views]
train_views = torch.arange(V)[: int(0.75 * V)]; test_views = torch.arange(V)[int(0.75 * V):]
L = 24
def run(o, off, grad=True):
    observed = observed_rows(o); F = o.field_pos.shape[-2]
    q, _, fs = pair_query(observed, F, None, None, 10**6, 10**6)
    carry = policy.initial_carry(o.pos.shape[1], o.pos.shape[2], "cpu")
    reset = torch.zeros(o.pos.shape[:2], dtype=torch.bool); reset[0] = True
    out = policy.sequence(o, carry, reset, off, q)
    c = take(o.field_pos, q.field_index); r = take(o.field[..., 0] * FIELD_RADIUS_SCALE, q.field_index); a = take(o.pos, q.field_ship)
    d = game.field_edge_distance(c[..., 0], c[..., 1], r, a[..., 0], a[..., 1])
    ce = support_cross_entropy(out.fields[..., None, :], torch.where(fs.valid, d, 0.0)[..., None], table, 0.75)[..., 0]
    v = fs.valid.clone(); v[:8] = False  # burn-in ticks
    return (ce * v).sum() / v.sum(), out.fields, d, v
params = list(policy.parameters())
if extra == "headonly":
    params = [p for n, p in policy.named_parameters() if n.startswith("pair_head.")]
opt = torch.optim.Adam(params, lr=3e-4)
def evaluate(tag):
    with torch.no_grad():
        o, off = sl(T - 96, T, test_views)
        _, lg, d, v = run(o, off)
        p = decode_value(lg, table.centres[0], col.knee); tt = d[v]; e = (p[v] - tt).abs(); b = (tt - tt.mean()).abs(); near = tt < 500
        print(f"{sys.argv[2]} {init} {extra} step {tag}: err {e.mean():.0f} base {b.mean():.0f} near {e[near].mean():.0f}/{b[near].mean():.0f} far {e[~near].mean():.0f}/{b[~near].mean():.0f}", flush=True)
evaluate(0); t0 = time.time()
for s in range(1, steps + 1):
    start_t = int(torch.randint(0, T - 96 - L, ()))
    views = train_views[torch.randperm(len(train_views))[:12]]
    o, off = sl(start_t, start_t + L, views)
    loss, *_ = run(o, off)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 3.0); opt.step()
    if s % 100 == 0: evaluate(s); print(f"  {time.time()-t0:.0f}s loss {loss.item():.3f}", flush=True)
