"""Collect real 4v4 data with arm 3's BC checkpoint on the CPU; save trunk tokens, memory etc."""
import sys, dataclasses, torch
from lean import game, model, scripted
from lean.learn import LearnConfig, Opponent, start
from lean.learn.rollout import collect
from lean.learn.weights import load_checkpoint
from lean.learn.geometry import observed_rows, pair_query
from lean.game.core import FIELD_RADIUS_SCALE
from lean.model.geometry import take
torch.manual_seed(1); gen = torch.Generator().manual_seed(1)
import os
if os.environ.get("ZERO_OFFSET"):
    import lean.learn.rollout as R
    _d = R.draw_position_offset
    R.draw_position_offset = lambda *a, **k: _d(*a, **k) * 0.0
ck = load_checkpoint(sys.argv[1], "cpu")
policy = model.Policy(ck["model_config"]); policy.load_state_dict(ck["live"]); policy.eval()
config = dataclasses.replace(LearnConfig(), league_personas=(), self_play_share=1.0)
gc = game.GameConfig(training_spawn=True)
opp = Opponent(scripted.ScriptedConfig(), None)
envs, ticks = int(sys.argv[2]), int(sys.argv[3])
state, carry = start(config, gc, policy, opp, envs, gen)
ro = collect(config, gc, policy, opp, state, carry, ticks, gen)
obs = ro.observation
observed = observed_rows(obs)
F = obs.field_pos.shape[-2]
q, ships_s, fs = pair_query(observed, F, None, None, 10**6, 10**6)
cap = {}
policy.heads.register_forward_hook(lambda m, i, o: cap.__setitem__("trunk", i[0].detach()))
policy.encoder.register_forward_hook(lambda m, i, o: cap.__setitem__("enc", (o[0].detach(), o[1].detach())))
with torch.no_grad():
    out = policy.sequence(obs, ro.initial_carry, ro.reset, ro.position_offset, q)
centre = take(obs.field_pos, q.field_index); rad = take(obs.field[..., 0] * FIELD_RADIUS_SCALE, q.field_index)
at = take(obs.pos, q.field_ship)
d = game.field_edge_distance(centre[..., 0], centre[..., 1], rad, at[..., 0], at[..., 1])
torch.save(dict(trunk=cap["trunk"], enc_tokens=cap["enc"][0], memory=cap["enc"][1], field_logits=out.fields,
                q_ship=q.field_ship, q_field=q.field_index, valid=fs.valid, target=d, pos=obs.pos, heading=obs.heading, field_pos=obs.field_pos,
                field=obs.field, offset=ro.position_offset, observed=observed, edge_logits=out.edge), sys.argv[4])
print("saved", d.shape, fs.valid.sum().item())
