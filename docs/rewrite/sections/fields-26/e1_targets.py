import torch, dataclasses
from lean import game
from lean.learn.tests.setting import small
from lean.learn.rollout import collect
from lean.learn.geometry import observed_rows, pair_query
from lean.game.core import FIELD_RADIUS_SCALE
cfg, gc, policy, opp, state, carry, gen = small(envs=8, game_config=game.GameConfig(training_spawn=True, clock_ticks=40))
ro = collect(cfg, gc, policy, opp, state, carry, 120, gen)
obs = ro.observation
print("ticks/views", obs.pos.shape, "resets", ro.reset.sum().item())
tab = ro.deal_table
rows = ro.deal_row
fp = tab["field_pos"][rows]  # (T,S,F,2)
print("field_pos via deal table == observed:", torch.equal(fp, obs.field_pos))
print("field via deal table == observed:", torch.equal(tab["field"][rows], obs.field))
# targets
observed = observed_rows(obs)
F = obs.field_pos.shape[-2]
q, ships, fs = pair_query(observed, F, None, None, 0, 10**6)
from lean.model.geometry import take
centre = take(obs.field_pos, q.field_index); rad = take(obs.field[...,0]*FIELD_RADIUS_SCALE, q.field_index)
at = take(obs.pos, q.field_ship)
d = game.field_edge_distance(centre[...,0], centre[...,1], rad, at[...,0], at[...,1])
# independent: from fields drawn & ship slot
T,S,N,_ = obs.pos.shape
ref = torch.cdist(obs.pos.reshape(-1,N,2), obs.field_pos.reshape(-1,F,2)).reshape(T,S,N,F) - obs.field[...,0][:, :, None, :]*1000
refq = ref.reshape(T,S,N*F).gather(-1, (q.field_ship*F+q.field_index))
v = fs.valid
print("target match:", (d-refq)[v].abs().max().item(), "valid", v.sum().item())
print("target stats mean %.0f std %.0f min %.0f max %.0f; share <500: %.3f, inside: %.3f" % (d[v].mean(), d[v].std(), d[v].min(), d[v].max(), (d[v]<500).float().mean(), (d[v]<0).float().mean()))
print("radius stats", (obs.field[...,0]*1000)[0,0])
print("field pos", obs.field_pos[0,0])
print("arena", gc.arena_radius)
