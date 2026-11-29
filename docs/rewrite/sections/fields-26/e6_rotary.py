"""Does a relative-frame (rotary) combine read the field edge off the frozen trunk + memory?"""
import sys, torch, torch.nn as nn, torch.nn.functional as F
from lean.model import ModelConfig, Policy
from lean.model.policy import field_heading
from lean.model.geometry import PairHead, PairQuery, support_cross_entropy, take, initialise_last
from lean.model.value import decode_value
torch.manual_seed(0)
D = torch.load(sys.argv[1]); steps = int(sys.argv[2])
mc = ModelConfig(); pol = Policy(mc); table = pol.support("field"); col = mc.field_column
rot = pol.rotary
v, t = D["valid"], D["target"]; T, V, K = t.shape
ship_ang = rot.angles(D["pos"], D["heading"])            # (T,V,N,P)
field_ang = rot.angles(D["field_pos"], field_heading(D["field_pos"]))  # (T,V,F,P)
P = ship_ang.shape[-1]; print("rotary pairs", P)
class Rotary(nn.Module):
    def __init__(s, hidden=128, mode="rotary"):
        super().__init__(); s.mode = mode; h = hidden
        s.sn = nn.RMSNorm(mc.width); s.fn = nn.RMSNorm(mc.map_width)
        s.u = nn.Linear(mc.width, h); s.v = nn.Linear(mc.map_width, h)
        s.n = nn.RMSNorm(h); s.last = nn.Linear(h, col.bins); initialise_last(s.last, (col,))
    def forward(s, ships, mem, qs, qf, sa, fa):
        u = take(s.u(s.sn(ships)), qs); w = take(s.v(s.fn(mem)), qf)
        if s.mode == "rotary":
            a = take(sa, qs) ; b = take(fa, qf); h = u.shape[-1] // 2
            def rotate(x, ang):
                re, im = x[..., :h], x[..., h:]
                c = torch.cat([ang.cos(), torch.ones(ang.shape[:-1] + (h - P,))], -1)
                sn = torch.cat([ang.sin(), torch.zeros(ang.shape[:-1] + (h - P,))], -1)
                return re * c - im * sn, re * sn + im * c
            ur, ui = rotate(u, a); wr, wi = rotate(w, b)
            z = torch.cat([ur * wr + ui * wi, ur * wi - ui * wr], -1)
        else:
            z = u * w
        return s.last(F.gelu(s.n(z)))
train_v = torch.arange(V) < int(0.75 * V)
for mode in ("product", "rotary"):
    torch.manual_seed(0); head = Rotary(mode=mode); opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    for s in range(steps + 1):
        ti = torch.randint(0, T, (32,)); vi = torch.randint(0, int(0.75 * V), (32,))
        args = [x[ti, vi][None] for x in (D["trunk"], D["memory"], D["q_ship"], D["q_field"], ship_ang, field_ang)]
        lg = head(*args)
        tt = t[ti, vi][None]; vv = v[ti, vi][None]
        ce = support_cross_entropy(lg[..., None, :], torch.where(vv, tt, 0.0)[..., None], table, 0.75)[..., 0]
        loss = (ce * vv).sum() / vv.sum(); opt.zero_grad(); loss.backward(); opt.step()
        if s % 500 == 0 and s:
            with torch.no_grad():
                tv = ~train_v
                lg = head(*[x[:, tv] for x in (D["trunk"], D["memory"], D["q_ship"], D["q_field"], ship_ang, field_ang)])
                p = decode_value(lg, table.centres[0], col.knee); m = v[:, tv]; tt = t[:, tv][m]; e = (p[m] - tt).abs(); b = (tt - tt.mean()).abs()
                near = tt.abs() < 500; ins = tt < 0
                print(f"{mode} step {s}: err {e.mean():.0f} base {b.mean():.0f} | near(|d|<500) {e[near].mean():.0f}/{b[near].mean():.0f} | inside {e[ins].mean():.0f}/{b[ins].mean():.0f} | far {e[~near].mean():.0f}/{b[~near].mean():.0f}", flush=True)
