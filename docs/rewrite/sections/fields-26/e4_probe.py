import sys, torch, math
from lean.model import ModelConfig, Policy
from lean.model.geometry import PairHead, PairQuery, support_cross_entropy, take
from lean.model.value import decode_value
torch.manual_seed(0)
D = torch.load(sys.argv[1])
mc = ModelConfig(); pol = Policy(mc); table = pol.support("field"); col = mc.field_column
v, t = D["valid"], D["target"]
def report(name, logits, mask):
    pred = decode_value(logits, table.centres[0], col.knee)
    tt = t[mask]; p = pred[mask]; base = (tt - tt.mean()).abs(); e = (p - tt).abs(); near = tt < 500
    print(f"{name}: err {e.mean():.0f} base {base.mean():.0f} | near {e[near].mean():.0f}/{base[near].mean():.0f} | far {e[~near].mean():.0f}/{base[~near].mean():.0f}", flush=True)
report("checkpoint head (all)", D["field_logits"], v)
# held out: views split
T, V, K = t.shape
train_v = torch.arange(V) < int(0.75 * V)
mtrain = v & train_v[None, :, None]; mtest = v & ~train_v[None, :, None]
# linear probes from trunk
from lean.model.position import FourierCode
code = Policy(mc).position_code
obs_ok = D["observed"]
def ridge(X, Y, Xt, Yt, lam=1e-2):
    X1 = torch.cat([X, torch.ones(len(X), 1)], 1); Xt1 = torch.cat([Xt, torch.ones(len(Xt), 1)], 1)
    W = torch.linalg.solve(X1.T @ X1 + lam * torch.eye(X1.shape[1]), X1.T @ Y)
    P = Xt1 @ W
    return 1 - ((P - Yt) ** 2).sum(0) / ((Yt - Yt.mean(0)) ** 2).sum(0)
offset = D["offset"]  # (T,V,2)
pos = D["pos"]
codes = code((pos + offset[:, :, None]).reshape(-1, 2)).reshape(T, V, -1, code.features)
for which in ("enc_tokens", "trunk"):
    X = D[which]
    if which == "enc_tokens": X = X[:, :, 1:]
    om = obs_ok
    tr = om & train_v[None, :, None]; te = om & ~train_v[None, :, None]
    r2c = ridge(X[tr].double(), codes[tr].double(), X[te].double(), codes[te].double())
    r2p = ridge(X[tr].double(), pos[tr].double(), X[te].double(), pos[te].double())
    rad = pos.norm(dim=-1, keepdim=True)
    r2r = ridge(X[tr].double(), rad[tr].double(), X[te].double(), rad[te].double())
    print(f"linear probe {which}: R2 code(pos+offset) by period (cos,x-dir):", [round(float(r2c[i*1]),2) for i in range(0, 18, 3)], "mean", round(float(r2c.mean()),3), "| R2 true pos", [round(float(x),3) for x in r2p], "| R2 |pos|", round(float(r2r[0]),3), flush=True)
# fresh field-head retrained on frozen features
steps = int(sys.argv[2])
for which in ("trunk", "enc_tokens"):
  for combine in ("product", "sum"):
    torch.manual_seed(0)
    cfg = ModelConfig(pair_combine=combine)
    head = PairHead(cfg)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    ships = D[which] if which == "trunk" else D[which][:, :, 1:]
    mem = D["memory"]
    for s in range(steps + 1):
        ti = torch.randint(0, T, (32,))
        vi = torch.randint(0, int(0.75 * V), (32,))
        sh = ships[ti, vi][None]; me = mem[ti, vi][None]
        q = PairQuery(torch.zeros(1, 32, 1, dtype=torch.long), torch.ones(1, 32, 1, dtype=torch.long), D["q_ship"][ti, vi][None], D["q_field"][ti, vi][None])
        _, lg = head(sh, me, q)
        tt = t[ti, vi][None]; vv = v[ti, vi][None]
        ce = support_cross_entropy(lg[..., None, :], torch.where(vv, tt, 0.0)[..., None], table, 0.75)[..., 0]
        loss = (ce * vv).sum() / vv.sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        tv = ~train_v
        sh = ships[:, tv]; me = mem[:, tv]
        q = PairQuery(torch.zeros(T, int(tv.sum()), 1, dtype=torch.long), torch.ones(T, int(tv.sum()), 1, dtype=torch.long), D["q_ship"][:, tv], D["q_field"][:, tv])
        _, lg = head(sh, me, q)
        full = torch.zeros(T, V, K, lg.shape[-1]); full[:, tv] = lg
    report(f"fresh head on frozen {which} ({combine}, {steps} steps, held-out views)", full, mtest)
