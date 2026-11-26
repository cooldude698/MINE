import argparse, glob, os, time, numpy as np, torch, torch.nn as nn, gymnasium as gym
from torch.distributions import Bernoulli
from gymnasium.vector import AsyncVectorEnv
from doom_env import make_env
from model import Net, input_dim, encode_obs
p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=200000); p.add_argument("--num-envs", type=int, default=16)
p.add_argument("--n-steps", type=int, default=256); p.add_argument("--ckpt-dir", default="training/ckpts")
p.add_argument("--maps", default="training/maps")
A = p.parse_args()
wads = sorted(glob.glob(os.path.join(A.maps, "*.wad"))) or ["maps/two_rooms.wad"]
print("maps:", wads, flush=True)
class Shaped(gym.Wrapper):
    def __init__(self, env): super().__init__(env); self.seen = set()
    def reset(self, **kw): self.seen = set(); return self.env.reset(**kw)
    def step(self, a):
        obs, r, t, tr, info = self.env.step(a); r = float(r) - 0.001
        try:
            st = self.env.unwrapped.game.get_state()
            c = (int(st.player.x)//128, int(st.player.y)//128)
            if c not in self.seen: self.seen.add(c); r += 0.05
        except Exception: pass
        return obs, r, t, tr, info
def make(i):
    def _f():
        e = make_env(wads[i % len(wads)]); e.reset(seed=1000+i); return Shaped(e)
    return _f
venv = AsyncVectorEnv([make(i) for i in range(A.num_envs)])
osp, asp = venv.single_observation_space, venv.single_action_space
net = Net(input_dim(osp), int(asp.n.shape[0])); opt = torch.optim.Adam(net.parameters(), lr=3e-4)
os.makedirs(A.ckpt_dir, exist_ok=True)
def batch(obs):
    n = len(next(iter(obs.values())))
    return torch.as_tensor(np.stack([encode_obs(osp, {k: v[i] for k, v in obs.items()}) for i in range(n)])).float()
obs_b = batch(venv.reset())
for it in range(A.iters):
    t0 = time.time(); h = net.init_h(A.num_envs, "cpu"); O, AC, R, V, D, LP = [], [], [], [], [], []
    for t in range(A.n_steps):
        with torch.no_grad():
            logits, val, h = net(obs_b, h); d = Bernoulli(logits=logits)
            a = d.sample(); lp = d.log_prob(a).sum(1)
        obs2, r, t, tr, info = venv.step(a.numpy().astype(np.int8))
        O.append(obs_b); AC.append(a); R.append(torch.as_tensor(r, dtype=torch.float32)); V.append(val)
        LP.append(lp); D.append(torch.as_tensor(np.logical_or(t, tr), dtype=torch.float32)); obs_b = batch(obs2)
    with torch.no_grad(): _, lv, _ = net(obs_b, h)
    n = A.n_steps; adv = torch.zeros(n, A.num_envs); ret = torch.zeros(n, A.num_envs); gae = torch.zeros(A.num_envs)
    for t in reversed(range(n)):
        nt = 1 - D[t]; adv[t] = gae = R[t] + 0.99*lv*nt - V[t] + 0.99*0.95*nt*gae; ret[t] = adv[t] + V[t]; lv = V[t]
    X = torch.cat(O); aa = torch.cat(AC).reshape(-1, net.actor.out_features); adv_f = adv.reshape(-1); ret_f = ret.reshape(-1)
    logits, vals, _ = net(X, net.init_h(X.shape[0], "cpu")); d = Bernoulli(logits=logits)
    lp = d.log_prob(aa).sum(1); ratio = (lp - torch.cat(LP).reshape(-1)).exp()
    loss = -torch.min(ratio*adv_f, torch.clamp(ratio, .8, 1.2)*adv_f).mean() - 0.01*d.entropy().sum(1).mean() + 0.5*(vals-ret_f).pow(2).mean()
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), .5); opt.step()
    if it % 10 == 0: print(f"it {it} loss {loss.item():.3f} ret {ret_f.mean():.2f} {time.time()-t0:.1f}s", flush=True)
    if it % 100 == 0: torch.save(net.state_dict(), f"{A.ckpt_dir}/it{it}.pt"); print("CKPT", it, flush=True)
torch.save(net.state_dict(), f"{A.ckpt_dir}/final.pt")
