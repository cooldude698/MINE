import os, numpy as np, torch, torch.nn as nn
from gymnasium import spaces
DROP = {"rgb", "depth"}
def leaf_dim(sp):
    if isinstance(sp, spaces.Dict): return sum(leaf_dim(s) for s in sp.spaces.values())
    if isinstance(sp, spaces.MultiDiscrete): return int(np.sum(sp.nvec))
    if isinstance(sp, spaces.MultiBinary): return int(len(sp.n))
    if isinstance(sp, spaces.Discrete): return sp.n
    return int(np.prod(sp.shape))
def encode_leaf(sp, v):
    v = np.asarray(v)
    if isinstance(sp, spaces.MultiDiscrete):
        v = v.astype(np.int64)
        return np.concatenate([np.eye(int(n), dtype=np.float32)[v[..., i]] for i, n in enumerate(sp.nvec)]).ravel()
    if isinstance(sp, spaces.MultiBinary): return v.astype(np.float32).ravel()
    if isinstance(sp, spaces.Discrete): return np.eye(sp.n, dtype=np.float32)[int(v)]
    v = v.astype(np.float32)
    if np.isfinite(sp.low).all() and np.isfinite(sp.high).all():
        return (2.0*(v-sp.low)/(sp.high-sp.low+1e-6)-1.0).ravel()
    return np.clip(v, -1e3, 1e3).ravel()
def encode_obs(obs_space, obs):
    f = []
    for k, sp in obs_space.spaces.items():
        if k in DROP: continue
        v = obs[k]
        if isinstance(sp, spaces.Dict):
            for k2, sp2 in sp.spaces.items(): f.append(encode_leaf(sp2, np.asarray(v[k2])))
        else: f.append(encode_leaf(sp, np.asarray(v)))
    return np.concatenate(f).astype(np.float32)
class Net(nn.Module):
    def __init__(self, in_dim, n_act, hidden=256, lstm=256):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.lstm = nn.LSTM(hidden, lstm, batch_first=True)
        self.actor = nn.Linear(lstm, n_act); self.critic = nn.Linear(lstm, 1); self.ldim = lstm
    def forward(self, x, h):
        y, h = self.lstm(self.fc(x).unsqueeze(1), h)
        return self.actor(y.squeeze(1)), self.critic(y.squeeze(1)).squeeze(-1), h
class DoomAgent:
    def __init__(self, observation_space, action_space, device):
        self.dev = torch.device("cpu"); self.obs_space = observation_space
        in_dim = sum(leaf_dim(sp) for k, sp in observation_space.spaces.items() if k not in DROP)
        n_act = int(action_space.n.shape[0])
        self.net = Net(in_dim, n_act).to(self.dev)
        w = os.path.join(os.path.dirname(__file__), "weights", "policy.pt")
        if os.path.exists(w): self.net.load_state_dict(torch.load(w, map_location=self.dev))
        self.net.eval(); self.h = None; self.last = np.zeros(n_act, dtype=np.int8)
    def reset(self):
        self.h = (torch.zeros(1,1,self.net.ldim,device=self.dev), torch.zeros(1,1,self.net.ldim,device=self.dev))
    def act(self, observation):
        try:
            x = torch.as_tensor(encode_obs(self.obs_space, observation)).unsqueeze(0).to(self.dev)
            with torch.no_grad(), torch.inference_mode():
                logits, _, self.h = self.net(x, self.h)
            a = (logits.squeeze(0) > 0).cpu().numpy().astype(np.int8)
            self.last = a; return a
        except Exception:
            return self.last
