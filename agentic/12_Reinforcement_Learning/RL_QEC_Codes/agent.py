"""Policy/value net and the training loop (actor-critic, PLAN section 8.6).

One net, two heads: state in -> one logit per action (policy) and one number (value).
Each update: run B circuits to the end with the current policy, then

    loss = -mean[log pi(a_t|s_t) * A_t] + 0.5 * mean[(G_t - v(s_t))^2] - beta * entropy
    G_t = sum_{t' >= t} gamma^(t'-t) r_t'   (reward still to come),   A_t = G_t - v(s_t)

Budget bookkeeping: every gate applied during training counts as one evaluation,
the same unit as in search.py.
"""
import time
import numpy as np
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def greedy_run(net, env):
    """One deterministic circuit per env slot. Returns final K, gates used, the actions."""
    obs = env.reset()
    actions = []
    with torch.no_grad():
        while not env.done.all():
            logits, _ = net(torch.as_tensor(obs))
            a = logits.argmax(-1).numpy()
            actions.append(a)
            obs, _, _ = env.step(a)
    return env.K.copy(), env.n_gates.copy(), np.array(actions).T


def train(env, n_updates, seed, lr=5e-4, beta=0.01, gamma=1.0, hidden=128, target=0.0,
          greedy_env=None, log_every=10, time_limit=600, save_path=None, verbose=True,
          stop_at_hit=False, on_reset=None):
    """target: the best possible K (Step 3), one number or env.target (one per circuit) if
    None. 'Success' = an episode ends with K <= target.
    on_reset(env, rng): called before every update, e.g. to draw new noise (Step 7).
    stop_at_hit: end training at the first success (Step 6 discovery cost)."""
    rng = np.random.default_rng(seed)
    hit = lambda K: K <= (env.target if target is None else target) * (1 + 1e-6) + 1e-12
    torch.manual_seed(seed)
    obs = env.reset()
    net = Net(obs.shape[1], env.n_actions, hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    evals, first_hit, t_start, t_saved = 0, None, time.time(), time.time()
    log = {k: [] for k in ("update", "evals", "mean_final_K", "success", "mean_gates",
                           "greedy_K", "greedy_gates", "entropy", "seconds")}
    for u in range(n_updates):
        if on_reset is not None:
            on_reset(env, rng)
        obs = env.reset()
        O, A, R, M = [], [], [], []
        while not env.done.all():
            live = ~env.done
            o = torch.as_tensor(obs)
            with torch.no_grad():
                logits, _ = net(o)
            a = torch.distributions.Categorical(logits=logits).sample().numpy()
            before = env.n_gates.sum()
            obs, r, _ = env.step(a)
            evals += int(env.n_gates.sum() - before)
            if first_hit is None and hit(env.K).any():
                first_hit = evals
            O.append(o); A.append(a); R.append(r); M.append(live)
        R, M = np.array(R), np.array(M)                     # (T, B)
        G = np.zeros_like(R)
        run = np.zeros(R.shape[1])
        for t in range(len(R) - 1, -1, -1):
            run = R[t] + gamma * run * M[t]
            G[t] = run
        O = torch.stack(O)                                  # (T, B, obs)
        A = torch.as_tensor(np.array(A))
        G = torch.as_tensor(G, dtype=torch.float32)
        Mt = torch.as_tensor(M)
        logits, v = net(O)
        dist = torch.distributions.Categorical(logits=logits)
        adv = (G - v).detach()[Mt]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        loss = (-(dist.log_prob(A)[Mt] * adv).mean()
                + 0.5 * ((G - v)[Mt] ** 2).mean()
                - beta * dist.entropy()[Mt].mean())
        opt.zero_grad()
        loss.backward()
        opt.step()

        if u % log_every == 0 or u == n_updates - 1:
            gK, gG = (greedy_run(net, greedy_env)[:2] if greedy_env is not None
                      else (np.array([np.nan]), np.array([0])))
            vals = (u, evals, float((env.K / env.K0).mean()), float(hit(env.K).mean()),
                    float(env.n_gates.mean()), float(gK.mean()), float(gG.mean()),
                    float(dist.entropy()[Mt].mean().detach()), time.time() - t_start)
            for k, x in zip(log, vals):
                log[k].append(x)
            if verbose:
                print(f"  upd {u:5d}  evals {evals:9d}  K/K0 {vals[2]:.3f}  success {vals[3]:.3f}"
                      f"  gates {vals[4]:4.1f}  greedy K {vals[5]:.2e} ({vals[6]:.0f} gates)"
                      f"  H {vals[7]:.2f}  {vals[8]:5.0f} s", flush=True)
        if stop_at_hit and first_hit is not None:
            break
        if save_path and time.time() - t_saved > 120:
            torch.save(net.state_dict(), save_path)
            t_saved = time.time()
        if time.time() - t_start > time_limit:
            if verbose:
                print(f"  stopped at the {time_limit} s limit")
            break
    if save_path:
        torch.save(net.state_dict(), save_path)
    log = {k: np.array(v) for k, v in log.items()}
    log["first_hit"] = first_hit
    return net, log
