"""Batched environment: B circuits are built at once, one gate per step.

State:   canonical bit matrix (n-1) x 2n, plus steps left (plus log10 eta and log10 p/0.05,
         if noise_aware).
Actions: every gate (paulis.actions), plus STOP as the last action in reward mode "A".
Episode: from the "do nothing" code until STOP, K = 0, or T_max gates.

Reward (PLAN section 8.4):
    "A": r_t = (K_{t-1} - K_t) / K_0 - c per gate, STOP allowed, 0 for STOP.
    "B": r_t = -K_t / K_0 every step, no STOP (Olle et al. Eq. 10).
Options after Step 5 (the agent got stuck at K/K_0 = 0.02, section 8.4 trap):
    bonus:   + bonus when an episode reaches K = 0 (fix 2)
    log_eps: mode A with r_t = log(K_{t-1}/K_0 + eps) - log(K_t/K_0 + eps) - c (fix 3)
eta and p may be one number or one value per circuit (Step 7).
"""
import numpy as np

import paulis as P
import kl


class CodeEnv:
    def __init__(self, n, B, T_max, p=0.05, eta=0.5, mode="A", c=1e-3, noise_aware=False,
                 bonus=0.0, log_eps=None, line=False):
        assert mode in ("A", "B")
        self.n, self.B, self.T_max, self.mode, self.c = n, B, T_max, mode, c
        self.noise_aware, self.bonus, self.log_eps = noise_aware, bonus, log_eps
        self.gates = P.actions(n, line)                    # line: Step 8, neighbors only
        self.n_actions = len(self.gates) + (1 if mode == "A" else 0)
        self.STOP = len(self.gates) if mode == "A" else None
        self.D, _ = kl.error_pairs(n, 0.05, 0.5)            # pair products (noise-free)
        self.start = P.canonical(P.start_code(n))
        self.set_noise(p, eta)

    def set_noise(self, p, eta):
        p = np.broadcast_to(np.asarray(p, dtype=float), (self.B,))
        eta = np.broadcast_to(np.asarray(eta, dtype=float), (self.B,))
        self.p, self.eta = p.copy(), eta.copy()
        if not hasattr(self, "_w"):
            self._w = {}                                   # weights per (p, eta), cached
        for key in set(zip(p.tolist(), eta.tolist())) - set(self._w):
            self._w[key] = kl.error_pairs(self.n, *key)[1]
        self.W = np.stack([self._w[key] for key in zip(p.tolist(), eta.tolist())])
        self.K0 = self.score(np.repeat(self.start[None], self.B, 0), np.arange(self.B))

    def score(self, codes, rows):
        """K of codes[i] under the noise of circuit rows[i]."""
        return (kl.bad_pairs(codes, self.D) * self.W[rows]).sum(1)

    def reset(self):
        self.codes = np.repeat(self.start[None], self.B, 0)
        self.t = 0
        self.K = self.K0.copy()
        self.done = np.zeros(self.B, dtype=bool)
        self.n_gates = np.zeros(self.B, dtype=int)
        return self.obs()

    def obs(self):
        parts = [self.codes.reshape(self.B, -1).astype(np.float32),
                 np.full((self.B, 1), (self.T_max - self.t) / self.T_max, dtype=np.float32)]
        if self.noise_aware:                               # both roughly in [-1, 1]
            parts.append((np.log10(self.eta)[:, None] / 4).astype(np.float32))
            parts.append((np.log10(self.p / 0.05)[:, None]).astype(np.float32))
        return np.concatenate(parts, 1)

    def step(self, actions):
        """Apply one action per circuit. Finished circuits ignore it and get reward 0."""
        actions = np.asarray(actions)
        live = ~self.done
        reward = np.zeros(self.B)
        stop = live & (actions == self.STOP) if self.mode == "A" else np.zeros(self.B, bool)
        move = live & ~stop
        for a in np.unique(actions[move]):
            idx = np.nonzero(move & (actions == a))[0]
            self.codes[idx] = P.canonical(P.apply_gate(self.codes[idx], self.gates[a]))
        idx = np.nonzero(move)[0]
        K_new = self.K.copy()
        if len(idx):
            K_new[idx] = self.score(self.codes[idx], idx)
        if self.mode == "A" and self.log_eps is not None:
            f = lambda K: np.log(K[move] / self.K0[move] + self.log_eps)
            reward[move] = f(self.K) - f(K_new) - self.c
        elif self.mode == "A":
            reward[move] = (self.K[move] - K_new[move]) / self.K0[move] - self.c
        else:
            reward[move] = -K_new[move] / self.K0[move]
        reward[move & (K_new == 0)] += self.bonus
        self.K = K_new
        self.n_gates += move
        self.t += 1
        self.done = self.done | stop | (move & (K_new == 0)) | (self.t >= self.T_max)
        return self.obs(), reward, self.done.copy()
