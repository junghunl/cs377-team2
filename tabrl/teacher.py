"""Teacher: one TabPFN regressor over features [s, onehot(a)] whose predictions are Q_T(s, a), fitted by in-context
fitted Q-iteration (FQI) on its own Bellman targets.

TabPFN 3.5 = the default model of pip tabpfn 9.x (needs TABPFN_TOKEN in .env, never printed).
"""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def load_dotenv():
    """TABPFN_TOKEN from the project's .env (never printed)."""
    path = Path(__file__).resolve().parent.parent / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


class Teacher:
    """Q_T(s, a) = TabPFN([s, onehot(a)])."""

    def __init__(self, n_actions, n_estimators=1, device="cuda", seed=0, chunk=2000):
        load_dotenv()
        from tabpfn import TabPFNRegressor
        self.nA, self.chunk = n_actions, chunk
        self.model = TabPFNRegressor(device=device, n_estimators=n_estimators, random_state=seed,
                                     fit_mode="fit_with_cache")
        self.ready, self.n_fits = False, 0

    def feat(self, s, a):
        return np.concatenate([np.asarray(s, np.float32), np.eye(self.nA, dtype=np.float32)[a]], 1)

    def fit(self, X, y):
        self.model.fit(X, np.asarray(y, np.float32))
        self.ready = True
        self.n_fits += 1

    def q(self, s):
        """Q_T(s, .) for every state: [N, n_actions]."""
        s = np.asarray(s, np.float32).reshape(-1, np.shape(s)[-1])
        n = len(s)
        X = self.feat(np.repeat(s, self.nA, 0), np.tile(np.arange(self.nA), n))
        rows = self.chunk * self.nA
        out = [np.asarray(self.model.predict(X[i:i + rows]), np.float32) for i in range(0, len(X), rows)]
        return np.concatenate(out).reshape(n, self.nA)


class OutputCache:
    """Q_T(s, .) per buffer row for the loss paths. The teacher only changes at a refit, so the whole buffer is
    evaluated once per refit and new rows in batches; rows not filled yet are masked out (TD loss only)."""

    def __init__(self, capacity, n_actions):
        self.qt = np.zeros((capacity, n_actions), np.float32)
        self.valid = np.zeros(capacity, bool)

    def invalidate(self, i=None):
        if i is None:
            self.valid[:] = False
        else:
            self.valid[i] = False

    def fill(self, buf, teacher, chunk=2000):
        idx = np.flatnonzero(~self.valid[:buf.size])
        for j in range(0, len(idx), chunk):
            k = idx[j:j + chunk]
            self.qt[k] = teacher.q(buf.take(k).s)
            self.valid[k] = True

    def get(self, idx):
        return SimpleNamespace(q=self.qt[idx], mask=self.valid[idx].astype(np.float32))


def clip_bounds(r, gamma):
    """Range of any value when every reward lies in [min(r, 0), max(r, 0)]: [r_lo, r_hi] / (1 - gamma)."""
    return min(float(r.min()), 0.0) / (1 - gamma), max(float(r.max()), 0.0) / (1 - gamma)


class FQI:
    """In-context FQI on the teacher's own Bellman targets, k backups per refit (one refit = one teacher run).

        r~ = r + U(0, noise) once per refit (TabPFN cannot fit constant labels)
        y  = r~ + gamma (1 - d) max_a' Q_T(s', a')
        warm_start=True : the previous teacher is Q_0 and the k backups continue from it (the first refit starts
                          from fit(r~)); False (cold) = every refit starts from Q_0 = fit(r~) (k + 1 fits).
        clip=True       : every target is clipped to clip_bounds(r) (stops errors compounding over the backups).
    Without clip the targets can explode. TabPFN cannot fit targets that are not finite or beyond FIT_LIMIT
    (float32 overflow in its target scaling), so such a backup is not fitted: the refit stops there and the teacher
    stays as last fitted (refits.csv aborted = 1).
    """
    FIT_LIMIT = 1e18

    def __init__(self, gamma, seed=0, k=10, warm_start=True, clip=True, noise=1e-4):
        if k < 1:
            raise ValueError("label fqi: k must be >= 1")
        self.gamma, self.k, self.warm_start, self.clip, self.noise = gamma, k, warm_start, clip, noise
        self.rng = np.random.default_rng(seed + 2)
        self.stats = {}  # targets of the last backup (before clipping), for refits.csv

    def fit(self, ctx, teacher):
        X = teacher.feat(ctx.s, ctx.a)
        r = ctx.r + self.rng.uniform(0, self.noise, len(ctx)).astype(np.float32)
        lo, hi = clip_bounds(ctx.r, self.gamma)
        cont = self.gamma * (1 - ctx.d)
        if not (self.warm_start and teacher.ready):
            teacher.fit(X, r)
        for _ in range(self.k):
            y = r + cont * teacher.q(ctx.s2).max(1)
            self.stats = dict(y_mean=float(y.mean()), y_min=float(y.min()), y_max=float(y.max()), lo=lo, hi=hi,
                              out_frac=float(((y < lo) | (y > hi)).mean()), aborted=0)
            if self.clip:
                y = np.clip(y, lo, hi)
            if not (np.isfinite(y).all() and np.abs(y).max() <= self.FIT_LIMIT):
                self.stats["aborted"] = 1
                return
            teacher.fit(X, y)
