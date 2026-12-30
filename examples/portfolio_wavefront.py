"""Exact finite Bayesian research allocation; not a market backtest.

Run: python examples/portfolio_wavefront.py (requires NumPy).
A unit-cost assay reveals one binary latent parameter perfectly. The
terminal investor can hold at most two positively oriented satellite
strategies and an unrestricted incumbent hedge.
"""
from functools import lru_cache
from itertools import combinations, product

import numpy as np

# Each parameter is (prior probability of high, low, high).
# Independent candidate means and loadings on the known incumbent.
CANDIDATES = (
    ((0.5, 0.65, 1.25), (0.80, 0.0, 0.85)),
    ((0.5, 0.25, 0.75), (0.35, 0.0, 0.85)),
    ((0.5, 0.15, 0.55), (0.15, 0.0, 0.85)),
)
PARAMS = tuple(p for candidate in CANDIDATES for p in candidate)
START = (-1,) * len(PARAMS)  # unknown=-1, low=0, high=1
ALL = tuple(range(len(PARAMS)))
MEANS, LOADINGS = ALL[::2], ALL[1::2]
NAMES = ('A mean', 'A loading', 'B mean', 'B loading', 'C mean', 'C loading')
SUBSETS = [(0,) + tuple(i + 1 for i in s)
           for k in range(3) for s in combinations(range(len(CANDIDATES)), k)]


def moments(state):
    """Posterior means and posterior expected *conditional* covariance."""
    p = np.array([pr if s == -1 else s for s, (pr, _, _) in zip(state, PARAMS)])
    lo, hi = np.array([(lo, hi) for _, lo, hi in PARAMS]).T
    m = lo + p * (hi - lo)
    mu = np.r_[1., m[::2]]
    beta = np.r_[1., m[1::2]]
    cov = np.outer(beta, beta)
    np.fill_diagonal(cov, 1.)
    return mu, cov


@lru_cache(None)
def terminal(state):
    """Max posterior expected quadratic utility over feasible portfolios."""
    mu, cov = moments(state)
    def value(s):
        i = list(s)
        m, v = mu[i], cov[np.ix_(i, i)]
        w = np.linalg.solve(v, m)
        # A boundary optimum occurs on a smaller subset, also enumerated.
        return float(m @ w) if np.all(w[1:] >= -1e-12) else -np.inf
    return max((value(s), s) for s in SUBSETS)


def reveal(state, j):
    assert state[j] == -1
    pr = PARAMS[j][0]
    return [(1 - pr, state[:j] + (0,) + state[j + 1:]),
            (pr, state[:j] + (1,) + state[j + 1:])]


@lru_cache(None)
def optimal(state, budget, allowed):
    """Bellman recursion; optional stopping and hard assay budget."""
    if budget == 0:
        return terminal(state)[0], -1
    actions = [(sum(p * optimal(s, budget - 1, allowed)[0]
                    for p, s in reveal(state, j)), j)
               for j in allowed if state[j] == -1]
    return max(actions + [(terminal(state)[0], -1)])


def fixed(state, actions):
    """Value of an ex ante fixed set of assays; portfolio still adapts."""
    if not actions:
        return terminal(state)[0]
    return sum(p * fixed(s, actions[1:]) for p, s in reveal(state, actions[0]))


def cluster_value(n_revealed):
    """Three unit-Sharpe candidates, two equiprobable independent labels.

    Same label => rho=.9; different => zero. Only two may be deployed.
    Enumerate the observed label vector and integrate unobserved labels.
    """
    total = 0.
    for observed in product((0, 1), repeat=n_revealed):
        labels = observed + (-1,) * (3 - n_revealed)
        rho = [0.45 if -1 in (labels[i], labels[j]) else
               0.9 * (labels[i] == labels[j])
               for i, j in combinations(range(3), 2)]
        total += max(2 / (1 + r) for r in rho) / 2**n_revealed
    return total


def main():
    print('Cluster-label assays:', [round(cluster_value(k), 6) for k in range(4)])
    print('No assays:', round(terminal(START)[0], 6))
    for b in (1, 2, 3):
        joint = optimal(START, b, ALL)[0]
        mean = optimal(START, b, MEANS)[0]
        loading = optimal(START, b, LOADINGS)[0]
        static = max(fixed(START, s) for s in combinations(ALL, b))
        print(f'Budget {b}: joint={joint:.6f} means={mean:.6f} '
              f'loadings={loading:.6f} fixed={static:.6f}')
        assert joint >= max(mean, loading, static) - 1e-12
    v, j = optimal(START, 2, ALL)
    print('First assay:', NAMES[j])
    for p, s in reveal(START, j):
        continuation, k = optimal(s, 1, ALL)
        print(f'  outcome={s[j]} p={p:.2f}: {NAMES[k]}, value={continuation:.6f}')
    assert j == 0
    assert [optimal(s, 1, ALL)[1] for _, s in reveal(START, j)] == [3, 1]
    assert np.isclose(v, 1.5184549656009925)
    assert np.isclose(cluster_value(0), cluster_value(1))
    assert cluster_value(2) > cluster_value(1)
    # Check positive definiteness and reduced terminal payoff at every
    # reachable posterior state.
    for state in product((-1, 0, 1), repeat=len(PARAMS)):
        mu, cov = moments(state)
        assert np.min(np.linalg.eigvalsh(cov)) > 0
        beta = cov[0, 1:]
        residual = np.maximum(mu[1:] - beta, 0.)**2 / (1 - beta**2)
        assert np.isclose(terminal(state)[0], 1 + sum(sorted(residual)[-2:]))


if __name__ == '__main__':
    main()
