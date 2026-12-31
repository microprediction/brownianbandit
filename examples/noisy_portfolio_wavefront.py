"""Exact finite Bayesian allocation with repeated noisy mean and pair assays.

Run: python examples/noisy_portfolio_wavefront.py
Synthetic latent mechanisms, not a market backtest. Conditional on the
six binary latent parameters, each assay outcome is independent.
"""
from itertools import product, combinations, combinations_with_replacement
from functools import lru_cache
import numpy as np

names = ('A', 'B', 'C')
# Latent rows: 3 mean flags and 3 mechanism flags (1=incumbent mechanism).
H = np.array(list(product((0, 1), repeat=6)))
p_hi = np.array([.5, .5, .5, .8, .35, .15])
prior = np.prod(np.where(H, p_hi, 1-p_hi), axis=1)
lo = np.array([.65, .25, .15])
hi = np.array([1.25, .75, .55])
means = lo + H[:, :3]*(hi-lo)
labels = np.c_[np.ones(len(H), dtype=int), H[:, 3:]]
RHO = .85
allpairs = list(combinations(range(4), 2))
# Posterior summaries: means, then all six pair covariances.
features = np.column_stack([means] + [
    RHO*(labels[:, i] == labels[:, j]) for i, j in allpairs])
# Binary mean assays and noisy pairwise co-mechanism assays.
truth = np.column_stack([H[:, :3]] + [
    labels[:, i] == labels[:, j] for i, j in allpairs])
acc = np.array([.8]*3 + [.85]*6)
lik = np.where(truth, acc, 1-acc).T
A = tuple(range(len(lik)))
MEAN, CORR, INC = A[:3], A[3:], A[:6]
ANAMES = tuple(f'{s} mean' for s in names) + tuple(
    f'{(("I",)+names)[i]}-{(("I",)+names)[j]} correlation' for i, j in allpairs)
# Sufficient state: ordered failure and success counts for each action.
EMPTY = (0,)*(2*len(A))
LOG_LIK = np.stack([np.log1p(-lik), np.log(lik)], axis=1).reshape(2*len(A), len(H))


def bump(s, a, y):
    j = 2*a+y
    return s[:j] + (s[j]+1,) + s[j+1:]


@lru_cache(None)
def stats(s):
    p = prior*np.exp(np.asarray(s) @ LOG_LIK)
    p /= p.sum()
    f = p @ features
    m, beta, cov = f[:3], f[3:6], f[6:]
    # Residualize against an unrestricted incumbent with mean and variance 1.
    r, d = m-beta, 1-beta**2
    val = np.maximum(r, 0)**2/d
    best, chosen = 1+float(max(val)), (int(np.argmax(val)),)
    for k, (i, j) in enumerate(combinations(range(3), 2)):
        c = cov[k]-beta[i]*beta[j]
        det = d[i]*d[j]-c*c
        wi = (d[j]*r[i]-c*r[j])/det
        wj = (d[i]*r[j]-c*r[i])/det
        if min(wi, wj) >= 0:
            z = 1+wi*r[i]+wj*r[j]
            if z > best:
                best, chosen = float(z), (i, j)
    return best, p @ lik.T, chosen


@lru_cache(None)
def optimal(s, b, allowed):
    g, py, _ = stats(s)
    if b == 0:
        return g, -1
    vals = [((1-py[a])*optimal(bump(s,a,0),b-1,allowed)[0]
             + py[a]*optimal(bump(s,a,1),b-1,allowed)[0], a)
            for a in allowed]
    return max([(g, -1)] + vals)


@lru_cache(None)
def policy_value(s, b, h, allowed):
    if b == 0:
        return stats(s)[0]
    _, a = optimal(s, min(b,h), allowed)
    if a < 0:
        return stats(s)[0]
    p = stats(s)[1][a]
    return ((1-p)*policy_value(bump(s,a,0),b-1,h,allowed)
            + p*policy_value(bump(s,a,1),b-1,h,allowed))


@lru_cache(None)
def fixed(s, actions):
    if not actions:
        return stats(s)[0]
    a = actions[0]
    p = stats(s)[1][a]
    return ((1-p)*fixed(bump(s,a,0),actions[1:])
            + p*fixed(bump(s,a,1),actions[1:]))


def main():
    print('base', stats(EMPTY)[0], ANAMES)
    for b in range(1, 5):
        v, a = optimal(EMPTY,b,A)
        ff = max((fixed(EMPTY,x),x) for x in combinations_with_replacement(A,b))
        print(b, v, ANAMES[a], 'mean', optimal(EMPTY,b,MEAN)[0],
              'corr', optimal(EMPTY,b,CORR)[0], 'no pairs', optimal(EMPTY,b,INC)[0],
              'myopic', policy_value(EMPTY,b,1,A),
              '2-step', policy_value(EMPTY,b,2,A), 'fixed', ff)
        for y in (0,1):
            s = bump(EMPTY,a,y)
            vv, aa = optimal(s,b-1,A)
            print(' ', y, vv, ANAMES[aa] if aa >= 0 else '-')
    # Cross-check Schur residual calculation against direct solves.
    states = [EMPTY] + [bump(EMPTY,a,y) for a in A for y in (0,1)]
    for s in states:
        p = prior*np.exp(np.asarray(s) @ LOG_LIK)
        p /= p.sum()
        f = p @ features
        mu = np.r_[1.,f[:3]]
        cov = np.eye(4)
        for x, (i,j) in zip(f[3:],allpairs):
            cov[i,j] = cov[j,i] = x
        assert np.linalg.eigvalsh(cov).min() > 0
        best = 1.
        for k in (1,2):
            for sub in combinations(range(1,4),k):
                ids = [0,*sub]
                m = mu[ids]
                w = np.linalg.solve(cov[np.ix_(ids,ids)],m)
                if min(w[1:]) >= 0:
                    best = max(best,float(m @ w))
        assert np.isclose(stats(s)[0],best)
    assert np.isclose(optimal(EMPTY,2,A)[0],1.2946464799020294)
    assert optimal(EMPTY,2,A)[1] == 0
    assert optimal(bump(EMPTY,0,0),1,A)[1] == 4
    assert optimal(bump(EMPTY,0,1),1,A)[1] == 6
    assert optimal(EMPTY,3,A)[1] == 3
    assert optimal(EMPTY,3,A)[0] > policy_value(EMPTY,3,1,A)
    print('All regression and direct-solve checks passed.')


if __name__ == '__main__':
    main()
