# brownianbandit (view as [web page](https://brownianbandit.microprediction.org))

*Wavefront pruning of budgeted Brownian races.*

In a *budgeted Brownian race*, a controller watches a cloud of Brownian
paths, pays per unit time for every path kept alive, may irreversibly
prune, and spends a finite path-time budget to maximize the expected
terminal maximum. The distinctive object is the *wavefront*: the narrow
region near the future head of the race where one more path can still be
terminally pivotal. The optimal policy retains a path while its
propagated future pivotal value exceeds its carrying cost.

This package solves the Poissonized, expected-budget, discrete-time
version of the problem: the mean-field relaxation of the race, not yet
the finite-n, pathwise-hard-budget control problem. Core depends only on
numpy and scipy.

The search-side sibling is
[browniansearch](https://github.com/microprediction/browniansearch):
there a searcher samples *one* path a few times (and provably never
backtracks inside its bracket); here a controller prunes *many* under
budget. Both maximize an expected extreme.

[![CI](https://github.com/microprediction/brownianbandit/workflows/CI/badge.svg)](https://github.com/microprediction/brownianbandit/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Install

    pip install git+https://github.com/microprediction/brownianbandit.git

or clone and `pip install -e ".[test]"`.

## Quick start

A hundred paths, a path-time budget of ten, one call.

```python
from brownianbandit import (
    BrownianGrid, point_mass_initial_intensity, solve_for_budget,
)

grid = BrownianGrid.build(x_min=-6, x_max=6, n_space=601, dt=0.01, sigma=1.0)
initial = point_mass_initial_intensity(grid, total_intensity=100.0, x0=0.0)

solution = solve_for_budget(
    target_path_time=10.0,
    grid=grid,
    initial_mass=initial,
    n_steps=100,
    fallback=0.0,
)
solution.objective        # expected terminal maximum
solution.path_time        # expected path-time actually spent
solution.lambda_path_time # shadow price of one unit of path-time
```

## The model

- Optional paths form a Poisson cloud with a supplied initial intensity
  measure; each alive path follows IID Brownian motion.
- At every time step a path is either killed irreversibly or kept for
  one more step. Keeping one path for `dt` costs `dt`.
- The budget constrains **expected aggregate path-time**.
- The terminal payoff is the maximum of a deterministic fallback and the
  surviving paths.

One reading of the fallback: a reserve path or outside option has
already been funded. If a reserve path costs one unit per unit time, add
the horizon `T` to the optional budget reported here.

The controls are per-path and population-blind: each path's keep-or-kill
decision depends on its own state and time, plus independent
randomization, never on the realized population. A population-aware
controller can do better. With one step, Poisson(100) paths at zero,
budget one and fallback zero, independent thinning to intensity one pays
about 0.3469, while keeping exactly one path whenever any exist pays
(1 - exp(-100))/sqrt(2*pi), about 0.3989, on the same expected budget. The values
computed here are optimal within the population-blind class.

## The method

For terminal survivor intensity `m`, the expected maximum `J(m)` is
concave, and its gradient at level `x` is the future pivotal value
`E[(x - M)^+]` of placing one more infinitesimal path there. For a fixed
shadow price `lambda` on path-time, that gradient defines a one-particle
obstacle problem whose Bellman recursion generates an upper-cutoff
wavefront policy. A fully-corrective Frank–Wolfe (column-generation)
method repeatedly adds such policies and re-optimizes their mixture, and
bisection in `lambda` enforces the requested budget. This is a discrete
counterpart of the coupled obstacle/Fokker–Planck KKT system.

## The demo

`python examples/run_mean_field_demo.py` reproduces the committed
numerical example (T=1, initial intensity 100, budget 10, fallback 0,
100 time steps, 601 state points). From
[examples/output/mean_field_demo_summary.json](examples/output/mean_field_demo_summary.json):

| policy | expected terminal maximum |
| --- | --- |
| wavefront pruning (this solver) | 1.960 |
| best one-shot screening | 1.643 |
| static random thinning | 1.509 |

The one-shot baseline keeps everyone until a single screening date and
then retains an upper tail; the static baseline thins at random at time
zero. The returned policy costs exactly the budget, and its
certificate (Frank–Wolfe gap plus budget slack) is below 2e-6. A
100,000-trial Monte Carlo puts the adaptive policy's expected maximum
at 1.9587 with standard error 0.0021, against the solver's 1.9600.

A JavaScript port of the solver powers three
[live browser demos](https://brownianbandit.microprediction.org/demos.html):
the budget solve at any budget and intensity, sampled races killed by the
solved wavefront policy with a running Monte Carlo mean converging on the
predicted value, and the full budget frontier against both baselines.
`tests/test_js_parity.py` holds the port to the Python at stated
tolerances.

## Applications

Every application names the same three objects: the paths, the
carrying cost, and the terminal maximum. Test-time compute is the
metered case (parallel rollouts, tokens per path kept alive, best
completion paid); stage-gated R&D reviewed at phase gates is the
one-shot screening baseline generalized; long-shot portfolios and
hiring funnels share the payoff shape but violate the model's caveats
hardest (correlated candidates, hard budgets, population-aware
deciders). The
[applications page](https://brownianbandit.microprediction.org/applications.html)
carries the mapping table and what would falsify the pitch in each
domain.

## Papers

The manuscript in preparation is *Wavefront Pruning in Budgeted
Brownian Races*; the [papers page](https://brownianbandit.microprediction.org/papers.html)
tracks it. The strategic sibling replaces the planner with a race for a
prize: *Research Prizes with Uncertain Compute Costs* sets up the entry
game and the coupled stopping equilibrium, and
[*Clay Shooting*](https://brownianbandit.microprediction.org/clay_shooting.html)
derives its cost curve and inverts it. A Brownian attempt buys success
probability `p` at price `zeta^2 p/(1-p)`, so the observed Millennium
record implies a solution is worth about $96M to whoever is attacking it
against a $1M purse — and, less obviously, that the purse is still 55% of
the *surplus* that makes attacking worthwhile, since optimal sizing holds
that surplus to about twice the cost of one attempt whatever the reward. A companion note,
[*Posterior-Predictive Pass-at-k*](docs/passk_posterior.pdf), covers
the estimation side of the rollout application: pass@k is the
expected-maximum payoff of a best-of-k batch, and the note replaces the
biased plug-in extrapolation with a two-parameter posterior expectation
(experiment scripts live in the
[winning repo](https://github.com/microprediction/winning/tree/main/research/cavity_calculus/exp2_passk)).

A related working note, [*Agentic Asset Pricing and Brownian Races*](https://brownianbandit.microprediction.org/agentic_asset_pricing.html), connects optimal research allocation to anytime-valid e-value certification. It explains why the discovery-count objective can exhibit complementarities absent from the expected-maximum race, and proposes a budgeted fixed-cohort extension.

## Tests

`pytest -q` runs checks that can fail for the right reason: the
transition matrix is stochastic and reproduces Brownian variance; the
analytic pivotal-value gradient matches finite differences to 3e-7; the
best response is an upper-cutoff policy at every step; spent path-time
is monotone in the shadow price; the solver beats both baselines by a
stated margin; the closed-form expected maximum agrees with Poisson
Monte Carlo; and refining the grid moves the objective by less than
0.08.

## Cite

    @software{cotton2026brownianbandit,
      author = {Cotton, Peter},
      title  = {brownianbandit: wavefront pruning of budgeted Brownian races},
      year   = {2026},
      url    = {https://github.com/microprediction/brownianbandit}
    }
