# Pyomo vs. linopy vs. cvxpy backend benchmarks

Benchmarks of the model backends of oemof.solph, `solph.Model` (Pyomo),
`solph.LinopyModel` (linopy) and the experimental `solph.CvxpyModel`
(cvxpy, see below), with HiGHS as the solver for all of them. Each case is
one Python module in [src/solph_benchmarks/cases/](src/solph_benchmarks/cases/)
written like the examples in the solph documentation, and each one can
also be run on its own (`python -m solph_benchmarks.cases.lp_dispatch`).

## Installation

The benchmarks need an oemof.solph with both experimental backends
(`LinopyModel` and `CvxpyModel`, branch `feature/linopy-backend`).

With [uv](https://docs.astral.sh/uv/) (takes oemof.solph from that branch,
see `[tool.uv.sources]` in `pyproject.toml`):

```bash
uv sync --extra plot
uv run solph-bench --quick --repeats 1
```

With pip, install oemof.solph first (from a local checkout or from git),
then this package:

```bash
pip install -e "/path/to/oemof-solph[linopy,cvxpy]"
# or: pip install "oemof.solph[linopy,cvxpy] @ git+https://github.com/oemof/oemof-solph@feature/linopy-backend"
pip install -e ".[plot]"
```

Dependencies: oemof.solph (with Pyomo, linopy and cvxpy), `highspy`,
`psutil` (memory per run), `matplotlib` (optional extra `plot`, for
`--plot`). The input data ships with the package
([src/solph_benchmarks/data/](src/solph_benchmarks/data/), see its
`NOTICE.md` for the sources).

## Running

```bash
solph-bench --list              # what would run
solph-bench --quick --repeats 1 # two smallest sizes per case, ~3 min
solph-bench --plot              # everything, 3 repeats (~1-2 h, MILPs dominate)
solph-bench --cases lp_network --sizes 50r 200r --backends linopy cvxpy
solph-bench --pyomo-inplace --cases resolve_scenario_sweep  # Pyomo in-place experiments
solph-bench --resume --out results/full    # continue a run, reuse finished runs
solph-bench --report-only --out results/full  # tables and dashboard only
solph-bench-dashboard results/<run>         # (re)create the dashboard of a run
```

`python -m solph_benchmarks` works as `solph-bench`. Results are written
to `results/<timestamp>/` in the current directory unless `--out` is given.

Every result folder `results/<timestamp>/` contains

| file | content |
|---|---|
| `runs/<case>__<size>__<backend>[__<variant>].json` | all repetitions of one run (phase times, problem size, objective, memory, per-step data of re-solve cases) and their median |
| `overview.csv` | one row per run (medians), all metrics |
| `overview.md` | the overview and speed-up tables, notes, environment |
| `dashboard.html` | offline dashboard (no internet needed, data inlined) |
| `scaling.png` | with `--plot`: build and total time over size |

## Your own model

Any oemof.solph energy system can be benchmarked on all three backends.
A case is a Python file with a few module-level names; the runner takes
care of the rest (fresh process per run, warm-up, phases, memory,
repetitions, objective check, tables, dashboard).

1. Create a case file from the template and edit `create_energysystem`:

   ```bash
   solph-bench --new-case my_case.py
   ```

   The template is a complete small model (wind, gas plant, battery,
   demand) with all options explained in its docstring, so it runs as is.

2. Check that the model solves (once, without the runner):

   ```bash
   python my_case.py
   ```

3. Benchmark it, alone or together with built-in cases:

   ```bash
   solph-bench --cases my_case.py --quick --repeats 1
   solph-bench --cases my_case.py lp_dispatch --plot --out results/mine
   ```

   `--cases` takes built-in names, paths to `.py` files and importable
   module names (`mypackage.cases.big_model`). All other options work as
   for the built-in cases (`--sizes`, `--backends`, `--resume`, ...).

What the file has to define:

| name | required | meaning |
|---|---|---|
| `PROBLEM` | yes | `"LP"` or `"MILP"` (MILPs run last) |
| `SIZES` | yes | size label -> number passed to `create_energysystem`, e.g. `{"1w": 168, "1y": 8760}`; the smallest one is the warm-up |
| `SOLVER_OPTIONS` | yes | HiGHS options for every backend, e.g. `{"mip_rel_gap": 0.01, "time_limit": 300}`; `mip_rel_gap` also widens the objective check |
| `create_energysystem(size)` | yes | returns the `solph.EnergySystem` for one size |
| `NAME` | no | name in tables and file names (default: file name) |
| `add_constraints(model, backend)` | no | extra constraints after the build (counted as build time); `backend` is `"pyomo"`, `"linopy"` or `"cvxpy"`, `solph.constraints.*` work on all three, see [lp_custom_constraints.py](src/solph_benchmarks/cases/lp_custom_constraints.py) for hand-written ones per backend |
| `SKIP` | no | set of `(size, backend, variant)` that never run |

Your own input data: read it inside `create_energysystem`, relative to
the case file (`Path(__file__).parent / "my_data.csv"`). The case file's
folder is on the import path, so it can import helper modules next to it.

A **re-solve case** (one model solved repeatedly with changed parameters,
like `resolve_rolling_horizon`) sets `KIND = "resolve"` and defines

* `n_steps(size)`: number of solves,
* `create_energysystem(size, step=0, state=None)`: the system of one step
  (used by the `rebuild` variant and for the first step of `inplace`),
* `changes(es, size, step, state)`: the changes of one step as
  `(flows, nodes)` in the format of `LinopyModel.update(flows=..., nodes=...)`
  (used by the `inplace` variant of linopy and cvxpy),
* `next_state(results, es)`: what the next step needs from this one's
  results (e.g. the storage level), or `None`.

See [resolve_rolling_horizon.py](src/solph_benchmarks/cases/resolve_rolling_horizon.py)
and [resolve_scenario_sweep.py](src/solph_benchmarks/cases/resolve_scenario_sweep.py).

## Cases

| case | type | derived from | scales in | what it stresses |
|---|---|---|---|---|
| `lp_dispatch` | LP | `examples/simple_dispatch` | 1 d, 1 w, 4 w, 16 w, 1 y | flows, bus balances, converters only (baseline) |
| `lp_storage_invest` | LP | `examples/storage_investment/v1` | 1 d … 1 y | `Investment` flows, investment storage over the whole horizon |
| `lp_variable_timesteps` | LP | `examples/time_index_example` | 1 d … 1 y (number of steps) | non-equidistant index (15 min / 1 h / 4 h), losses × timeincrement |
| `lp_multi_period` | LP | `examples/capacity_periods` | 1 w … 1 y | 4 capacity periods (`investment_times`) |
| `lp_custom_constraints` | LP | `examples/emission_constraint`, `flexible_modelling/add_constraints` | 1 d … 1 y | `emission_limit`, `generic_integral_limit` + hand-written per-timestep and ramping constraints (one version per backend) |
| `lp_network` | LP | `examples/electrical/transshipment` | 10, 50, 200, 500 regions (1 w) | number of components instead of timesteps (`Link`) |
| `milp_district_heating` | MILP | **OWP tool** `model.py` with its shipped defaults and input data | 1 d … 16 w | `NonConvex` on all generators, `InvestNonConvexFlowBlock`, storage investment |
| `milp_unit_commitment` | MILP | `examples/start_and_shutdown_costs`, `min_max_runtimes` | 1 d … 16 w | start-up/shut-down costs, minimum up/down times, gradients |
| `resolve_rolling_horizon` | LP, re-solve | OWP district heating (LP) | 4, 16, 52 weekly windows | same structure, new time series + storage start level per window |
| `resolve_scenario_sweep` | LP, re-solve | OWP district heating (LP) | 1 w, 4 w, 16 w × 10 scenarios | prices (objective) and heat pump COP (constraint coefficient) |

The time series come from the data files of the solph examples and of the
OWP tool (heat load of Flensburg, spot market, gas and CO2 prices of 2019),
copied into [src/solph_benchmarks/data/](src/solph_benchmarks/data/), and
are cut or repeated to the requested length.
The MILPs run to a gap of 2 % (OWP tool default) and 5 % (unit commitment)
with a 300 s time limit - the solve itself is not the point of the
benchmark, so their objectives may differ between the
backends by up to that gap; the check allows for it.

## Results (run `results/full`, 2026-12-03)

Merged `dev` (529254ee2), Python 3.14, pyomo 6.10, linopy 0.10.1, cvxpy
1.9.4, highspy 1.15.1, median of 3 repeats. Open `results/full/dashboard.html` for all
numbers; `results/full/overview.md` has the tables.

* All 90 runs finished, objectives agree in all of them.
* **Total time** (one-shot cases and the rebuild variant of the re-solve
  cases, 42 case/size pairs): linopy is faster in 33, geometric mean
  speed-up 2.8× (LP only: 3.5×), up to 27× (`lp_dispatch` 1 y: 14.9 s vs.
  0.55 s). Pyomo is faster only at the smallest sizes (1 d, some 1 w), where
  linopy's fixed overhead of ~0.1-0.3 s per model dominates.
* Per phase (median of Pyomo/linopy): build 1.2×, handover in 13×,
  results 47×. Solve time is the same (HiGHS gets the same problem: identical
  numbers of columns, rows and non-zeros). For Pyomo the solver handover
  (appsi walking the expressions) is the largest non-solver phase: e.g.
  `lp_network` 500 regions: build 10.6 s, handover 45.6 s, solve 7.1 s,
  results 13.2 s (total 78 s) vs. linopy 0.4 / 0.2 / 7.0 / 8.3 s (16 s).
* **Memory** (peak RSS of the process): linopy starts ~110 MB higher
  (imports: xarray, linopy, ~240 MB vs. ~125 MB), so it uses more memory for
  small and medium models and less for large ones; break-even at roughly
  50-100k variables. 1 y `lp_dispatch` 707 vs. 434 MB, `lp_network` 500 r
  2.8 vs. 1.2 GB, `milp_unit_commitment` 16 w 1.5 vs. 1.3 GB.
* **Re-solve**: linopy in place stays in place in every step (rebuild
  reason `None`). Rolling horizon, 52 weekly windows: Pyomo rebuild 19.8 s,
  linopy rebuild 6.1 s, linopy in place 4.3 s. Scenario sweep, 16 w × 10:
  Pyomo rebuild 51 s, linopy rebuild 3.7 s, linopy in place 2.4 s. linopy's
  peak memory grows with the number of rebuilds in one process (rolling
  horizon 1 y: 441 MB rebuild vs. 284 MB in place); Pyomo's does not.
* MILPs: the solve dominates, so the total speed-up is 1.2-2×, but the
  non-solver phases are as in the LPs (`milp_unit_commitment` 16 w: Pyomo
  14.3 s outside the solver, linopy 0.46 s).
* **cvxpy** (`solph.CvxpyModel`, added in the same folder with `--resume`,
  so Pyomo/linopy are the runs above): all 48 runs agree with the other
  backends. Total time vs. Pyomo: faster in all 42 case/size pairs,
  geometric mean 5.3×. vs. linopy: faster in 33 of 42, geometric mean
  1.9×: build 12× faster (median; numpy label store instead of linopy's
  xarray layer), but handover in (cvxpy canonicalization) and results are
  slower (0.85× and 0.65×), so linopy wins at the largest sizes
  (`lp_dispatch` 1 y: 0.55 s linopy, 0.83 s cvxpy; `lp_network` 200 r:
  3.7 s vs. 4.6 s). Peak memory is within ±15 % of linopy in most runs.
  Re-solve: rolling horizon 52 windows 1.7 s (in place) / 1.8 s (rebuild)
  vs. linopy 4.3 / 6.1 s; scenario sweep 16 w: 3.4 / 3.2 s vs. linopy 2.4 /
  3.7 s. cvxpy's "in place" never keeps the problem here (bounds or
  coefficients change), so it is a rebuild without a new energy system.
* `processing.results` (legacy) fails for the multi-period case with a
  datetime index on both backends (an existing solph issue, not backend
  specific).

## The cvxpy backend (`oemof.solph._cvxpy`)

`solph.CvxpyModel` follows the linopy backend: it reuses all of its block
builders (`src/oemof/solph/_linopy/builders`) and the linopy versions of
`solph.constraints`, so every block and constraint the linopy backend
supports works, MILPs included. The builders only describe the problem
with integer label arrays, so a small numpy store
(`_cvxpy/_store.py` in oemof.solph, the subset of
the `linopy.Model` API the builders use) takes linopy's place; linopy is
not imported. At `solve()` the store becomes a cvxpy problem
(`_cvxpy/_solve.py`):

* one `cp.Variable` vector (one column per label, integer columns marked,
  bounds on the variable),
* one sparse matrix constraint `A @ x == / <= / >= b` per constraint
  container and sign,
* costs and right-hand sides as `cp.Parameter`s.

`model.resolve()` after `model.update(...)` keeps the cvxpy problem and its
cached canonicalization (cvxpy's DPP) when only costs or right-hand sides
changed; otherwise it builds a new problem and records why
(`model.rebuild_reason`). Bounds are constants because cvxpy does not treat
a problem with both parametrised bounds and parametrised costs as DPP. A
changed coefficient also means a new problem: a sparse matrix `Parameter`
is densified by cvxpy (m × n). So in both re-solve cases here, cvxpy's
"in place" is a rebuild (rolling horizon: bounds change; scenario sweep:
converter coefficients change); only the energy system is not rebuilt.

Custom constraints work with the label API shared with linopy
(`model.linopy.add_constraints(...)`, `solph.constraints.*`) or as native
cvxpy constraints: `model.add_cvxpy_constraints(lambda m: [...])` with
`m.cvxpy_var(m.flow_var(a, b))` (see `cases/lp_custom_constraints.py`).

Phases for cvxpy: `build` fills the label store (numpy only),
`handover_in` creates the cvxpy problem, canonicalizes it and passes it to
HiGHS (cvxpy calls `highspy.Highs.run`, so the split works unchanged).

Correctness: the solph test suite runs on it with
`pytest --solph-backend=cvxpy` (new option in `tests/conftest.py`): 281
passed, 15 skipped, 12 failed, versus 1 failure on linopy (shared). All 11
cvxpy-only failures come from CBC through cvxpy/cylp: no duals (4 tests),
another optimum with the same objective (4 tsam tests; they pass with
HiGHS), floating-point noise in exact list comparisons (3).

## What is measured

Every (case, size, backend, variant) runs in a fresh Python process, once
per repetition (default 3, the median is reported). Each process first does
an untimed build and solve of the smallest size of the same case, so that
imports and lazy initialisation (the first linopy build takes ~1-2 s) are
not counted.

| phase | Pyomo | linopy |
|---|---|---|
| `build` | `solph.Model(es)` (+ added constraints) | `solph.LinopyModel(es)` (+ added constraints) |
| `handover_in` | `model.solve()` until `Highs.run()` starts: appsi walks the Pyomo expressions and fills HiGHS | linopy builds the matrices and passes them to HiGHS |
| `solve` | `highspy.Highs.run()` | same |
| `handover_out` | after `run()` until `solve()` returns: load the solution into the model | same |
| `results` | every key of the returned `solph.Results` as a DataFrame | same |
| `results_legacy` | `solph.processing.results(model)` (reported, not in `total`) | same |
| `update` | re-solve cases, in place: changing the built model | `model.update(...)` |
| `prepare` | re-solve cases: create the energy system (rebuild) or the change set (in place) | same |

The split of `model.solve()` into handover in, solve and handover out is
made by wrapping `highspy.Highs.run` (both backends create `highspy.Highs`
objects), see [bench.py](src/solph_benchmarks/bench.py). The problem size (columns, rows,
non-zeros, integers) is read from HiGHS, so it is what actually reached the
solver. `total` = build + handover in + solve + handover out + results; for
the re-solve cases all phases including `prepare` and `update`.

Memory (needs `psutil`; the model memory needs Linux):

| metric | meaning |
|---|---|
| `mem_model_mb` (**model memory**) | peak resident memory above the memory in use right before the build: model, solver handover, HiGHS, solution and results of this run. The kernel's high-water mark is reset before the build (`/proc/self/clear_refs`) and read after the results (`VmHWM`). Re-solve cases: over all steps, from before the first step. This is the number to compare backends by. |
| `peak_rss_mb` (process peak) | peak of the whole process, including Python, the imported packages (linopy/xarray/cvxpy start ~110 MB above Pyomo), the warm-up and the energy system |
| `rss_model_mb` (csv only) | resident memory after the build minus before (what the built model keeps) |

## Re-solve cases and in-place updates

Variants per backend (default run):

* Pyomo: `rebuild` only - a new energy system and model for every window /
  scenario. solph's Pyomo model has no in-place update, so this is what a
  user does today.
* linopy: `rebuild` and `inplace` (build once, `model.update(...)` +
  `model.resolve()` with a persistent HiGHS object).

With `--pyomo-inplace` the runner also runs the Pyomo experiments below.
They are not a solph feature; they back the section on what solph would
need, and their numbers in that section come from these experiments.

* `rebuild`: create a new energy system and model for every window /
  scenario.
* `inplace`: build once, change the built model, solve again with a
  persistent HiGHS object.
  * linopy: `model.update(flows=..., nodes=...)` and `model.resolve()`
    (`solve(persistent=True)` the first time). The report records linopy's
    rebuild reason per step (`None` = in place).
  * Pyomo, **without changing solph** ([pyomo_inplace.py](src/solph_benchmarks/pyomo_inplace.py)):
    changed bounds and `fix` values are set on the variables, the storage
    start level is the fixed value of `storage_content[n, 0]`, changed costs
    rebuild the objective (`_add_objective(update=True)`), and changed
    conversion factors replace the affected `ConverterBlock.relation`
    constraints with `set_value`. A persistent appsi HiGHS object
    ([bench.PyomoPersistentHighs](src/solph_benchmarks/bench.py)) passes the changes on, because
    `solph.Model.solve()` creates a new solver object each time.
* `inplace_patched` (Pyomo only, scenario sweep): as `inplace`, but with
  the conversion factors as mutable Pyomo `Param`s
  ([solph_patch.py](src/solph_benchmarks/solph_patch.py), applied at runtime; `src/` is not
  touched). This is the prototype for the question below.

### What solph would need for real in-place updates on Pyomo

What works today without changing solph (measured in `resolve_rolling_horizon`):
anything that is a variable bound or a fixed value (`fix`, `maximum`,
`minimum`, storage start level) and anything in the objective
(`variable_costs`). Anything inside a constraint (conversion factors,
efficiencies, loss rates, nominal capacities in constraints, investment
relations, gradient limits, min/max of non-convex flows, weights of the
integral limits, ...) is a number inside the Pyomo expression.

Changing such a constraint is possible (`set_value`, or rebuilding the
block), but appsi handles a modified constraint as "remove and add" and its
HiGHS interface spends O(number of variables) per removed constraint
(`_remove_variables`), see the profile in the notes below. With 672
changed rows (4 weeks) this costs ~0.6 s per update: more than building
and handing over a new model (~0.4 s). Rebuilding the whole
`ConverterBlock` is ~2.7 s. So without changes, a Pyomo "in place" re-solve
is only faster than a rebuild when the changes are limited to bounds and
the objective.

What solph would have to change:

1. **Persistent solver in `Model.solve`** (small): keep the appsi solver
   object on the model (`solve(..., persistent=True)`, like `LinopyModel`)
   and reuse it. About 20 lines in `Model._solve_highs`, plus the same for
   `gurobi_persistent` if wanted. This alone gives the bound/objective
   updates of the rolling horizon case.
2. **`Model.update(flows=..., nodes=...)`** (small/medium): move the
   bound/fix loop of `Model._add_parent_block_variables` into a method that
   can be called for selected flows, set storage start levels, rebuild the
   objective. The same API as `LinopyModel.update`.
3. **Mutable `Param`s for every coefficient and right-hand side**
   (large): every block creates `Param(index, mutable=True)` for its
   parameters and uses them in the expressions, plus a per-block
   `apply_parameters()` that writes new values. appsi then changes only the
   coefficients in HiGHS (`changeCoeff`), without removing rows. Prototype
   for the `ConverterBlock`: the handover per scenario drops from ~0.6 s to
   ~0.05 s (4 weeks), and Pyomo in place becomes faster than a Pyomo
   rebuild. The cost: a slower build (Param-indexed expressions, about
   +40 % for the patched block) and more memory, and it pays off only
   with persistent solvers (CBC/GLPK via LP files rebuild the file anyway).
   The scope is the ~125 constraints and ~25 expressions of the Pyomo
   blocks, which is about the same work as the parameter-array design
   planned for the linopy blocks (`solph-linopy-migration-plan.md`, R2).
4. **Costs as `Param`s** (part of 3): `variable_costs` as mutable `Param`s
   would let appsi update column costs instead of walking the whole
   objective again (~0.1 s per update at 4 weeks today).

Points 1 and 2 are cheap and cover the rolling horizon case. Point 3 is a
rewrite of all Pyomo blocks, and it is the same work the linopy backend
already does by design (linopy's in-place diff is used here and stays in
place in every measured step). With linopy as the target backend, I would
only do 1 and 2 on Pyomo, if anything.

## Files

| file | purpose |
|---|---|
| [pyproject.toml](pyproject.toml) | package `solph-backend-benchmarks`, commands `solph-bench`, `solph-bench-dashboard` |
| [src/solph_benchmarks/run.py](src/solph_benchmarks/run.py) | orchestrator (subprocess per run) and worker; overview tables |
| [src/solph_benchmarks/bench.py](src/solph_benchmarks/bench.py) | timers, `HighsProbe` (wraps `Highs.run`), phases, persistent appsi HiGHS for Pyomo |
| [src/solph_benchmarks/pyomo_inplace.py](src/solph_benchmarks/pyomo_inplace.py) | in-place changes of a built Pyomo model without changing solph |
| [src/solph_benchmarks/solph_patch.py](src/solph_benchmarks/solph_patch.py) | prototype: `ConverterBlock` with mutable `Param`s (runtime patch) |
| [src/solph_benchmarks/dashboard.py](src/solph_benchmarks/dashboard.py), [dashboard_template.html](src/solph_benchmarks/dashboard_template.html) | offline dashboard |
| [src/solph_benchmarks/cases/](src/solph_benchmarks/cases/) | one module per case |
| [src/solph_benchmarks/case_template.py](src/solph_benchmarks/case_template.py) | template for your own case (`solph-bench --new-case`) |
| [src/solph_benchmarks/data/](src/solph_benchmarks/data/) | input time series and loaders, `NOTICE.md` with sources and licenses |
| `results/`, `logs/` | benchmark output (git-ignored) |

## License

MIT, see [LICENSE](LICENSE). The data files keep the licenses of their
sources (MIT, see [NOTICE.md](src/solph_benchmarks/data/NOTICE.md)).
