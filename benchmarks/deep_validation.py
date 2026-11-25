"""Deep validation: rerun a physics test module's exact comparisons with fresh seeds and
more sweeps, and report the z-score of every compared component.

    uv run python benchmarks/deep_validation.py test_coupled_dofs --config default \
        --seed 1 2 3 --factor 16 [--json out.json]
    uv run python benchmarks/deep_validation.py --pool out1.json out2.json

``--seed`` takes several seeds: each is run in turn and the results are pooled by
inverse-variance weighting (every run is an independent chain, so its block-mean standard
error, from the binning analysis, is its own). ``--json`` saves the per-seed results;
``--pool`` pools saved files from several machines or sessions. ``--dry-run`` prints what
would run. See benchmarks/README.md for the module convention.
"""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

# Component names of the modules that have them; other modules get c0, c1, ...
NAMES = {
    "test_coupled_dofs": ["V_c", "T", "E_mix", "<x>", "<z>", "<xz>"],
    "test_rotor_cluster": [
        *("V_c", "T", "E_mix"),
        *(f"<z{i}>" for i in range(4)),
        *(f"<z{i}z{j}>" for i in range(4) for j in range(i + 1, 4)),
    ],
}


def scaled(module: Any, config: str, seed: int, factor: int) -> None:
    """Set the module's seed and sweeps per block for ``config``: a ``SEEDS`` /
    ``SWEEPS_PER_BLOCK`` dict keyed by config, or a scalar ``SEED`` / ``SWEEPS_PER_BLOCK``."""
    if isinstance(getattr(module, "SEEDS", None), dict):
        module.SEEDS = {**module.SEEDS, config: seed}
    elif hasattr(module, "SEED"):
        module.SEED = seed
    else:
        raise SystemExit(f"{module.__name__} has neither SEEDS (dict) nor SEED")
    sweeps = getattr(module, "SWEEPS_PER_BLOCK", None)
    if isinstance(sweeps, dict):
        module.SWEEPS_PER_BLOCK = {**sweeps, config: sweeps[config] * factor}
    elif isinstance(sweeps, int):
        module.SWEEPS_PER_BLOCK = sweeps * factor
    else:
        raise SystemExit(f"{module.__name__} has no SWEEPS_PER_BLOCK (int or dict)")


def run_one(module_name: str, config: str, seed: int, factor: int) -> dict[str, Any]:
    """One fresh-seed run: the mean, standard error and exact value of every component."""
    binning_error = importlib.import_module("helpers.stats").binning_error
    module = importlib.import_module(f"physics.{module_name}")
    for obj in vars(module).values():
        if hasattr(obj, "cache_clear"):  # the tests cache simulations and samples per config
            obj.cache_clear()
    scaled(module, config, seed, factor)
    reference = getattr(module, "exact", None) or getattr(module, "reference", None)
    if not hasattr(module, "samples") or reference is None:
        raise SystemExit(f"{module_name} lacks samples(config) and reference(config)")
    t0 = time.time()
    data = np.asarray(module.samples(config))
    exact = np.asarray(reference(config), dtype=float)
    if data.ndim != 2 or exact.shape != (data.shape[1],):
        raise SystemExit(f"samples {data.shape} and reference {exact.shape} do not match")
    err = np.array([binning_error(data[:, i]) for i in range(data.shape[1])])
    names = NAMES.get(module_name, [f"c{i}" for i in range(data.shape[1])])
    return {
        "module": module_name,
        "config": config,
        "seed": seed,
        "factor": factor,
        "seconds": time.time() - t0,
        "names": names[: data.shape[1]],
        "mean": data.mean(0).tolist(),
        "error": err.tolist(),
        "exact": exact.tolist(),
    }


def pool(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Inverse-variance pooling of independent runs of the same module and config."""
    keys = {(r["module"], r["config"], tuple(r["names"])) for r in results}
    if len(keys) != 1:
        raise SystemExit("cannot pool runs of different modules, configs or components")
    mean, err = np.array([r["mean"] for r in results]), np.array([r["error"] for r in results])
    w = 1.0 / err**2
    return {
        **results[0],
        "seed": [r["seed"] for r in results],
        "factor": [r["factor"] for r in results],
        "seconds": sum(r["seconds"] for r in results),
        "mean": ((w * mean).sum(0) / w.sum(0)).tolist(),
        "error": (1.0 / np.sqrt(w.sum(0))).tolist(),
    }


def report(r: dict[str, Any]) -> None:
    print(f"{r['module']} {r['config']} seed {r['seed']} factor {r['factor']} {r['seconds']:.0f}s")
    print(f"  {'':8s} {'mean':>10s} {'exact':>10s} {'SE':>9s} {'SE/|exact|':>10s} {'z':>6s}")
    for n, m, e, x in zip(r["names"], r["mean"], r["error"], r["exact"], strict=True):
        rel = f"{e / abs(x):10.1e}" if x else f"{'-':>10s}"
        print(f"  {n:8s} {m:+10.5f} {x:+10.5f} {e:9.5f} {rel} {(m - x) / e:+6.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("module", nargs="?", help="a tests/physics module, e.g. test_coupled_dofs")
    ap.add_argument(
        "--config", help="the argument of the module's samples() and exact() or reference()"
    )
    ap.add_argument("--seed", type=int, nargs="+", default=[1], help="fresh seed(s), pooled")
    ap.add_argument("--factor", type=int, default=16, help="multiply sweeps per block by this")
    ap.add_argument("--json", type=Path, help="save the per-seed results here")
    ap.add_argument("--pool", type=Path, nargs="+", help="pool saved JSON results and exit")
    ap.add_argument("--dry-run", action="store_true", help="print what would run")
    o = ap.parse_args()

    if o.pool:
        results = [r for f in o.pool for r in json.loads(f.read_text())]
    else:
        if not o.module or not o.config:
            ap.error("module and --config are required unless --pool is given")
        if o.dry_run:
            module = importlib.import_module(f"physics.{o.module}")
            print(f"{o.module} config {o.config!r}: seeds {o.seed}, sweeps per block x{o.factor}")
            print(f"  now SEEDS/SEED = {getattr(module, 'SEEDS', getattr(module, 'SEED', '?'))}")
            print(f"  now SWEEPS_PER_BLOCK = {getattr(module, 'SWEEPS_PER_BLOCK', '?')}")
            return
        results = []
        for s in o.seed:
            results.append(run_one(o.module, o.config, s, o.factor))
            report(results[-1])
        if o.json:
            o.json.write_text(json.dumps(results, indent=1))
    if len(results) > 1:
        print("pooled:")
        report(pool(results))


if __name__ == "__main__":
    main()
