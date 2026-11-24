"""Long-run check of step 11.2: fresh seed, `factor` x the test's sweeps; prints z per component.

Usage: uv run python validation/phase11/long_dofs.py {default,single} SEED FACTOR
Pool several seeds by inverse-variance weighting (IMPLEMENTATION_PLAN, Phase 11 outcome).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import numpy as np
import physics.test_coupled_dofs as t

from helpers.stats import binning_error

config, seed, factor = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t.SEEDS = {config: seed}
t.SWEEPS_PER_BLOCK = {config: t.SWEEPS_PER_BLOCK[config] * factor}
t0 = time.time()
data = t.samples(config)
exact = t.reference(config)
err = np.array([binning_error(data[:, i]) for i in range(data.shape[1])])
names = ["V_c", "T", "E_mix", "<x>", "<z>", "<xz>"]
print(config, "seed", seed, "factor", factor, f"{time.time() - t0:.0f}s")
for n, m, e, x in zip(names, data.mean(0), err, exact, strict=True):
    print(f"  {n:6s} mean {m:+.5f} exact {x:+.5f} SE {e:.5f} z {(m - x) / e:+.2f}")
