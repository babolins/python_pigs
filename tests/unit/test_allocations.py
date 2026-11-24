"""The hot DOF, energy and move kernels make no heap allocations (Phase 2 review, Phase 3).

Numba does not elide small ``np.empty`` scratch arrays: one costs ~25 ns, more than the
arithmetic of a whole link. The kernels run millions of times per sweep, so they must not
allocate. Allocation statistics need ``NUMBA_NRT_STATS=1`` at import time, so the count
runs in a subprocess (tests/helpers/allocations.py).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent.parent


def test_hot_kernels_do_not_allocate():
    env = dict(os.environ, NUMBA_NRT_STATS="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(TESTS), env.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, "-m", "helpers.allocations"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    per_call = json.loads(run.stdout.strip().splitlines()[-1])
    # 3 DOF cases x 10 kernels, 3 cache strategies x 3 energy kernels, 2 sums of built-ins,
    # 5 trials x log_ratio, 2 actions x (log_ratio_coarse, log_ratio_full), SingleBead kernel for
    # 2 DOFs x 2 actions, Bisection and RigidMove kernels for 2 DOFs
    assert len(per_call) == 58
    allocating = {name: n for name, n in per_call.items() if n != 0}
    assert not allocating, f"kernels allocate on every call: {allocating}"
