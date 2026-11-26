"""The NumPy error model of the user kernels the plugins wrap (``pigs._errmodel``).

Under Numba's default ("python") error model every float division has a ``ZeroDivisionError``
path that keeps array arguments alive and blocks inlining. The library recompiles user
functions with ``error_model="numpy"``: division by zero gives inf/nan instead of raising.
The plugin cfuncs' IR guard (no reference counting, no call to the user function) is
``test_energy_plugins.py``.
"""

import math
from typing import Any

import numpy as np
import pytest
from numba import njit

from helpers.harness import energy_setup
from pigs import OpenBoundary, Potential, System, Translation
from pigs._errmodel import numpy_error_model
from pigs.path import TimeGrid


def divide(a, b):
    return a / b


def test_recompiled_function_divides_without_raising_and_keeps_its_options():
    f: Any = njit(nogil=True, forceinline=True)(divide)  # Any: the dispatcher API is untyped
    with pytest.raises(ZeroDivisionError):
        f(1.0, 0.0)
    g: Any = numpy_error_model(f)
    assert g.targetoptions["error_model"] == "numpy"
    assert g.targetoptions["nogil"] and g.targetoptions["forceinline"]
    assert g(1.0, 0.0) == math.inf
    assert math.isnan(g(0.0, 0.0))
    assert numpy_error_model(f) is g  # cached per dispatcher


def test_functions_with_their_own_choice_or_recursion_are_returned_unchanged():
    @njit
    def count(n):  # self-recursive: recompiling would fail
        return 0 if n <= 0 else count(n - 1)

    chosen = (njit(error_model="python")(divide), njit(error_model="numpy")(divide))
    for f in (*chosen, njit(parallel=True)(divide)):
        assert numpy_error_model(f) is f
    assert numpy_error_model(count) is count


@njit(nogil=True)
def inverse_square(dr, ui, uj, i, j, si, sj, params):  # compiled test kernel: infinite at dr = 0
    return params[0] / np.sum(dr * dr)


def test_user_pair_division_by_zero_gives_inf_through_the_plugin():
    system = System(2, Translation(3, 0.5, OpenBoundary()))
    potential = Potential(pair=inverse_square, params=np.array([2.0]))
    st = energy_setup(system, TimeGrid(1.0, 3), potential)
    x_s, u_s = st.path.x[0], st.path.u[0]
    energy = st.kernels.particle_energy(
        x_s, u_s, 0, x_s[1].copy(), u_s[1].copy(), st.species, None, np.empty(2), None
    )
    assert energy == math.inf
